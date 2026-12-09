from unittest.mock import Mock

import pytest

from modules.post_train.src import run_post_train
from modules.post_train.src.config import PostTrainingConfig
from modules.post_train.src.runners import latent_alignment


def test_cli_dispatches_validated_config_to_latent_runner(monkeypatch):
    runner = Mock(return_value={"completed": True})
    monkeypatch.setattr(latent_alignment, "run", runner)
    run_post_train.main([
        "modules/post_train/configs/config.yaml",
        "student.checkpoint=/unused/student",
        "dataset.path=/unused/data",
        "output_dir=/unused/output",
        "method=latent_alignment",
    ])
    runner.assert_called_once()
    config = runner.call_args.args[0]
    assert config.method == "latent_alignment"
    assert config.training.device == "auto"
    assert str(config.student.checkpoint) == "/unused/student"


@pytest.mark.parametrize("device", ["auto", "cuda", "cuda:0"])
def test_missing_gpu_fails_before_loading_data_or_creating_outputs(
    tmp_path, monkeypatch, device
):
    monkeypatch.setattr(latent_alignment.torch.cuda, "is_available", lambda: False)
    load = Mock()
    monkeypatch.setattr(latent_alignment, "load_data_source", load)
    output = tmp_path / "output"
    config = PostTrainingConfig(
        student={"checkpoint": "/unused/student"},
        dataset={"path": "/unused/data"},
        output_dir=output,
        training={"device": device},
    )
    with pytest.raises(ValueError, match="No CUDA GPU"):
        latent_alignment.run(config)
    load.assert_not_called()
    assert not output.exists()


@pytest.mark.parametrize("requested", ["auto", "cuda"])
def test_unindexed_cuda_device_resolves_to_first_gpu(requested, monkeypatch):
    monkeypatch.setattr(latent_alignment.torch.cuda, "is_available", lambda: True)
    assert latent_alignment.resolve_device(requested) == latent_alignment.torch.device(
        "cuda:0"
    )


def test_bad_embedding_file_fails_before_loading_student_or_creating_outputs(
    prepared_factory, tmp_path, monkeypatch
):
    import pyarrow.parquet as pq

    from modules.post_train.src.dataset.manifest import load_manifest

    manifest, _, _ = prepared_factory()
    row = load_manifest(manifest).validation[0]
    table = pq.read_table(row.embedding_file)
    pq.write_table(table.replace_schema_metadata({}), row.embedding_file)
    load = Mock()
    monkeypatch.setattr(latent_alignment, "load_student", load)
    output = tmp_path / "output"
    config = PostTrainingConfig(
        student={"checkpoint": "/unused/student"},
        dataset={"path": str(manifest.parent)},
        output_dir=output,
        alignment={"pool_proteins": 1},
        training={"device": "cpu", "batch_size": 1, "microbatch_size": 1},
    )
    with pytest.raises(ValueError, match="embedding metadata"):
        latent_alignment.run(config)
    load.assert_not_called()
    assert not output.exists()
