"""Subprocess fixture: exercise real native code without global HF/op registries."""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from post_train_fixtures import BASE_VOCAB, feature_columns

torch.set_num_threads(2)
root = Path(sys.argv[2])
checkpoint = root / "student"
output = root / "output"
vocab = (
    BASE_VOCAB[1:] + BASE_VOCAB[:1] + ["<extra>"]
    if sys.argv[3] == "single"
    else BASE_VOCAB
)
token_ids = {token: index for index, token in enumerate(vocab)}
dimension = 7
features = (
    [f"latent_{i}" for i in range(dimension)]
    if sys.argv[3] == "single"
    else feature_columns(dimension)
)
length = 8 if sys.argv[3] == "single" else 64
probe = torch.tensor(
    [[token_ids[token] for token in ("<bos>", "A", "M", "L", "<eos>")]]
)
attention = torch.ones_like(probe, dtype=torch.bool)


def build():
    from modules.pretrain.src.model.configuration_amplify import AMPLIFYConfig
    from modules.pretrain.src.model.modeling_amplify import (
        AMPLIFYForMaskedLM,
        register_amplify_auto_classes,
    )
    from modules.pretrain.src.model.tokenizer import ProteinTokenizer, TokenizerConfig

    config = AMPLIFYConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=length + 2,
        nonlinear_mlm_head=True,
        vocab_size=len(vocab),
        pad_token_id=token_ids["<pad>"],
        bos_token_id=token_ids["<bos>"],
        eos_token_id=token_ids["<eos>"],
    )
    config.auto_map = register_amplify_auto_classes()
    AMPLIFYForMaskedLM(config).save_pretrained(checkpoint)
    tokenizer = ProteinTokenizer(
        TokenizerConfig(
            vocab=vocab,
            pad_token="<pad>",
            mask_token="<mask>",
            bos_token="<bos>",
            eos_token="<eos>",
            unk_token="<unk>",
        )
    )
    tokenizer.register_for_auto_class("AutoTokenizer")
    tokenizer.save_pretrained(checkpoint)
    if sys.argv[3] == "single":
        source = "\n".join(
            (checkpoint / name).read_text()
            for name in ("configuration_amplify.py", "fa4.py", "modeling_amplify.py")
        )
        source = source.replace("from .configuration_amplify import AMPLIFYConfig", "")
        source = source.replace("from .fa4 import get_fa4_varlen_func", "")
        (checkpoint / "amplify.py").write_text(source)
        saved_config = json.loads((checkpoint / "config.json").read_text())
        saved_config["auto_map"] = {
            key: "amplify." + value.rsplit(".", 1)[1]
            for key, value in saved_config["auto_map"].items()
        }
        (checkpoint / "config.json").write_text(json.dumps(saved_config))
        for name in ("configuration_amplify.py", "fa4.py", "modeling_amplify.py"):
            (checkpoint / name).unlink()
    (checkpoint / "unrelated.py").write_text(
        "raise RuntimeError('Not a checkpoint dependency')\n"
    )
    data = root / "data"
    data.mkdir()
    rows = []
    rng = np.random.default_rng(42)
    for i in range(65):
        sequence = "A" * (length - 4) + "".join(
            "ACDEFGHIKLMNPQRSTVWY"[(i // 20**j) % 20] for j in range(4)
        )
        path = data / f"{i}.parquet"
        row = {
            "id": f"fixture-{i:03d}",
            "protein_id": str(i),
            "chain": "A",
            "source": "atlas",
            "split": "train" if i < 64 else "validation",
            "sequence": sequence,
            "residue_ids": [f"{j + 1}:" for j in range(length)],
            "embedding_file": path.name,
        }
        values = rng.standard_normal((length, dimension)).astype(np.float32)
        table = pa.table(
            {
                "record_id": pa.array([row["id"]] * length),
                **{
                    name: pa.array([row.get(name)] * length, type=pa.string())
                    for name in ("protein_id", "chain", "source", "split", "cluster_id")
                },
                "residue_index": pa.array(np.arange(length, dtype=np.int32)),
                "residue_id": pa.array(row["residue_ids"]),
                "amino_acid": pa.array(list(sequence)),
                **{name: pa.array(values[:, j]) for j, name in enumerate(features)},
            }
        ).replace_schema_metadata(
            {
                b"embedding_format": b"residue-by-dimension-float32",
                b"embedding_dimension": str(dimension).encode(),
            }
        )
        pq.write_table(table, path)
        rows.append(row)
    (data / "dataset.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "embedding_format": "parquet_per_protein_v1",
                    "embedding_schema": {"feature_columns": features},
                    "preparation_note": "producer provenance is preserved",
                },
                "records": rows,
            }
        )
    )
    if sys.argv[3] == "backbone":
        shards = root / "backbones" / "shards"
        shards.mkdir(parents=True)
        (root / "teacher").mkdir()
        for split in ("train", "validation"):
            selected = [row for row in rows if row["split"] == split]
            pq.write_table(
                pa.table(
                    {
                        "id": [row["id"] for row in selected],
                        "sequence": [row["sequence"] for row in selected],
                        "length": [length] * len(selected),
                        "coordinates": [
                            (np.arange(length * 9, dtype="<f4") + index + 1).tobytes()
                            for index, _ in enumerate(selected)
                        ],
                        "ptm": [0.9] * len(selected),
                        "mean_plddt": [0.9] * len(selected),
                    }
                ),
                shards / f"{split}-00000.parquet",
            )


def train():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from modules.post_train.src.config import PostTrainingConfig
    from modules.post_train.src.model.lora import merged_state_dict
    from modules.post_train.src.runners import latent_alignment

    load = latent_alignment.load_student
    export = latent_alignment.export_student
    before = {}
    tracker = Mock()
    sdk = SimpleNamespace(
        init=Mock(return_value=tracker),
        Settings=Mock(),
        run=tracker,
        log=tracker.log,
    )

    def observed_load(*args, **kwargs):
        student = load(*args, **kwargs)
        before["encoder"] = next(student.amplify.parameters()).detach().clone()
        before["decoder"] = next(student.lm_head.parameters()).detach().clone()
        before["qkv"] = (
            student.amplify.layers[0].attention.qkv_proj.weight.detach().clone()
        )
        if sys.argv[3] == "single":
            sys.modules["wandb"] = sdk
        return student

    def observed_export(model, checkpoint, output):
        lora = config.lora.enabled
        assert not torch.equal(
            before["qkv"], model.student.amplify.layers[0].attention.qkv_proj.weight
        )
        # LoRA freezes the embeddings and the decoder; latent-only runs never touch the decoder.
        assert (
            torch.equal(before["encoder"], next(model.student.amplify.parameters()))
            == lora
        )
        assert torch.equal(
            before["decoder"], next(model.student.lm_head.parameters())
        ) == (config.mlm.loss_weight == 0 or lora)
        model.student.eval()
        with torch.no_grad():
            logits = model.student(input_ids=probe, attention_mask=attention).logits
        state = merged_state_dict(model.student)
        torch.save({"state": state, "logits": logits}, root / "expected.pt")
        return export(model, checkpoint, output)

    latent_alignment.load_student = observed_load
    latent_alignment.export_student = observed_export
    config = PostTrainingConfig.model_validate(
        {
            "method": "latent_alignment",
            "seed": 123,
            "student": {"checkpoint": str(checkpoint), "trust_remote_code": True},
            "dataset": {"path": str(root / "data")},
            "output_dir": str(output),
            "alignment": {
                "loss": "siglip",
                "pool_proteins": 32,
                "initial_bias": -2.0,
            },
            # Latent-only: exercises the skipped masked forward through the runner.
            "mlm": {"loss_weight": 0.0},
            "lora": {"enabled": True, "rank": 2},
            # max_steps stops mid-way through epoch 2 (2 updates per epoch).
            "training": {
                "device": "cpu",
                "batch_size": 32,
                "microbatch_size": 16,
                "max_steps": 3,
                "checkpoint_steps": [1, 2, 3],
            },
        }
    )
    if sys.argv[3] == "backbone":

        class FakeTeacher:
            embedding_dim = dimension
            calls = 0

            def __init__(self, checkpoint, device):
                self.device = device

            def encode_batch(self, coordinates):
                FakeTeacher.calls += 1
                return [
                    torch.from_numpy(
                        value.reshape(len(value), 9)[:, :dimension].copy()
                    ).to(self.device)
                    for value in coordinates
                ]

        latent_alignment.MiAEEncoder = FakeTeacher
        config = PostTrainingConfig.model_validate(
            {
                **config.model_dump(),
                "dataset": {
                    "kind": "backbone_pool",
                    "path": str(root / "backbones"),
                    "min_ptm": 0.8,
                    "min_mean_plddt": 0.8,
                },
                "teacher": {"checkpoint": str(root / "teacher")},
            }
        )
    if sys.argv[3] == "single":
        config = PostTrainingConfig.model_validate(
            {
                **config.model_dump(),
                "alignment": {
                    "projection_dim": 12,
                    "pool_proteins": 16,
                    "loss_weight": 0.2,
                    "initial_temperature": 0.2,
                    "min_inverse_temperature": 0.5,
                },
                "mlm": {
                    "loss_weight": 0.4,
                    "mask_probability": 1.0,
                    "mask_replace_probability": 1.0,
                    "random_replace_probability": 0.0,
                },
                "training": {
                    **config.training.model_dump(),
                    "epochs": 2,
                    "max_steps": None,
                    "batch_size": 48,
                    "microbatch_size": 8,
                    "betas": (0.8, 0.9),
                    "weight_decay": 0.02,
                    "gradient_clip": 0.5,
                    "validation_interval": 1,
                },
                "lora": {"enabled": False},
                "wandb": {"enabled": True},
            }
        )
    run_record = latent_alignment.run(config)
    if sys.argv[3] == "backbone":
        assert FakeTeacher.calls > 0
    assert run_record["status"] == "completed"
    expected_source = "amplify.py" if sys.argv[3] == "single" else "modeling_amplify.py"
    steps_per_epoch = -(-64 // config.training.batch_size)
    steps = config.training.max_steps or config.training.epochs * steps_per_epoch
    epochs = -(-steps // steps_per_epoch)
    assert run_record["results"]["training"]["steps"] == steps
    assert run_record["results"]["training"]["epochs"] == epochs
    assert run_record["checkpoint"]["selection"] == (
        f"final_after_{steps}_steps"
        if config.training.max_steps
        else f"final_after_{epochs}_epochs"
    )
    assert run_record["results"]["training"]["dropped_proteins_per_epoch"] == 0
    assert run_record["results"]["training"]["proteins"] == 64
    if sys.argv[3] == "backbone":
        assert (
            run_record["provenance"]["dataset_metadata"]["eligible_training_records"]
            == 64
        )
        assert run_record["provenance"]["seeds"]["sampling"] == config.seed
    else:
        assert (
            run_record["provenance"]["dataset_metadata"]["preparation_note"]
            == "producer provenance is preserved"
        )
    resolved = run_record["config"]
    assert resolved["training"]["device"] == "cpu"
    assert resolved["dataset"]["path"] == str(
        (root / ("backbones" if sys.argv[3] == "backbone" else "data")).absolute()
    )
    assert run_record["provenance"]["hub_revision"] is None
    assert resolved["mlm"]["loss_weight"] == config.mlm.loss_weight
    training_metrics = run_record["results"]["training"]["metrics"]
    assert ("mlm" in training_metrics) == (config.mlm.loss_weight > 0)
    assert training_metrics["total"] == (
        config.mlm.loss_weight * training_metrics.get("mlm", 0.0)
        + config.alignment.loss_weight * training_metrics["latent"]
    )
    assert run_record["results"]["validation"]["mlm"] > 0
    assert run_record["checkpoint"]["path"] == str(output / "amplify")
    assert json.loads((output / "run.json").read_text()) == run_record
    expected_steps = [
        *[step for step in config.training.checkpoint_steps if step <= steps],
        steps,
    ]
    assert {path.name for path in output.iterdir()} == {
        "amplify",
        "run.json",
        "training_state.pt",
        "record_trace.jsonl",
        "step_1",
        "step_2",
        "step_3",
    }
    assert [item["step"] for item in run_record["checkpoints"]] == expected_steps
    assert all((output / f"step_{step}" / "amplify").is_dir() for step in (1, 2, 3))
    assert all(
        (output / f"step_{step}" / "training_state.pt").is_file() for step in (1, 2, 3)
    )
    assert run_record["results"]["training"]["verified_passes"][0] == {
        "epoch": 1,
        "records": 64,
        "unique_records": 64,
    }

    if sys.argv[3] == "split":
        from unittest.mock import patch

        from modules.post_train.src.runners.latent_alignment import run

        baseline = torch.load(output / "training_state.pt", weights_only=False)
        resume_output = root / "resumed_output"
        partial = config.model_copy(
            update={
                "output_dir": resume_output,
                "training": config.training.model_copy(update={"max_steps": 1}),
            }
        )
        run(partial)
        resumed_config = partial.model_copy(
            update={
                "training": partial.training.model_copy(update={"max_steps": 3}),
                "resume_from": resume_output / "step_1" / "training_state.pt",
            }
        )
        with patch.object(torch, "load", wraps=torch.load) as load_spy:
            run(resumed_config)
        resume_load = next(
            call
            for call in load_spy.call_args_list
            if call.args and call.args[0] == resumed_config.resume_from
        )
        assert resume_load.kwargs["map_location"] == "cpu"
        resumed = torch.load(resume_output / "training_state.pt", weights_only=False)
        assert baseline["step"] == resumed["step"] == 3
        for name, value in baseline["model"].items():
            assert torch.equal(value, resumed["model"][name]), name
        assert any("logit_bias" in name for name in baseline["model"])
        assert any("lora_" in name for name in baseline["model"])
        assert (
            baseline["optimizer"]["param_groups"]
            == resumed["optimizer"]["param_groups"]
        )
        for parameter, values in baseline["optimizer"]["state"].items():
            for name, value in values.items():
                assert torch.equal(
                    value, resumed["optimizer"]["state"][parameter][name]
                )
        assert baseline["rng"][0] == resumed["rng"][0]
        assert baseline["rng"][1][0] == resumed["rng"][1][0]
        np.testing.assert_array_equal(baseline["rng"][1][1], resumed["rng"][1][1])
        assert baseline["rng"][1][2:] == resumed["rng"][1][2:]
        assert torch.equal(baseline["rng"][2], resumed["rng"][2])
        assert torch.equal(baseline["stream"]["order"], resumed["stream"]["order"])
        assert baseline["stream"]["position"] == resumed["stream"]["position"]
        assert (output / "record_trace.jsonl").read_bytes() == (
            resume_output / "record_trace.jsonl"
        ).read_bytes()
    assert [entry["step"] for entry in run_record["checkpoints"]] == expected_steps
    assert run_record["checkpoints"][-1]["path"] == str(output / "amplify")
    assert run_record["checkpoints"][-1]["step"] == steps
    # The last update is validated even when it falls mid-epoch.
    if run_record["checkpoints"][-1]["step"] == run_record["checkpoints"][-2]["step"]:
        assert (
            run_record["checkpoints"][-1]["validation"]
            == run_record["checkpoints"][-2]["validation"]
        )
    else:
        assert (
            run_record["checkpoints"][-1]["validation"]
            != run_record["checkpoints"][-2]["validation"]
        )
    for entry in run_record["checkpoints"][:-1]:
        assert (Path(entry["path"]) / expected_source).is_file()
        assert "latent" in entry["validation"]
    assert (output / "amplify" / expected_source).is_file()
    assert not (output / "amplify/unrelated.py").exists()
    if sys.argv[3] == "single":
        assert [call.kwargs["step"] for call in tracker.log.call_args_list] == [
            0,
            *range(1, steps + 1),
        ]
        assert tracker.log.call_args_list[-1].args[0]["train/total"] == (
            run_record["results"]["training"]["metrics"]["total"]
        )
        # Effective temperature (InfoNCE here, so no SigLIP bias is logged).
        assert 0 < tracker.log.call_args_list[-1].args[0]["train/temperature"] <= 2.0
        assert "train/logit_bias" not in tracker.log.call_args_list[-1].args[0]
        assert tracker.log.call_args_list[-1].args[0]["validation/mlm"] == (
            run_record["results"]["validation"]["mlm"]
        )
        tracker.finish.assert_called_once_with(exit_code=0)
    try:
        latent_alignment.run(config)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Existing output was not protected.")


def reload():
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    student = AutoModelForMaskedLM.from_pretrained(
        output / "amplify",
        trust_remote_code=True,
        local_files_only=True,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(
        output / "amplify",
        trust_remote_code=True,
        local_files_only=True,
    )
    assert tokenizer("AML")["input_ids"] == probe.tolist()[0]
    expected = torch.load(root / "expected.pt", weights_only=True)
    assert set(student.state_dict()) == set(expected["state"])
    for name, value in student.state_dict().items():
        torch.testing.assert_close(value, expected["state"][name], rtol=0, atol=0)
    with torch.no_grad():
        logits = student(input_ids=probe, attention_mask=attention).logits
    torch.testing.assert_close(logits, expected["logits"], rtol=0, atol=0)


if __name__ == "__main__":
    {"build": build, "train": train, "reload": reload}[sys.argv[1]]()
