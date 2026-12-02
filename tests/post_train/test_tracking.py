import json
import random
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from modules.post_train.src.config import PostTrainingConfig, WandbConfig
from modules.post_train.src.trainers.latent_alignment import capture_rng
from modules.post_train.src.utils.tracking import (
    LocalMetrics,
    RecordTrace,
    log_wandb,
    wandb_metrics,
    wandb_run,
)


def test_record_trace_preserves_order_and_cluster_ids(tmp_path):
    path = tmp_path / "sampled_records.jsonl"
    with RecordTrace(path) as trace:
        trace.log(1, ["id_b", "id_a"], cluster_ids=["clu_2", "clu_1"])
        trace.log(2, ["id_a", "id_c"])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == [
        {"step": 1, "record_ids": ["id_b", "id_a"], "cluster_ids": ["clu_2", "clu_1"]},
        {"step": 2, "record_ids": ["id_a", "id_c"]},
    ]
    with pytest.raises(FileExistsError), RecordTrace(path):
        pass


def test_local_metrics_flush_and_preserve_rows_on_failure(tmp_path):
    path = tmp_path / "metrics.jsonl"
    with (
        pytest.raises(RuntimeError, match="training failed"),
        LocalMetrics(path) as metrics,
    ):
        metrics.log("validation", {"step": 0, "validation": {"mlm": 2.0}})
        metrics.log("train", {"step": 1, "total": 1.5, "processed_residues": 64})
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert [row["event"] for row in rows] == ["validation", "train"]
        assert rows[1]["processed_residues"] == 64
        assert rows[1]["elapsed_seconds"] >= rows[0]["elapsed_seconds"] >= 0
        with pytest.raises(ValueError):
            metrics.log("train", {"step": 2, "total": float("nan")})
        raise RuntimeError("training failed")
    assert len(path.read_text().splitlines()) == 2
    with pytest.raises(FileExistsError), LocalMetrics(path):
        pass


@pytest.fixture
def reporting_config(tmp_path):
    return PostTrainingConfig(
        student={"checkpoint": "/unused/student"},
        dataset={"path": "/unused/data"},
        output_dir=tmp_path,
    )


def test_disabled_wandb_does_not_start_or_log(reporting_config, tmp_path, monkeypatch):
    reporting_config.wandb = WandbConfig(enabled=False)
    sdk = SimpleNamespace(run=None, init=Mock(), log=Mock())
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    with wandb_run(reporting_config, tmp_path, {}, torch.device("cpu")):
        log_wandb({"train/loss": 1.0}, step=1, device=torch.device("cpu"))
    sdk.init.assert_not_called()
    sdk.log.assert_not_called()


def consume_rng(*args, **kwargs):
    random.random()
    np.random.random()
    torch.rand(1)


def test_wandb_logs_namespaced_metrics_without_changing_training_rng(
    reporting_config,
    tmp_path,
    monkeypatch,
):
    tracker = Mock()
    tracker.log.side_effect = consume_rng

    def initialize(**kwargs):
        consume_rng()
        return tracker

    sdk = SimpleNamespace(
        init=Mock(side_effect=initialize),
        Settings=Mock(),
        run=tracker,
        log=tracker.log,
    )
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    reporting_config.wandb = WandbConfig(enabled=True, run_name="cpu-fixture")
    device = torch.device("cpu")
    before = capture_rng(device)
    resolved = {"training": {"device": "cpu"}}
    with wandb_run(reporting_config, tmp_path, resolved, device):
        rows = [
            {"step": 0, "validation": {"mlm": 2.0, "sources": {"atlas": 2.0}}},
            {
                "step": 1,
                "total": 3.0,
                "gradient_norms_before_clipping": {"encoder": 0.5},
            },
        ]
        for row in rows:
            log_wandb(wandb_metrics(row), step=row["step"], device=device)
    after = capture_rng(device)
    assert before[0] == after[0]
    np.testing.assert_equal(before[1], after[1])
    assert torch.equal(before[2], after[2])
    assert sdk.init.call_args.kwargs["config"] == resolved
    assert "mode" not in sdk.init.call_args.kwargs
    assert "dir" not in sdk.init.call_args.kwargs
    sdk.Settings.assert_called_once_with(disable_code=True, disable_git=True)
    assert tracker.log.call_args_list[0].kwargs == {"step": 0}
    assert tracker.log.call_args_list[0].args[0] == {
        "validation/mlm": 2.0,
        "validation/sources/atlas": 2.0,
    }
    assert tracker.log.call_args_list[1].args[0] == {
        "train/total": 3.0,
        "train/gradient_norms_before_clipping/encoder": 0.5,
    }
    tracker.finish.assert_called_once_with(exit_code=0)


def test_wandb_run_is_finished_as_failed(reporting_config, tmp_path, monkeypatch):
    tracker = Mock()
    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(
            init=Mock(return_value=tracker),
            Settings=Mock(),
        ),
    )
    reporting_config.wandb.enabled = True
    with (
        pytest.raises(RuntimeError, match="training failed"),
        wandb_run(reporting_config, tmp_path, {}, torch.device("cpu")),
    ):
        raise RuntimeError("training failed")
    tracker.finish.assert_called_once_with(exit_code=1)
