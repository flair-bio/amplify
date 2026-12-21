import copy
import math
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from modules.post_train.src.config import AlignmentConfig, LoRAConfig, MLMConfig, TrainingConfig
from modules.post_train.src.model.alignment import AlignmentModel, forward
from modules.post_train.src.model.lora import add_lora, merged_state_dict
from modules.post_train.src.trainers.latent_alignment import (
    cached_backward, gradient_norms, make_optimizer, validate,
)
from modules.post_train.src.utils.seed import capture_rng, seed_everything


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, 12)
        self.dense = nn.Linear(12, 12)
        self.dropout = nn.Dropout(0.25)
        self.norm = nn.LayerNorm(12)
        self.last_residual = None

    def forward(self, ids):
        # Exercise all replayed RNG streams, not just Torch dropout.
        scale = 1 + (random.random() + np.random.random()) * 0.01 if self.training else 1
        residual = self.dense(self.dropout(self.embedding(ids))).tanh() * scale
        self.last_residual = residual
        return self.norm(residual)


class TinyStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=12)
        self.amplify = TinyBackbone()
        self.lm_head = nn.Sequential(nn.Linear(12, 20), nn.GELU(), nn.Linear(20, 32))

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(logits=self.lm_head(self.amplify(input_ids)))


def toy_batch(length, no_mlm=False):
    ids = torch.arange(length + 2).unsqueeze(0) % 20 + 12
    ids[0, 0], ids[0, -1] = 3, 4
    residues = torch.ones_like(ids, dtype=torch.bool)
    residues[:, [0, -1]] = False
    labels = torch.full_like(ids, -100)
    if not no_mlm:
        labels[:, 1::2] = ids[:, 1::2]
        labels[~residues] = -100
    masked = ids.clone()
    masked[labels != -100] = 2
    return {
        "clean_input_ids": ids, "input_ids": masked, "residue_mask": residues,
        "mlm_labels": labels, "attention_mask": torch.ones_like(ids, dtype=torch.bool),
        "embeddings": torch.randn(length, 1024, dtype=torch.float64, requires_grad=True),
    }


def assert_rng_equal(expected, actual):
    assert expected[0] == actual[0]
    assert expected[1][0] == actual[1][0]
    np.testing.assert_array_equal(expected[1][1], actual[1][1])
    assert expected[1][2:] == actual[1][2:]
    assert torch.equal(expected[2], actual[2])


@pytest.mark.parametrize("empty_mlm,nondefault,pool_microbatches,loss,latent_only", [
    (False, False, 4, "infonce", False),
    (False, True, 2, "infonce", False),
    (True, True, 4, "infonce", False),
    (False, False, 4, "siglip", False),
    (False, True, 2, "siglip", False),
    (False, False, 4, "infonce", True),
    (False, True, 2, "siglip", True),
])
def test_dense_vs_cached_loss_gradients_update_and_rng(
    empty_mlm, nondefault, pool_microbatches, loss, latent_only
):
    seed_everything(29)
    alignment = AlignmentConfig(
        projection_dim=7, loss_weight=0.2, initial_temperature=0.2,
        min_inverse_temperature=8.0,
    ) if nondefault else AlignmentConfig()
    alignment = alignment.model_copy(update={"loss": loss, "initial_bias": -2.0})
    mlm_weight = 0.0 if latent_only else 0.4 if nondefault else 1.0
    options = TrainingConfig(
        encoder_lr=2e-5, head_lr=2e-3, betas=(0.8, 0.9),
        weight_decay=0.03, gradient_clip=0.3,
    ) if nondefault else TrainingConfig()
    cached = AlignmentModel(TinyStudent(), alignment, teacher_dim=1024).double().train()
    direct = copy.deepcopy(cached)
    with torch.no_grad():
        direct.logit_scale.copy_(torch.tensor(math.log(1 / alignment.initial_temperature)))
    batches = [toy_batch(length, no_mlm=empty_mlm or i == 1)
               for i, length in enumerate((4, 7, 5, 9))]
    seed_everything(471)
    # Dense RNG order: every clean forward, then every masked forward (if MLM is on).
    outputs = [forward(direct, batch, mlm=False) for batch in batches]
    count = sum(int((batch["mlm_labels"] != -100).sum()) for batch in batches)
    mlm = torch.zeros((), dtype=torch.float64)
    for batch in batches if not latent_only else []:
        logits = forward(direct, batch, align=False)["mlm_logits"]
        kept = batch["mlm_labels"] != -100
        mlm = mlm + logits.sum() * 0
        if kept.any():
            mlm = mlm + F.cross_entropy(logits[kept], batch["mlm_labels"][kept], reduction="sum")
    mlm = mlm / max(1, count)
    total_residues = sum(len(output["sequence"]) for output in outputs)
    latent = mlm.new_zeros(())
    for begin in range(0, len(outputs), pool_microbatches):
        sequence = torch.cat([output["sequence"] for output in outputs[begin:begin + pool_microbatches]])
        structure = torch.cat([output["structure"] for output in outputs[begin:begin + pool_microbatches]])
        logits = direct.logit_scale.exp().clamp_min(alignment.min_inverse_temperature) * (sequence @ structure.T)
        target = torch.arange(len(sequence))
        if loss == "siglip":
            labels = 2 * torch.eye(len(sequence), dtype=logits.dtype) - 1
            pool_loss = -F.logsigmoid(labels * (logits + direct.logit_bias)).sum() / len(sequence)
        else:
            pool_loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
        latent = latent + (len(sequence) / total_residues) * pool_loss
    (mlm_weight * mlm + alignment.loss_weight * latent).backward()
    direct_rng = capture_rng(torch.device("cpu"))

    seed_everything(471)
    metrics = cached_backward(
        cached,
        batches,
        pool_microbatches,
        mlm_weight=mlm_weight,
        anchor_chunk_size=3,
        verify_replay=True,
    )
    assert_rng_equal(direct_rng, capture_rng(torch.device("cpu")))
    for (name, expected), (other, actual) in zip(direct.named_parameters(), cached.named_parameters()):
        assert name == other
        # Without MLM, the decoder and final norm (after pre-norm features) are unused.
        if latent_only and name.startswith(("student.lm_head.", "student.amplify.norm.")):
            assert expected.grad is None and actual.grad is None
            continue
        assert expected.grad is not None and actual.grad is not None
        torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-10, atol=1e-11)
    assert all(batch["embeddings"].grad is None for batch in batches)
    if latent_only:
        assert "mlm" not in metrics
    else:
        assert metrics["mlm"] == pytest.approx(float(mlm.detach()), abs=1e-12)
    assert metrics["latent"] == pytest.approx(float(latent.detach()), abs=1e-12)
    assert metrics["total"] == pytest.approx(
        float((mlm_weight * mlm + alignment.loss_weight * latent).detach()), abs=1e-12
    )
    if not empty_mlm:
        assert all(value > 0 for role, value in gradient_norms(cached).items()
                   if (not nondefault or role != "temperature")
                   and (not latent_only or role != "mlm_decoder"))
    for model in (direct, cached):
        if model is direct:
            optimizer = torch.optim.AdamW([
                {"params": model.student.parameters(), "lr": options.encoder_lr},
                {"params": [p for name, p in model.named_parameters()
                            if not name.startswith("student.")], "lr": options.head_lr},
            ], betas=options.betas, weight_decay=options.weight_decay)
        else:
            optimizer = make_optimizer(model, options)
        torch.nn.utils.clip_grad_norm_(model.parameters(), options.gradient_clip, error_if_nonfinite=True)
        optimizer.step()
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(0.5)
        optimizer.step()
    for expected, actual in zip(direct.parameters(), cached.parameters()):
        torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)


def test_adapter_uses_pre_norm_and_removes_hook_on_error():
    model = AlignmentModel(TinyStudent(), teacher_dim=1024).double().eval()
    batch = toy_batch(4)
    result = model(batch, mlm=False)
    residual = model.student.amplify.last_residual[batch["residue_mask"]]
    expected = F.normalize(model.sequence_projection(residual), dim=-1)
    torch.testing.assert_close(result["sequence"], expected)
    assert not model.student.amplify.norm._forward_pre_hooks
    original = model.student.forward
    calls = 0

    def fail_clean(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("clean failed")
        return original(**kwargs)

    model.student.forward = fail_clean
    with pytest.raises(RuntimeError, match="clean failed"):
        model(batch)
    assert not model.student.amplify.norm._forward_pre_hooks


def test_lora_starts_from_student_trains_only_adapters_and_merges():
    student = TinyStudent().eval()
    batch = toy_batch(4)
    expected = student(batch["input_ids"], batch["attention_mask"]).logits
    original = set(student.state_dict())
    assert add_lora(student, LoRAConfig(target_modules=["dense"], rank=2)) == 1
    torch.testing.assert_close(student(batch["input_ids"], batch["attention_mask"]).logits, expected)
    trainable = {name for name, p in student.named_parameters() if p.requires_grad}
    assert trainable == {
        "amplify.dense.parametrizations.weight.0.lora_a",
        "amplify.dense.parametrizations.weight.0.lora_b",
    }
    with torch.no_grad():
        student.amplify.dense.parametrizations.weight[0].lora_b.fill_(0.1)
    merged = merged_state_dict(student)
    assert set(merged) == original
    torch.testing.assert_close(merged["amplify.dense.weight"], student.amplify.dense.weight)
    with pytest.raises(ValueError, match="matched no linear layers"):
        add_lora(TinyStudent(), LoRAConfig(target_modules=["missing"]))


@pytest.mark.parametrize("mask_probability", [0.15, 1.0])
def test_validation_is_fixed_and_preserves_rng_and_mode(sharded_factory, vocabulary, mask_probability):
    from modules.post_train.src.config import DatasetConfig
    from modules.post_train.src.dataset.dataset import load_dataset

    root, _, _ = sharded_factory(train_lengths=(64,), val_lengths=(65, 66), dimension=7, train_shards=1)
    data = load_dataset(DatasetConfig(path=str(root)))
    validation = list(data.iter_split("validation", batch_size=2))
    model = AlignmentModel(TinyStudent(), teacher_dim=7).train()
    mlm = MLMConfig(mask_probability=mask_probability)
    seed_everything(91)
    rng = capture_rng(torch.device("cpu"))
    first = validate(model, data, 17, torch.device("cpu"), vocabulary=vocabulary, mlm=mlm)
    assert model.training
    assert_rng_equal(rng, capture_rng(torch.device("cpu")))
    assert first == validate(model, data, 17, torch.device("cpu"), vocabulary=vocabulary, mlm=mlm)
    assert first["masked_residues"] > 0
    assert first["proteins"] == len(validation)
    assert first["aligned_residues"] == sum(len(row.sequence) for row in validation)
    assert 0 <= first["retrieval_accuracy"] <= 1
    if mask_probability == 1:
        assert first["masked_residues"] == sum(len(row.sequence) for row in validation)
        many_records = [validation[0]] * 33
        full_validation = validate(
            model, many_records, 17, torch.device("cpu"), vocabulary=vocabulary, mlm=mlm
        )
        assert full_validation["proteins"] == len(many_records)
        assert full_validation["masked_residues"] == sum(len(row.sequence) for row in many_records)


@pytest.mark.parametrize("pool_proteins,microbatch_size", [(1, 1), (2, 1), (2, 2)])
def test_validation_latent_matches_direct_pools(sharded_factory, vocabulary, pool_proteins, microbatch_size):
    from modules.post_train.src.config import DatasetConfig
    from modules.post_train.src.dataset.collator import collate_records
    from modules.post_train.src.dataset.dataset import load_dataset

    root, _, _ = sharded_factory(train_lengths=(64,), val_lengths=(5, 9), dimension=7, train_shards=1)
    data = load_dataset(DatasetConfig(path=str(root)))
    ordered = list(data.iter_split("validation", batch_size=2))
    seed_everything(5)
    model = AlignmentModel(TinyStudent(), teacher_dim=7).eval()
    loss, correct, residues = 0.0, 0, 0
    with torch.no_grad():
        for begin in range(0, len(ordered), pool_proteins):
            batch = collate_records(
                ordered[begin:begin + pool_proteins], torch.Generator().manual_seed(0), "cpu",
                vocabulary=vocabulary,
            )
            output = forward(model, batch)
            logits = model.logit_scale.exp() * (output["sequence"] @ output["structure"].T)
            target = torch.arange(len(logits))
            loss += len(logits) * float(F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
            correct += int((logits.argmax(dim=-1) == target).sum())
            residues += len(logits)
    metrics = validate(
        model, data, 17, torch.device("cpu"), vocabulary=vocabulary,
        pool_proteins=pool_proteins, microbatch_size=microbatch_size, anchor_chunk_size=3,
    )
    assert metrics["aligned_residues"] == residues
    assert metrics["latent"] == pytest.approx(loss / residues, rel=1e-5)
    if microbatch_size == pool_proteins:
        assert metrics["retrieval_accuracy"] == correct / residues


def test_cached_backward_handles_partial_final_batch_and_pool():
    # 5 microbatches with pool_microbatches=2 -> pools of sizes (2, 2, 1).
    alignment = AlignmentConfig(loss="infonce", loss_weight=0.5)
    seed_everything(31)
    cached_model = AlignmentModel(TinyStudent(), alignment, teacher_dim=1024).double().train()
    direct_model = copy.deepcopy(cached_model)
    batches = [toy_batch(length=4 + (idx % 3)) for idx in range(5)]

    # Direct reference: three pools (2, 2, 1), matching dense RNG order.
    seed_everything(471)
    outputs = [forward(direct_model, batch, mlm=False) for batch in batches]
    count = sum(int((batch["mlm_labels"] != -100).sum()) for batch in batches)
    mlm_loss = torch.zeros((), dtype=torch.float64)
    for batch in batches:
        logits = forward(direct_model, batch, align=False)["mlm_logits"]
        kept = batch["mlm_labels"] != -100
        mlm_loss = mlm_loss + F.cross_entropy(logits[kept], batch["mlm_labels"][kept], reduction="sum")
    mlm_loss = mlm_loss / max(1, count)
    total_residues = sum(len(output["sequence"]) for output in outputs)
    latent = mlm_loss.new_zeros(())
    for begin in range(0, len(outputs), 2):
        sequence = torch.cat([output["sequence"] for output in outputs[begin:begin + 2]])
        structure = torch.cat([output["structure"] for output in outputs[begin:begin + 2]])
        logits = direct_model.logit_scale.exp() * (sequence @ structure.T)
        target = torch.arange(len(sequence))
        pool_loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
        latent = latent + (len(sequence) / total_residues) * pool_loss
    (1.0 * mlm_loss + alignment.loss_weight * latent).backward()

    seed_everything(471)
    cached = cached_backward(
        cached_model,
        batches,
        2,
        mlm_weight=1.0,
        anchor_chunk_size=3,
        verify_replay=True,
    )

    assert cached["mlm"] == pytest.approx(float(mlm_loss.detach()), rel=1e-6)
    assert cached["latent"] == pytest.approx(float(latent.detach()), rel=1e-6)
    for (name, p_cached), (_, p_direct) in zip(cached_model.named_parameters(), direct_model.named_parameters()):
        torch.testing.assert_close(p_cached.grad, p_direct.grad, rtol=1e-5, atol=1e-6, msg=name)


def test_validate_streams_sharded_dataset(sharded_factory, vocabulary):
    from modules.post_train.src.config import DatasetConfig
    from modules.post_train.src.dataset.dataset import load_dataset

    root, _, _ = sharded_factory(train_lengths=(6, 7), val_lengths=(5, 6, 7), dimension=7, train_shards=1)
    data = load_dataset(DatasetConfig(path=str(root)))
    val_records = list(data.iter_split("validation", batch_size=1))
    seed_everything(9)
    model = AlignmentModel(TinyStudent(), teacher_dim=7).eval()
    streamed = validate(
        model, data, 17, torch.device("cpu"), vocabulary=vocabulary,
        pool_proteins=2, microbatch_size=1, anchor_chunk_size=3,
    )
    direct = validate(
        model, val_records, 17, torch.device("cpu"), vocabulary=vocabulary,
        pool_proteins=2, microbatch_size=1, anchor_chunk_size=3,
    )
    assert streamed["aligned_residues"] == direct["aligned_residues"]
    assert streamed["latent"] == pytest.approx(direct["latent"], rel=1e-5)
    assert streamed["mlm"] == pytest.approx(direct["mlm"], rel=1e-5)


def test_runner_sharded_checkpoint_steps_partial_batch_and_failed_status(
    sharded_factory, tmp_path,
):
    import json
    from unittest.mock import patch
    from post_train_fixtures import write_tokenizer

    from modules.post_train.src.config import PostTrainingConfig
    from modules.post_train.src.runners import latent_alignment

    root, _, _ = sharded_factory(train_lengths=(6, 7, 8, 9, 10), val_lengths=(5, 6), dimension=7)
    student_dir = write_tokenizer(tmp_path / "fake_student")
    output = tmp_path / "run_out"
    config = PostTrainingConfig.model_validate({
        "student": {"checkpoint": str(student_dir)},
        "dataset": {"path": str(root)},
        "output_dir": str(output),
        "alignment": {"projection_dim": 8, "pool_proteins": 2},
        "training": {
            "device": "cpu",
            "epochs": 1,
            "batch_size": 4,
            "microbatch_size": 1,
            "validation_interval": 10,
            "checkpoint_steps": [1],
        },
    })

    def fake_load_student(checkpoint, device, **_kwargs):
        return TinyStudent().to(device)

    def fake_export(model, checkpoint, destination):
        target = destination / "amplify"
        target.mkdir(parents=True, exist_ok=True)
        (target / "weights.txt").write_text("ok")
        return target

    with patch.object(latent_alignment, "load_student", side_effect=fake_load_student), \
            patch.object(latent_alignment, "export_student", side_effect=fake_export):
        record = latent_alignment.run(config)

    assert record["status"] == "completed"
    assert record["provenance"]["dataset_metadata"]["teacher_model"] == "MiAE-L"
    assert record["results"]["training"]["steps"] == 2  # ceil(5 / 4) = 2 (batch 4 + partial batch 1)
    assert record["results"]["training"]["dropped_proteins_per_epoch"] == 0
    assert (output / "step_1" / "amplify" / "weights.txt").is_file()
    assert (output / "amplify" / "weights.txt").is_file()
    assert [entry["step"] for entry in record["checkpoints"]] == [1, 2]
    assert [entry["path"] for entry in record["checkpoints"]] == [
        str(output / "step_1" / "amplify"),
        str(output / "amplify"),
    ]

    # Verify failed status is recorded in run.json when training raises.
    fail_out = tmp_path / "fail_out"
    fail_config = config.model_copy(update={"output_dir": fail_out})
    with patch.object(latent_alignment, "load_student", side_effect=fake_load_student), \
            patch.object(latent_alignment, "cached_backward", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            latent_alignment.run(fail_config)
    saved = json.loads((fail_out / "run.json").read_text())
    assert saved["status"] == "failed"
    assert saved["failure"] == {"type": "RuntimeError", "message": "boom"}
