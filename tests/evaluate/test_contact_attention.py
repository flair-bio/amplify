"""Focused tests for the fixed CASP attention predictor."""

import torch
from transformers import EsmConfig, EsmModel

from modules.evaluate.src.config import TuneConfig
from modules.evaluate.src.controls.contact import (
    build_contact_controls,
    contact_control_settings,
)
from modules.evaluate.src.dataset.contact import (
    ContactAlignment,
    ContactChain,
    ContactDataset,
    ContactUnit,
    candidate_pairs,
)
from modules.evaluate.src.model.contact_attention import (
    ATTENTION_C,
    ContactAttentionModel,
)
from modules.evaluate.src.model.contact_features import contact_fitting_identity
from modules.evaluate.src.model.contact_model import load_contact_model
from modules.evaluate.src.model.factory import Predictor
from modules.evaluate.src.trainers.contact import (
    fit_contact_attention_head,
    fit_contact_predictor,
)


def small_amplify_trunk():
    from modules.pretrain.src.model.configuration_amplify import AMPLIFYConfig
    from modules.pretrain.src.model.modeling_amplify import AMPLIFYModel

    return AMPLIFYModel(
        AMPLIFYConfig(
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            vocab_size=30,
            pad_token_id=1,
            max_position_embeddings=32,
        )
    )


def small_trunk():
    return EsmModel(
        EsmConfig(
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            vocab_size=30,
            pad_token_id=1,
            position_embedding_type="rotary",
            max_position_embeddings=8,
            token_dropout=False,
        )
    )


def contact_chain(record_id, split, sequence="ACXXDEFGHIK"):
    retained = tuple(i for i, residue in enumerate(sequence) if residue != "X")
    clean = "".join(sequence[i] for i in retained)
    inverse = [-1] * len(sequence)
    for index, original in enumerate(retained):
        inverse[original] = index
    alignment = ContactAlignment(sequence, clean, retained, tuple(inverse))
    unit = ContactUnit(
        id=f"{record_id}:global",
        unit_id="global",
        kind="global",
        positions=None,
        labels_available=True,
        positive_pairs=((0, 6),) if int(record_id.rsplit("-", 1)[-1]) % 2 == 0 else (),
        valid_positions=retained,
    )
    return ContactChain(
        record_id,
        split,
        "trrosetta",
        None,
        None,
        None,
        alignment,
        (unit,),
    )


def test_attention_extraction_returns_all_layer_head_features(esm2_tokenizer):
    model = ContactAttentionModel(small_trunk())
    chain = contact_chain("test-0", "test")
    pairs = candidate_pairs(chain.units[0], chain.alignment)
    features = model.extract(chain, esm2_tokenizer, (pairs.i, pairs.j))
    assert features.shape == (2, len(pairs.i))
    assert features.dtype == torch.float32
    assert torch.isfinite(features).all()


def test_attention_extraction_does_not_retain_full_maps_on_repeat_calls(
    esm2_tokenizer,
):
    model = ContactAttentionModel(small_trunk())
    chain = contact_chain("test-0", "test")
    pairs = candidate_pairs(chain.units[0], chain.alignment)
    returned = []
    model.trunk.register_forward_hook(
        lambda _module, _inputs, output: returned.append(output.attentions)
    )

    for _ in range(2):
        model.extract(chain, esm2_tokenizer, (pairs.i, pairs.j))

    assert all(a.numel() == 0 for attentions in returned for a in attentions)


def test_attention_extraction_handles_amplify_logits(esm2_tokenizer):
    model = ContactAttentionModel(small_amplify_trunk())
    chain = contact_chain("test-0", "test")
    pairs = candidate_pairs(chain.units[0], chain.alignment)

    features = model.extract(chain, esm2_tokenizer, (pairs.i, pairs.j))

    assert features.shape == (2, len(pairs.i))
    assert torch.isfinite(features).all()


def test_attention_head_fits_all_training_pairs_and_round_trips(
    tmp_path, esm2_tokenizer
):
    training = tuple(contact_chain(f"train-{i}", "train") for i in range(20))
    dataset = ContactDataset(
        {"train": training, "validation": (), "test": ()},
        "attention-test",
        "in-memory",
        None,
    )
    model = ContactAttentionModel(small_trunk())

    settings = fit_contact_attention_head(model, dataset, esm2_tokenizer, seed=3)

    assert settings["training_structures"] == 20
    assert settings["training_pairs"] == sum(
        len(candidate_pairs(chain.units[0], chain.alignment).i) for chain in training
    )
    assert settings["C"] == ATTENTION_C
    assert settings["solver"] == "liblinear"
    assert not settings["standardized"]
    prediction = model.predict(training[0], esm2_tokenizer)
    assert prediction.shape == (9, 9)
    torch.testing.assert_close(prediction, prediction.T)
    assert torch.isfinite(prediction).all()
    pairs = candidate_pairs(training[0].units[0], training[0].alignment)
    pair_features = model.extract(
        training[0], esm2_tokenizer, (pairs.i, pairs.j)
    ).T.numpy()
    assert model.classifier is not None
    expected = model.classifier.predict_proba(pair_features)[:, 1]
    torch.testing.assert_close(
        prediction[pairs.i, pairs.j], torch.tensor(expected, dtype=torch.float32)
    )

    model.save_pretrained(tmp_path)
    esm2_tokenizer.save_pretrained(tmp_path)
    restored = load_contact_model(tmp_path)
    assert isinstance(restored, ContactAttentionModel)
    restored_prediction = restored.predict(training[0], esm2_tokenizer)
    torch.testing.assert_close(prediction, restored_prediction)
    assert (tmp_path / "attention_head.joblib").is_file()


def test_random_trunk_attention_control_is_independently_fitted(esm2_tokenizer):
    training = tuple(contact_chain(f"train-{i}", "train") for i in range(20))
    dataset = ContactDataset(
        {"train": training, "validation": (), "test": ()},
        "random-trunk-attention",
        "in-memory",
        None,
    )
    pretrained = ContactAttentionModel(small_trunk())

    predictor = Predictor(pretrained, esm2_tokenizer)
    inputs = build_contact_controls(
        predictor,
        ["random_trunk"],
        seed=17,
        device=torch.device("cpu"),
    )["random_trunk"]
    control = Predictor(inputs.model, esm2_tokenizer)
    identity = contact_fitting_identity(control, dataset, {})
    result = fit_contact_predictor(
        control,
        dataset,
        {},
        identity,
        TuneConfig(max_epochs=12),
        device=torch.device("cpu"),
        seed=inputs.seed,
    )
    random_model, settings = result.model, contact_control_settings(inputs, result)

    assert isinstance(random_model, ContactAttentionModel)
    assert settings["trunk_seed"] != settings["head_seed"]
    assert settings["fit"]["training_structures"] == 20
    assert random_model.classifier is not None
    assert any(
        not torch.equal(original, initialized)
        for original, initialized in zip(
            pretrained.trunk.parameters(), random_model.trunk.parameters()
        )
    )
