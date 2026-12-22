from pathlib import Path

import pytest
from pydantic import ValidationError
from omegaconf import DictConfig, OmegaConf

from modules.core.utils.config_loader import load_and_parse, load_config
from modules.pretrain.src.config import PretrainConfig
from modules.pretrain.src.model.modeling_amplify import AMPLIFYModelConfig
from modules.pretrain.src.model.tokenizer import TokenizerConfig
from modules.pretrain.src.optimizer import OptimizerConfig
from modules.pretrain.src.scheduler import SchedulerConfig

CONFIGS_DIR = Path(__file__).parents[2] / "modules" / "pretrain" / "configs"
MAIN_CONFIG = CONFIGS_DIR / "config.yaml"


@pytest.fixture
def valid_config_dict():
    """Return the validated pretrain config YAML as a plain dictionary."""
    cfg = load_config(MAIN_CONFIG)
    return OmegaConf.to_container(cfg, resolve=True)


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------


def test_load_config_returns_dictconfig():
    """load_config returns an OmegaConf DictConfig for a valid YAML file."""
    cfg = load_config(MAIN_CONFIG)

    assert isinstance(cfg, DictConfig)
    assert "model" in cfg
    assert "tokenizer" in cfg
    assert "optimizer" in cfg
    assert "scheduler" in cfg


# ---------------------------------------------------------------------------
# Single YAML parsing
# ---------------------------------------------------------------------------


def test_pretrain_config_parsed_from_yaml():
    """Parsing config.yaml produces a fully validated PretrainConfig."""
    config = load_and_parse(MAIN_CONFIG, PretrainConfig)

    assert isinstance(config.model, AMPLIFYModelConfig)
    assert isinstance(config.tokenizer, TokenizerConfig)
    assert isinstance(config.optimizer, OptimizerConfig)
    assert isinstance(config.scheduler, SchedulerConfig)
    assert config.optimizer.type == "AdamW"
    assert config.scheduler.lr_scheduler_type == "warmup_stable_decay"


@pytest.mark.parametrize("overlay", ["120M.yaml", "smoke_gpu.yaml"])
def test_overlays_parse_on_top_of_config(overlay):
    """Each shipped overlay merges with config.yaml into a valid config."""
    config = load_and_parse([MAIN_CONFIG, CONFIGS_DIR / overlay], PretrainConfig)

    assert config.trainer.max_steps == config.scheduler.num_training_steps


def test_default_data_mixture_and_validation_disabled():
    """config.yaml pins the five-source mixture with pretraining validation disabled."""
    config = load_and_parse(MAIN_CONFIG, PretrainConfig)
    sources = config.dataset.sources

    assert set(sources) == {"bfd", "mgnify", "uniref", "oas", "oas_nano"}
    assert sources["uniref"].sampling_fraction == 1.0
    assert sources["uniref"].cluster_column == "cluster_rep_at_70"
    assert sources["mgnify"].sampling_fraction == 0.14
    assert sources["mgnify"].cluster_column == "cluster_rep_at_70"
    assert sources["bfd"].sampling_fraction == 0.02
    assert sources["bfd"].cluster_column == "cluster_rep_at_70"
    assert sources["oas"].sampling_fraction == 1.0
    assert sources["oas"].cluster_column == "cluster_rep_at_90"
    assert sources["oas_nano"].repo_id == "flair-bio/oas-nano"
    assert sources["oas_nano"].sampling_fraction == 0.07
    assert sources["oas_nano"].cluster_column == "cluster_rep_at_90"
    assert config.dataset.val_holdout_modulus is None
    assert config.trainer.eval_steps is None


def test_smoke_gpu_skips_oas_nano_and_enables_validation():
    config = load_and_parse([MAIN_CONFIG, CONFIGS_DIR / "smoke_gpu.yaml"], PretrainConfig)

    assert config.dataset.sources["oas_nano"].sampling_fraction == 0.0
    assert config.dataset.sources["oas"].sampling_fraction == 1.0
    assert config.dataset.val_holdout_modulus == 200
    assert config.trainer.eval_steps == 50


def test_eval_steps_requires_val_holdout_modulus(valid_config_dict):
    valid_config_dict["dataset"]["val_holdout_modulus"] = None
    valid_config_dict["trainer"]["eval_steps"] = 100

    with pytest.raises(ValidationError, match="val_holdout_modulus"):
        PretrainConfig(**valid_config_dict)


def test_default_context_and_batch_scaling():
    config = load_and_parse(MAIN_CONFIG, PretrainConfig)

    assert config.model.max_position_embeddings == 8192
    assert config.tokenizer.max_length == 8192
    assert config.collator.max_length == 8192
    assert config.dataloader.max_tokens == 62500
    assert config.trainer.gradient_accumulation_steps == 16
    assert config.trainer.gradient_accumulation_schedule == [(90000, 64)]


def test_collator_max_length_cannot_exceed_max_position_embeddings(valid_config_dict):
    valid_config_dict["model"]["max_position_embeddings"] = 2048
    valid_config_dict["collator"]["max_length"] = 8192

    with pytest.raises(ValidationError, match="max_position_embeddings"):
        PretrainConfig(**valid_config_dict)


# ---------------------------------------------------------------------------
# Plain dict parsing
# ---------------------------------------------------------------------------


def test_pretrain_config_accepts_plain_dict_inputs(valid_config_dict):
    """Test that nested dicts are parsed into the expected config models."""
    config = PretrainConfig(**valid_config_dict)

    assert isinstance(config.model, AMPLIFYModelConfig)
    assert isinstance(config.tokenizer, TokenizerConfig)
    assert config.optimizer.type == "AdamW"
    assert config.scheduler.lr_scheduler_type == "warmup_stable_decay"


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------


def test_pretrain_config_forbids_extra_fields(valid_config_dict):
    """Test that PretrainConfig strictly forbids extra fields (extra='forbid')."""
    with pytest.raises(ValidationError) as exc_info:
        PretrainConfig(**valid_config_dict, unexpected_key="should_fail")

    # Verify the error message mentions the extra field
    assert "unexpected_key" in str(exc_info.value)
    assert "Extra inputs are not permitted" in str(exc_info.value)


def test_pretrain_config_missing_required_fields():
    """Test that PretrainConfig fails if required sub-configs are missing."""
    with pytest.raises(ValidationError) as exc_info:
        PretrainConfig()  # Passing nothing

    error_msg = str(exc_info.value)
    # Verify all four missing fields are caught by Pydantic
    assert "model" in error_msg
    assert "tokenizer" in error_msg
    assert "optimizer" in error_msg
    assert "scheduler" in error_msg
    assert "Field required" in error_msg
