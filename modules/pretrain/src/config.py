"""Top-level pretrain config.

Composes per-component config classes into a single validated schema.
Use :func:`modules.core.utils.config_loader.load_and_parse` to build an
instance from YAML files and optional CLI dotlist overrides.
"""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from modules.pretrain.src.dataset.collator import CollatorConfig
from modules.pretrain.src.dataset.dataloader import DataLoaderConfig
from modules.pretrain.src.dataset.dataset import DatasetConfig
from modules.pretrain.src.loss import LossConfig
from modules.pretrain.src.model.modeling_amplify import AMPLIFYModelConfig
from modules.pretrain.src.model.tokenizer import TokenizerConfig
from modules.pretrain.src.optimizer import OptimizerConfig
from modules.pretrain.src.scheduler import SchedulerConfig
from modules.pretrain.src.trainer.trainer import DDPConfig, TrainerConfig, WandbConfig


class PretrainConfig(BaseModel):
    """Composition of all pretrain pipeline configs."""

    model_config = ConfigDict(extra="forbid")
    model: AMPLIFYModelConfig
    tokenizer: TokenizerConfig
    optimizer: OptimizerConfig
    scheduler: SchedulerConfig
    collator: CollatorConfig
    dataset: DatasetConfig
    dataloader: DataLoaderConfig
    trainer: TrainerConfig
    ddp: DDPConfig
    loss: LossConfig = Field(default_factory=LossConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)

    @model_validator(mode="after")
    def _check_eval_requires_val_holdout(self) -> "PretrainConfig":
        if (
            self.trainer.eval_steps is not None
            and self.dataset.val_holdout_modulus is None
        ):
            raise ValueError(
                "`trainer.eval_steps` requires `dataset.val_holdout_modulus` to be "
                "set (currently None, so no validation split is created)."
            )
        return self

    @model_validator(mode="after")
    def _check_collator_within_context(self) -> "PretrainConfig":
        if self.collator.max_length > self.model.max_position_embeddings:
            raise ValueError(
                f"`collator.max_length` ({self.collator.max_length}) cannot exceed "
                f"`model.max_position_embeddings` ({self.model.max_position_embeddings})."
            )
        return self
