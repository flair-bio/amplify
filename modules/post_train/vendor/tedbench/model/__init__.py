from omegaconf import OmegaConf
from torch import nn

from .loss import ESM3Loss
from .mae import miae_model


class MiAE(nn.Module):
    def __init__(self, config):
        super().__init__()
        model_config = OmegaConf.to_container(config.model, resolve=True)
        if not isinstance(model_config, dict):
            raise TypeError("MiAE model configuration must be a mapping.")
        model_config.pop("_target_", None)
        use_inverse_folding_loss = model_config.get("use_inverse_folding_loss", True)
        self.model = miae_model(**model_config)
        self.model.loss_fn = None
        self.loss_fn = ESM3Loss(
            self.model.decoder_embed.out_features,
            use_inverse_folding_loss=use_inverse_folding_loss,
        )
