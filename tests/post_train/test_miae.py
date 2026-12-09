import json

import pytest
import torch

from modules.post_train.src.model.miae import MiAEEncoder


@pytest.mark.parametrize(
    "changes",
    [
        {"_target_": "untrusted.module.call"},
        {"unexpected": {"_target_": "untrusted.module.call"}},
    ],
)
def test_rejects_untrusted_teacher_configuration(tmp_path, changes):
    model = {
        "_target_": "tedbench.model.miae_model",
        "name": "miae_l",
        "use_seq_input": False,
        **changes,
    }
    (tmp_path / "config.json").write_text(
        json.dumps({"_model_class": "miae", "model": model})
    )
    (tmp_path / "pytorch_model.bin").touch()
    with pytest.raises(ValueError, match="structure-only MiAE-L"):
        MiAEEncoder(tmp_path, torch.device("cpu"))
