from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

AUXILIARY_HEADS_FILE = "stage1_auxiliary_heads.pt"


def _hidden_size(model) -> int:
    config = getattr(model, "config", None)
    for candidate in (config, getattr(config, "text_config", None)):
        size = getattr(candidate, "hidden_size", None)
        if size is not None:
            return int(size)
    raise ValueError("The model configuration does not expose hidden_size.")


def attach_auxiliary_heads(model) -> None:
    if hasattr(model, "stage1_value_head") and hasattr(model, "stage1_confidence_head"):
        return
    size = _hidden_size(model)
    model.add_module("stage1_value_head", nn.Linear(size, 1))
    model.add_module("stage1_confidence_head", nn.Linear(size, 1))


def save_auxiliary_heads(model, output_dir) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "value_head": model.stage1_value_head.state_dict(),
            "confidence_head": model.stage1_confidence_head.state_dict(),
        },
        output_path / AUXILIARY_HEADS_FILE,
    )


def load_auxiliary_heads(model, checkpoint_dir) -> bool:
    path = Path(checkpoint_dir) / AUXILIARY_HEADS_FILE
    if not path.exists():
        return False
    attach_auxiliary_heads(model)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.stage1_value_head.load_state_dict(state["value_head"])
    model.stage1_confidence_head.load_state_dict(state["confidence_head"])
    return True


def _masked_mse(prediction, target, mask):
    mask = mask.to(dtype=torch.bool)
    if mask.any():
        return F.mse_loss(prediction[mask].float(), target[mask].float())
    return prediction.sum() * 0.0


def compute_auxiliary_losses(
    model,
    hidden_states,
    value_positions,
    confidence_positions,
    value_targets,
    field_mask,
    confidence_weight=0.5,
):
    batch_size, sequence_length, hidden_size = hidden_states.shape
    del batch_size
    safe_value_positions = value_positions.clamp(min=0, max=sequence_length - 1)
    safe_conf_positions = confidence_positions.clamp(min=0, max=sequence_length - 1)
    gather_shape = (-1, -1, hidden_size)
    value_hidden = hidden_states.gather(
        1, safe_value_positions.unsqueeze(-1).expand(*gather_shape)
    )
    confidence_hidden = hidden_states.gather(
        1, safe_conf_positions.unsqueeze(-1).expand(*gather_shape)
    )

    value_hidden = value_hidden.to(model.stage1_value_head.weight.dtype)
    confidence_hidden = confidence_hidden.to(model.stage1_confidence_head.weight.dtype)
    value_prediction = 10.0 * torch.sigmoid(model.stage1_value_head(value_hidden).squeeze(-1))
    confidence_prediction = torch.sigmoid(
        model.stage1_confidence_head(confidence_hidden).squeeze(-1)
    )
    value_targets = value_targets.to(value_prediction.device, dtype=value_prediction.dtype)
    field_mask = field_mask.to(value_prediction.device)

    value_loss = _masked_mse(value_prediction, value_targets, field_mask)
    confidence_target = torch.exp(-torch.abs(value_prediction - value_targets))
    confidence_loss = _masked_mse(confidence_prediction, confidence_target, field_mask)
    constraint_loss = value_loss + float(confidence_weight) * confidence_loss
    return constraint_loss, value_loss, confidence_loss
