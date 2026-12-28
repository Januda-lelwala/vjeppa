"""Load the weights released at https://github.com/facebookresearch/vjepa2."""

import torch

# Not needed because positions come from RoPE, or unused by this implementation.
IGNORED = ("pos_embed", "predictor_pos_embed", "extrinsics_encoder.weight", "extrinsics_encoder.bias")


def _clean(state_dict):
    cleaned = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state_dict.items()}
    return {k: v for k, v in cleaned.items() if k not in IGNORED}


def load_official_checkpoint(path, encoder, predictor=None):
    """Fill encoder (and optionally Predictor or ACPredictor) from an official .pt file."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    # Pretraining checkpoints hold the EMA encoder; V-JEPA 2-AC ones only have "encoder".
    encoder.load_state_dict(_clean(ckpt["target_encoder"] if "target_encoder" in ckpt else ckpt["encoder"]))
    if predictor is not None:
        predictor.load_state_dict(_clean(ckpt["predictor"]))
