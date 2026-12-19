from pathlib import Path

import torch

from .swin_unet import SwinUNet
from .unet import UNet2D

DEFAULT_TEXT_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "text" / "region_text_embeddings.pt"


def load_text_embeddings(path=None):
    d = torch.load(path or DEFAULT_TEXT_PATH, map_location="cpu", weights_only=True)
    return d["embeddings"], d["mask"]


def build_model(cfg: dict, text_path=None, text=None):
    """text: optional (embeddings, mask) tensors, e.g. restored from a checkpoint."""
    m = cfg["model"]
    in_ch = 4 * (2 * cfg["data"]["context"] + 1)
    if m["name"] == "unet":
        return UNet2D(in_ch, 3, base=m.get("base", 32), levels=m.get("levels", 5))
    if m["name"] == "swin_unet":
        tsa = m.get("tsa")
        emb = mask = None
        n_learned = None
        if tsa == "text":
            emb, mask = text if text is not None else load_text_embeddings(text_path)
        elif tsa == "learned":
            n_learned = m.get("n_learned_tokens") or load_text_embeddings(text_path)[0].shape[0]
        return SwinUNet(in_ch, 3, img_size=cfg["data"]["crop"], embed_dim=m.get("embed_dim", 48),
                        depths=tuple(m.get("depths", (2, 2, 2, 2))), heads=tuple(m.get("heads", (3, 6, 12, 24))),
                        window=m.get("window", 6), drop_path=m.get("drop_path", 0.1),
                        checkpoint=m.get("grad_checkpoint", False), tsa=tsa, text_embeddings=emb,
                        text_mask=mask, n_learned_tokens=n_learned)
    raise ValueError(m["name"])


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
