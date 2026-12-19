"""GPU batch augmentation, equivalent to SliceDataset._augment (CPU):
  - left-right flip (p=0.5) and anterior-posterior flip (p=0.5), applied to image and target
  - with p=0.5: per-modality intensity scale U(0.9,1.1) and shift U(-0.1,0.1), identical across the
    2.5D context slices of a modality, applied inside the brain only (background stays 0)."""
import torch


def gpu_augment(x, y, n_mod=4):
    B, C = x.shape[:2]
    dev = x.device
    for dim in (-1, -2):
        f = (torch.rand(B, device=dev) < 0.5)[:, None, None, None]
        x = torch.where(f, x.flip(dim), x)
        y = torch.where(f, y.flip(dim), y)
    m = (torch.rand(B, device=dev) < 0.5)[:, None, None, None]
    reps = C // n_mod
    scale = (1 + (torch.rand(B, n_mod, device=dev) * 0.2 - 0.1)).repeat(1, reps)[:, :, None, None]
    shift = (torch.rand(B, n_mod, device=dev) * 0.2 - 0.1).repeat(1, reps)[:, :, None, None]
    xi = torch.where(x != 0, x * scale + shift, torch.zeros_like(x))
    return torch.where(m, xi, x), y
