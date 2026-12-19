"""Measure params, peak GPU memory and throughput for each architecture (random inputs)."""
import json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.models.unet import UNet2D
from src.models.swin_unet import SwinUNet
from src.losses.dice_focal import DiceFocalLoss

def bench(name, m, bs=16, steps=20):
    dev = torch.device("cuda"); m = m.to(dev).train()
    opt = torch.optim.AdamW(m.parameters(), 1e-4); lf = DiceFocalLoss()
    x = torch.randn(bs, 12, 192, 192, device=dev); y = (torch.rand(bs, 3, 192, 192, device=dev) > .8).float()
    torch.cuda.reset_peak_memory_stats()
    for i in range(steps + 3):
        if i == 3: torch.cuda.synchronize(); t = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(x)
        l, _ = lf(out, y); l.backward(); opt.step(); opt.zero_grad()
    torch.cuda.synchronize(); dt = (time.time() - t) / steps
    m.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        torch.cuda.synchronize(); t = time.time()
        for _ in range(10): m(x)
        torch.cuda.synchronize(); inf = (time.time() - t) / 10
    r = dict(model=name, params_M=round(sum(p.numel() for p in m.parameters()) / 1e6, 3), batch=bs,
             train_step_s=round(dt, 4), train_slices_per_s=round(bs / dt, 1), infer_slices_per_s=round(bs / inf, 1),
             peak_mem_GB=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(r, flush=True); return r

txt = torch.randn(80, 768)
res = [bench("UNet2D(base32)", UNet2D(12, 3, 32)), bench("SwinUNet", SwinUNet(12, 3, 192)),
       bench("SwinUNet+TSA(text)", SwinUNet(12, 3, 192, tsa="text", text_embeddings=txt))]
(ROOT / "artifacts" / "results").mkdir(parents=True, exist_ok=True)
(ROOT / "artifacts" / "results" / "model_benchmark.json").write_text(json.dumps(
    {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "results": res}, indent=2))
