import numpy as np
import pytest
import torch

from src.attention.text_spatial import TextSpatialAttention
from src.losses.dice_focal import DiceBCELoss, DiceFocalLoss, focal_loss, soft_dice_loss
from src.models.swin import SwinBlock, SwinEncoder, window_partition, window_reverse
from src.models.swin_unet import SwinUNet
from src.models.unet import UNet2D

torch.manual_seed(0)
TXT = torch.randn(40, 768)


def small_swin(**kw):
    return SwinUNet(12, 3, img_size=96, embed_dim=24, depths=(2, 2, 2, 2), heads=(1, 2, 4, 8), window=3, **kw)


def test_unet_shapes():
    m = UNet2D(12, 3, base=8)
    assert m(torch.randn(2, 12, 192, 192)).shape == (2, 3, 192, 192)


def test_window_partition_roundtrip():
    x = torch.randn(2, 12, 12, 5)
    assert torch.equal(window_reverse(window_partition(x, 6), 6, 12, 12), x)


def test_swin_feature_pyramid():
    enc = SwinEncoder(12, 48, (2, 2, 2, 2), (3, 6, 12, 24), 6, 4, 192)
    feats = enc(torch.randn(1, 12, 192, 192))
    assert [tuple(f.shape[1:]) for f in feats] == [(48, 48, 48), (96, 24, 24), (192, 12, 12), (384, 6, 6)]
    # shifted windows really used on stages with >1 window, disabled on the 6x6 stage
    assert [b.shift for b in enc.stages[0]] == [0, 3]
    assert [b.shift for b in enc.stages[3]] == [0, 0]


def test_shift_mask_blocks_cross_region_attention():
    blk = SwinBlock(8, 2, 4, 2)
    m = blk._shift_mask(8, 8, "cpu")
    assert m.shape == (4, 16, 16)
    assert (m[0] == 0).all()  # top-left window has no wrapped tokens
    assert (m[-1] < 0).any()  # bottom-right window mixes regions -> masked


def test_swin_unet_full_config_shapes():
    m = SwinUNet(12, 3, 192)
    assert m(torch.randn(1, 12, 192, 192)).shape == (1, 3, 192, 192)


@pytest.mark.parametrize("tsa", [None, "text", "learned"])
def test_gradient_flow(tsa):
    m = small_swin(tsa=tsa, text_embeddings=TXT if tsa == "text" else None, n_learned_tokens=40)
    x = torch.randn(2, 12, 96, 96)
    y = (torch.rand(2, 3, 96, 96) > 0.7).float()
    loss, _ = DiceFocalLoss()(m(x), y)
    loss.backward()
    no_grad = [n for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
    assert not no_grad, no_grad
    if tsa == "text":
        assert not m.tokens.emb.requires_grad  # text embeddings are frozen buffers


def test_tsa_output_depends_on_text():
    m = small_swin(tsa="text", text_embeddings=TXT).eval()
    x = torch.randn(1, 12, 96, 96)
    with torch.no_grad():
        a = m(x)
        b = m(x, text_override=(torch.zeros_like(TXT), torch.ones(40, dtype=torch.bool)))
    assert (a - b).abs().max() > 1e-4


def test_tsa_attention_properties():
    tsa = TextSpatialAttention(64, 768, heads=4)
    f = torch.randn(2, 64, 6, 6)
    mask = torch.ones(40, dtype=torch.bool)
    mask[30:] = False
    out = tsa(f, TXT, mask, return_attn=True)
    assert out.shape == f.shape
    a = tsa.last_attn
    assert a.shape == (2, 4, 36, 40)
    assert torch.allclose(a.sum(-1), torch.ones(2, 4, 36), atol=1e-5)
    assert a[..., 30:].abs().max() == 0  # masked tokens get no attention
    # sdpa path == explicit path
    assert torch.allclose(tsa(f, TXT, mask), out, atol=1e-5)


def test_dice_focal_values():
    y = torch.zeros(1, 3, 8, 8)
    y[:, :, :4] = 1
    perfect = (y * 2 - 1) * 20
    l, parts = DiceFocalLoss()(perfect, y)
    assert l.item() < 1e-3
    l_bad, _ = DiceFocalLoss()(-perfect, y)
    assert l_bad.item() > 1.0
    # empty target + empty prediction -> ~zero dice loss (smoothing), no NaN
    d, _ = soft_dice_loss(torch.full((1, 3, 8, 8), -20.0), torch.zeros(1, 3, 8, 8))
    assert d.item() < 1e-3 and torch.isfinite(d)


def test_focal_matches_reference():
    z = torch.randn(4, 3, 5, 5)
    g = (torch.rand(4, 3, 5, 5) > 0.5).float()
    p = torch.sigmoid(z)
    pt = torch.where(g == 1, p, 1 - p)
    ref = (-(1 - pt) ** 2 * torch.log(pt)).mean()
    assert torch.allclose(focal_loss(z, g), ref, atol=1e-5)


def test_focal_stable_extreme_logits():
    z = torch.tensor([[[[1e4, -1e4]]]]).expand(1, 3, 1, 2).clone().requires_grad_()
    g = torch.tensor([[[[0.0, 1.0]]]]).expand(1, 3, 1, 2)
    l, _ = DiceFocalLoss()(z, g)
    l.backward()
    assert torch.isfinite(l) and torch.isfinite(z.grad).all()


def test_dice_bce_baseline():
    z = torch.randn(2, 3, 8, 8, requires_grad=True)
    l, parts = DiceBCELoss()(z, (torch.rand(2, 3, 8, 8) > 0.5).float())
    l.backward()
    assert "bce_loss" in parts and z.grad is not None


def test_gpu_augment_properties():
    from src.training.gpu_aug import gpu_augment
    torch.manual_seed(1)
    x = torch.randn(64, 12, 16, 16)
    x[:, :, :2] = 0  # background rows (asymmetric, so flips are identifiable)
    x[:, :, :, :3] = 0
    y = (torch.rand(64, 3, 16, 16) > 0.5).float()
    xa, ya = gpu_augment(x, y)
    variants = [lambda t: t, lambda t: t.flip(-1), lambda t: t.flip(-2), lambda t: t.flip(-1).flip(-2)]
    n_int = 0
    for i in range(64):
        k = [j for j, f in enumerate(variants) if torch.equal(f(x[i]) == 0, xa[i] == 0)]
        assert len(k) == 1, "background must follow exactly one flip variant"
        v = variants[k[0]]
        assert torch.equal(ya[i], v(y[i])), "target flipped consistently with image"
        base = v(x[i])
        if torch.equal(base, xa[i]):
            continue
        n_int += 1
        params = []
        for c in range(12):
            nz = base[c] != 0
            u, w = base[c][nz], xa[i, c][nz]
            A = torch.stack([u, torch.ones_like(u)], 1)
            sol = torch.linalg.lstsq(A, w[:, None]).solution.squeeze()
            assert torch.allclose(A @ sol, w, atol=1e-4)
            params.append(sol)
        for c in range(4):
            for r in (4, 8):
                assert torch.allclose(params[c], params[c + r], atol=1e-4), "same params across context slices"
            assert 0.9 - 1e-4 <= params[c][0] <= 1.1 + 1e-4 and -0.1 - 1e-4 <= params[c][1] <= 0.1 + 1e-4
    assert 15 < n_int < 50  # p = 0.5


def test_threaded_loader_matches_order(tmp_path):
    import json
    import numpy as np
    from src.data.dataset import SliceDataset, ThreadedBatchLoader
    for c in ("a", "b"):
        d = tmp_path / c
        d.mkdir()
        np.save(d / "image.npy", np.random.rand(6, 4, 8, 8).astype(np.float16))
        np.save(d / "seg.npy", np.random.choice([0, 1, 2, 4], (6, 8, 8)).astype(np.uint8))
    (tmp_path / "index.json").write_text(json.dumps({c: {"tumor_slices": [True, False] * 3} for c in "ab"}))
    ds = SliceDataset(tmp_path, ["a", "b"], 1, samples_per_epoch=20, raw=True)
    batches = list(ThreadedBatchLoader(ds, 4, threads=3, prefetch=2))
    assert len(batches) == 5 and batches[0][0].dtype == torch.float16 and batches[0][1].dtype == torch.uint8
    ref = torch.stack([ds[i][0] for i in ds.epoch_indices[4:8]])
    assert torch.equal(batches[1][0], ref)


def test_seek_read_matches_full_load(tmp_path):
    import json
    import numpy as np
    from src.data.dataset import SliceDataset, context_stack
    from src.data.labels import brats_to_regions
    d = tmp_path / "a"
    d.mkdir()
    img = np.random.rand(7, 4, 8, 8).astype(np.float16)
    seg = np.random.choice([0, 1, 2, 4], (7, 8, 8)).astype(np.uint8)
    np.save(d / "image.npy", img)
    np.save(d / "seg.npy", seg)
    (tmp_path / "index.json").write_text(json.dumps({"a": {"tumor_slices": [True] * 7}}))
    ds = SliceDataset(tmp_path, ["a"], 1, raw=True)
    for z in range(7):
        x, y = ds[z]
        assert np.array_equal(x.numpy(), context_stack(img, z, 1))
        assert np.array_equal(y.numpy(), brats_to_regions(seg[z]))
