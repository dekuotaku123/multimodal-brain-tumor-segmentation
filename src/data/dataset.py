"""2.5D slice dataset over the preprocessed cache.

Cache layout (written by scripts/prepare_data.py):
    <cache>/<case_id>/image.npy   float16 (Zk, 4, 192, 192)   modalities t1,t1ce,t2,flair
    <cache>/<case_id>/seg.npy     uint8   (Zk, 192, 192)      BraTS labels {0,1,2,4}
    <cache>/<case_id>/meta.json
    <cache>/index.json            per-case slice tumour flags

A sample is the centre slice z with `context` neighbours on each side; the input
stacks (2*context+1) slices x 4 modalities = 12 channels for context=1 (edge
slices are clamped/replicated). The target is the 3 binary regions (WT,TC,ET)
of the centre slice only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .labels import brats_to_regions


def load_index(cache_dir):
    return json.loads((Path(cache_dir) / "index.json").read_text())


def context_stack(img: np.ndarray, z: int, context: int) -> np.ndarray:
    """img (Zk,4,H,W) -> (4*(2c+1), H, W), slice-major order."""
    zs = np.clip(np.arange(z - context, z + context + 1), 0, img.shape[0] - 1)
    x = img[zs]  # (2c+1, 4, H, W)
    return x.reshape(-1, *x.shape[-2:])


class SliceDataset(Dataset):
    def __init__(self, cache_dir, case_ids, context=1, augment=False, samples_per_epoch=None,
                 tumor_fraction=0.6, seed=0, raw=False):
        """raw=True: return (float16 input, uint8 regions) without CPU augmentation; the trainer
        then augments on the GPU (src/training/gpu_aug.py) - same transforms, much cheaper."""
        self.raw = raw
        self.cache = Path(cache_dir)
        self.context = context
        self.augment = augment
        index = load_index(cache_dir)
        self.case_ids = list(case_ids)
        self.items, tumor = [], []
        for cid in self.case_ids:
            for z, f in enumerate(index[cid]["tumor_slices"]):
                self.items.append((cid, z))
                tumor.append(bool(f))
        tumor = np.array(tumor)
        self.tumor_idx, self.empty_idx = np.nonzero(tumor)[0], np.nonzero(~tumor)[0]
        self.samples_per_epoch = samples_per_epoch
        self.tumor_fraction = tumor_fraction
        self.rng = np.random.default_rng(seed)
        self._mm = {}
        self.resample()

    def resample(self):
        """Draw a fresh epoch of indices into self.items, oversampling tumour slices.
        Kept in the main process (via TumorOversampler) so DataLoader workers can persist."""
        if not self.samples_per_epoch:
            self.epoch_indices = np.arange(len(self.items))
            return
        n_t = int(self.samples_per_epoch * self.tumor_fraction)
        n_e = self.samples_per_epoch - n_t
        t = self.tumor_idx[self.rng.integers(0, len(self.tumor_idx), n_t)]
        e = self.empty_idx[self.rng.integers(0, len(self.empty_idx), n_e)] if len(self.empty_idx) else np.array([], int)
        self.epoch_indices = np.concatenate([t, e])
        self.rng.shuffle(self.epoch_indices)

    def _header(self, path):
        """(shape, dtype, data offset) of a .npy file, cached per file."""
        if path not in self._mm:
            with open(path, "rb") as f:
                ver = np.lib.format.read_magic(f)
                reader = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
                shape, fortran, dtype = reader(f)
                assert not fortran
                self._mm[path] = (shape, dtype, f.tell())
        return self._mm[path]

    def _read_slices(self, path, z0, z1):
        """Rows z0..z1-1 of a C-ordered .npy via seek+read. Unlike np.memmap, pages read this way
        are not charged to the process working set (they live in the OS file cache), which keeps
        RAM flat over a long run on Windows."""
        shape, dtype, off = self._header(path)
        row = int(np.prod(shape[1:])) * dtype.itemsize
        with open(path, "rb") as f:
            f.seek(off + z0 * row)
            buf = f.read((z1 - z0) * row)
        return np.frombuffer(buf, dtype=dtype).reshape((z1 - z0,) + tuple(shape[1:]))

    def _sample(self, cid, z):
        d = self.cache / cid
        n = self._header(d / "image.npy")[0][0]
        zs = np.clip(np.arange(z - self.context, z + self.context + 1), 0, n - 1)
        block = self._read_slices(d / "image.npy", int(zs.min()), int(zs.max()) + 1)
        x = block[zs - zs.min()]
        x = x.reshape(-1, *x.shape[-2:])
        seg = self._read_slices(d / "seg.npy", z, z + 1)[0]
        return x, seg

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        cid, z = self.items[i]
        x, seg = self._sample(cid, z)
        if self.raw:
            return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(brats_to_regions(seg))
        x = x.astype(np.float32)
        y = brats_to_regions(seg).astype(np.float32)
        if self.augment:
            x, y = self._augment(x, y)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))

    def _augment(self, x, y):
        r = np.random
        if r.rand() < 0.5:
            x, y = x[:, :, ::-1], y[:, :, ::-1]
        if r.rand() < 0.5:
            x, y = x[:, ::-1, :], y[:, ::-1, :]
        if r.rand() < 0.5:  # per-modality intensity scale/shift, applied inside brain only
            n_mod = 4
            brain = x != 0
            scale = 1 + r.uniform(-0.1, 0.1, n_mod)
            shift = r.uniform(-0.1, 0.1, n_mod)
            reps = x.shape[0] // n_mod
            scale, shift = np.tile(scale, reps)[:, None, None], np.tile(shift, reps)[:, None, None]
            x = np.where(brain, x * scale + shift, 0).astype(np.float32)
        return x, y


class TumorOversampler(torch.utils.data.Sampler):
    """Yields the dataset's current epoch indices (re-drawn by dataset.resample() each epoch)."""

    def __init__(self, ds: SliceDataset):
        self.ds = ds

    def __iter__(self):
        return iter(self.ds.epoch_indices.tolist())

    def __len__(self):
        return len(self.ds.epoch_indices)


class ThreadedBatchLoader:
    """Assembles batches in background threads and prefetches them, overlapping I/O with GPU
    compute without extra processes (Windows spawn workers each re-import torch: ~1.7 GB RAM each).
    Order follows ds.epoch_indices; the last incomplete batch is dropped."""

    def __init__(self, ds, batch_size, threads=4, prefetch=8):
        self.ds, self.bs, self.threads, self.prefetch = ds, batch_size, threads, prefetch

    def _batch(self, idx):
        xs, ys = zip(*(self.ds[i] for i in idx))
        return torch.stack(xs), torch.stack(ys)

    def __len__(self):
        return len(self.ds.epoch_indices) // self.bs

    def __iter__(self):
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        idx = self.ds.epoch_indices
        batches = [idx[i:i + self.bs] for i in range(0, len(idx) - self.bs + 1, self.bs)]
        with ThreadPoolExecutor(self.threads) as ex:
            q = deque()
            for b in batches:
                q.append(ex.submit(self._batch, b))
                if len(q) >= self.prefetch:
                    yield q.popleft().result()
            while q:
                yield q.popleft().result()
