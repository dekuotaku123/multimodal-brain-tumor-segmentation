"""Mesh extraction for 3D viewing and static overlay figures."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def region_mesh(mask: np.ndarray, spacing=(1, 1, 1), step=2, max_faces=60000):
    """Marching cubes on a (lightly smoothed) binary mask -> dict(x,y,z,i,j,k) for Plotly Mesh3d.
    `step` downsamples the marching grid to bound browser memory."""
    from skimage import measure
    if mask.sum() < 10:
        return None
    m = ndimage.gaussian_filter(mask.astype(np.float32), 0.8)
    m = np.pad(m, 1)
    st = step
    while True:
        verts, faces, _, _ = measure.marching_cubes(m, level=0.5, spacing=tuple(float(s) for s in spacing), step_size=st)
        if len(faces) <= max_faces or st >= 6:
            break
        st += 1
    verts = verts - np.array(spacing, dtype=float)  # undo pad
    return {"x": np.round(verts[:, 0], 1).tolist(), "y": np.round(verts[:, 1], 1).tolist(),
            "z": np.round(verts[:, 2], 1).tolist(), "i": faces[:, 0].tolist(), "j": faces[:, 1].tolist(),
            "k": faces[:, 2].tolist(), "step": st, "n_faces": int(len(faces))}


def overlay_figure(image_slice, gt_regions=None, pred_regions=None, title="", path=None):
    """image_slice (H,W); regions (3,H,W). Saves PNG with GT | prediction overlays."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = [(1, 1, 0), (1, 0, 0), (0, 0.6, 1)]  # WT yellow, TC red, ET blue (drawn in order)
    panels = [("Image", None)]
    if gt_regions is not None:
        panels.append(("Ground truth", gt_regions))
    if pred_regions is not None:
        panels.append(("Prediction", pred_regions))
    fig, axs = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.4))
    axs = np.atleast_1d(axs)
    for ax, (name, reg) in zip(axs, panels):
        ax.imshow(np.rot90(image_slice), cmap="gray")
        if reg is not None:
            rgba = np.zeros(image_slice.shape + (4,))
            for c, r in zip(cols, reg):
                rgba[r.astype(bool)] = (*c, 0.45)
            ax.imshow(np.rot90(rgba))
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
        plt.close(fig)
    return fig
