"""Minimap art that follows the game: structure icons disappear when the structure is destroyed.

The minimap picture has every structure icon baked in. Here each structure's own icon is cut out of the picture, the
hole is filled with the surrounding map colour, and the icon is pasted back only while the structure stands.
Icons are found as bright, saturated blobs and matched to structure positions (the world-to-image fit is only good to
about 10 px, so each structure snaps to the nearest unclaimed icon).
"""

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment


class MinimapState:
    def __init__(self, rgba: np.ndarray, struct_px: np.ndarray, max_snap: float = 30.0):
        """`rgba` (H, W, 4) uint8; `struct_px` (S, 2) expected (x, y) pixel of each structure."""
        self.rgba = rgba
        rgb = rgba[..., :3].astype(np.float32) / 255
        mx, mn = rgb.max(-1), rgb.min(-1)
        sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
        bright = (sat > 0.45) & (mx > 0.55) & (rgba[..., 3] > 200)
        lab, n = ndimage.label(ndimage.binary_dilation(bright, iterations=1))
        sizes = ndimage.sum(bright, lab, range(1, n + 1))
        cents = np.array(ndimage.center_of_mass(bright, lab, range(1, n + 1))).reshape(-1, 2)[:, ::-1]  # (x, y)
        keep = sizes >= 30
        self.blob_ids = np.flatnonzero(keep) + 1
        cents = cents[keep]
        cost = np.hypot(struct_px[:, None, 0] - cents[None, :, 0], struct_px[:, None, 1] - cents[None, :, 1])
        rows, cols = linear_sum_assignment(np.minimum(cost, 1e3))
        self.slot = [None] * len(struct_px)  # structure -> (bbox slice, mask) of its icon
        self.base = rgba.copy()
        hole = np.zeros(rgba.shape[:2], bool)
        for r, c in zip(rows, cols):
            if cost[r, c] > max_snap:
                continue
            mask = ndimage.binary_dilation(lab == self.blob_ids[c], iterations=3)
            ys, xs = np.nonzero(mask)
            sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
            self.slot[r] = (sl, mask[sl], rgba[sl].copy())
            hole |= mask
        # Fill every hole with the median colour of the ring around it.
        holes, nh = ndimage.label(hole)
        for h in range(1, nh + 1):
            m = holes == h
            ring = ndimage.binary_dilation(m, iterations=4) & ~ndimage.binary_dilation(m, iterations=1) & ~hole
            if ring.any():
                self.base[m] = np.median(self.base[ring], axis=0).astype(np.uint8)
        self.matched = np.array([s is not None for s in self.slot])

    def render(self, standing: np.ndarray) -> np.ndarray:
        """Minimap with the icons of the structures flagged in `standing` (S,) bool drawn."""
        out = self.base.copy()
        for j in np.flatnonzero(standing):
            if self.slot[j] is not None:
                sl, mask, orig = self.slot[j]
                region = out[sl]
                region[mask] = orig[mask]
        return out
