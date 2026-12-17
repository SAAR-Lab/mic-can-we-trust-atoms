"""Image enhancers. All operate on the image normalised to its 1st and 99th percentiles."""

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter
from skimage.restoration import (denoise_nl_means, denoise_tv_chambolle, denoise_wavelet,
                                 estimate_sigma)

from . import config


def normalize(img):
    """Percentile normalisation used by the starter detector."""
    img = np.asarray(img, float)
    lo, hi = np.percentile(img, [1, 99])
    return (img - lo) / max(hi - lo, 1e-12)


def noise_sigma(x):
    """Wavelet-based Gaussian noise estimate (Donoho MAD)."""
    return float(estimate_sigma(x))


def enhance(name, x, nets=None):
    """Apply enhancer `name` to a normalised image `x`.

    `nets` maps learned-enhancer names to callables (see `nets.denoiser`)."""
    p = config.ENHANCERS[name]
    if name == "raw":
        return x.copy()
    if name == "gauss":
        return gaussian_filter(x, p["sigma"])
    if name == "median":
        return median_filter(x, size=p["size"])
    if name == "tv":
        return denoise_tv_chambolle(x, weight=p["weight"])
    if name == "wavelet":
        return denoise_wavelet(x, method="BayesShrink", mode="soft", rescale_sigma=True)
    if name == "nlm":
        s = noise_sigma(x)
        return denoise_nl_means(x, h=p["h_factor"] * s, sigma=s, patch_size=3, patch_distance=5,
                                fast_mode=True)
    if name == "bm3d":
        import bm3d
        s = max(noise_sigma(x), 1e-4)
        stage = (bm3d.BM3DStages.HARD_THRESHOLDING if p.get("stage") == "hard"
                 else bm3d.BM3DStages.ALL_STAGES)
        return np.asarray(bm3d.bm3d(x, s, stage_arg=stage), float)
    if name in config.LEARNED_ENHANCERS:
        return nets[name](x)
    raise KeyError(name)


def perturb(kind, x, seed):
    """Return (perturbed input, map back an output image, map back coordinates)."""
    if kind == "flip":
        return (x[:, ::-1].copy(), lambda y: y[:, ::-1].copy(),
                lambda xy, w: np.column_stack([w - 1 - xy[:, 0], xy[:, 1]]))
    if kind == "renoise":
        s = noise_sigma(x)
        rng = np.random.default_rng(seed)
        return (x + rng.normal(0, config.RENOISE_FACTOR * s, x.shape), lambda y: y,
                lambda xy, w: xy)
    raise KeyError(kind)
