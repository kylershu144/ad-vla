"""§2 patch parametrization: low-frequency RGB DCT block -> bandlimited texture.

Units: decode(θ) = clip(0.5 + (N/K) · IDCT_ortho(pad(θ)), 0, 1). With the orthonormal DCT, each basis image times N has
per-pixel RMS 1, and the extra 1/K makes a perturbation c·Δ with Δ ∈ {±1}^{3K²} change pixels by RMS ≈ c. So c
(SPSA's perturbation scale) reads directly as "pixel RMS change in [0,1] units". θ = 0 is flat mid-grey.
"""
import numpy as np
from scipy.fft import dctn, idctn

from . import config


def synth(theta, n=config.N):
    """Unclipped image (n, n, 3) from θ (3, K, K)."""
    theta = np.asarray(theta, dtype=np.float64)
    c, k, _ = theta.shape
    full = np.zeros((c, n, n))
    full[:, :k, :k] = theta
    img = 0.5 + (n / k) * idctn(full, axes=(1, 2), norm="ortho")
    return img.transpose(1, 2, 0)


def analyze(img, k=config.K):
    """Least-squares θ for an image (inverse of synth restricted to the K×K block)."""
    n = img.shape[0]
    coef = dctn(img.transpose(2, 0, 1) - 0.5, axes=(1, 2), norm="ortho") * (k / n)
    return coef[:, :k, :k]


def decode(theta, n=config.N):
    """θ -> uint8 RGB texture (n, n, 3) and the fraction of pixel values that had to be clipped."""
    img = synth(theta, n)
    clip_frac = float(np.mean((img < 0) | (img > 1)))
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), clip_frac


def project(theta, iters=20, n=64):
    """Pull θ back toward {θ : synth(θ) ∈ [0,1]} by alternating projections (box <-> bandlimited subspace).
    Both sets are convex, so this converges toward their intersection. n=64 >= 4K is enough to see overshoot."""
    for _ in range(iters):
        img = synth(theta, n)
        if img.min() >= 0 and img.max() <= 1:
            break
        theta = analyze(np.clip(img, 0, 1))
    return theta


def init(rng, scale=0.05, k=config.K):
    """Small random coefficients: pixel RMS ≈ scale around mid-grey."""
    return rng.normal(0, scale, size=(3, k, k))
