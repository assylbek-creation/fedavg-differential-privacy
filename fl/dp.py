"""Laplace input perturbation (Part 2): X' = X + eps, eps_ij ~ Lap(0, b) i.i.d. for every pixel."""
import numpy as np


def laplace_noise(shape, b: float, rng: np.random.Generator) -> np.ndarray:
    if b < 0:
        raise ValueError("noise scale b must be >= 0")
    if b == 0:  # edge case: b = 0 must reproduce the clean data exactly (no RNG draws, no float change)
        return np.zeros(shape, dtype=np.float32)
    return rng.laplace(0.0, b, size=shape).astype(np.float32)


def perturb(x: np.ndarray, b: float, rng: np.random.Generator, clip: bool = False) -> np.ndarray:
    """Returns X + Laplace(0, b) noise. The assignment's mechanism does not clip; clip=True (to [0, 1]) is
    only an ablation -- clipping is post-processing, so it does not weaken the privacy guarantee."""
    xp = x + laplace_noise(x.shape, b, rng)
    if clip:
        np.clip(xp, 0.0, 1.0, out=xp)
    return xp


VAL_STREAM = 2  # stream tag of the noise added to a client's validation split


def client_noise_rng(seed: int, cid: int, epoch: int | None = None, stream: int = 1) -> np.random.Generator:
    """RNG of a client's private noise. The perturbed dataset is generated once per client (epoch=None) and
    is identical in every round, so a client never releases two different noisy copies of the same image
    (that would average the noise away). epoch=k is used only for the 'fresh noise per epoch' ablation."""
    if stream != 1:
        return np.random.default_rng([7_777, seed, cid, stream])
    key = [7_777, seed, cid] if epoch is None else [7_777, seed, cid, 1, epoch]
    return np.random.default_rng(key)


def epsilon_per_pixel(b: float, sensitivity: float = 1.0) -> float:
    """Laplace mechanism: eps = Delta_1 / b. With pixels in [0, 1], one pixel has sensitivity 1;
    a whole image (784 pixels) has L1 sensitivity 784."""
    return np.inf if b == 0 else sensitivity / b
