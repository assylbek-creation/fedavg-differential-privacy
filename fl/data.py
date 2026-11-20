"""FEMNIST (LEAF subset, 100 users) loading, preprocessing and the per-client 80/20 split.

Preprocessing: images are flattened to 784 floats and inverted (x -> 1 - x) so that the background is 0 and
the ink is 1. Inversion is a bijection on [0, 1]; the Laplace noise of Part 2 is symmetric, so adding noise
before or after inversion gives the same distribution of perturbed images.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "Assignment3-data"
N_CLASSES = 62
CLASS_NAMES = [str(d) for d in range(10)] + [chr(ord("A") + i) for i in range(26)] + \
              [chr(ord("a") + i) for i in range(26)]


@dataclass
class ClientData:
    cid: int
    x_train: np.ndarray  # (n_train, 784) float32 in [0, 1]
    y_train: np.ndarray  # (n_train,) int64
    x_val: np.ndarray
    y_val: np.ndarray

    @property
    def n_train(self) -> int:
        return len(self.y_train)

    @property
    def n_val(self) -> int:
        return len(self.y_val)


def _prep(images) -> np.ndarray:
    x = np.asarray(images, dtype=np.float32).reshape(len(images), -1)
    return 1.0 - x


def load_raw(data_dir: Path = DATA_DIR):
    """Returns list of (x, y) per client and (x_test, y_test). Test data is returned separately and must
    only be used for the final evaluation."""
    tr = np.load(data_dir / "train_data.npy", allow_pickle=True)
    te = np.load(data_dir / "test_data.npy", allow_pickle=True)
    clients = [(_prep(c["images"]), np.asarray(c["labels"], dtype=np.int64)) for c in tr]
    x_test, y_test = _prep(te[0]["images"]), np.asarray(te[0]["labels"], dtype=np.int64)
    return clients, (x_test, y_test)


def split_client(x: np.ndarray, y: np.ndarray, val_frac: float, rng: np.random.Generator):
    """Random split of one client's data into train/val. Edge cases: both parts get at least one sample
    whenever n >= 2 (so no client has an empty validation set and none loses all its training data);
    a client with a single sample keeps it for training."""
    n = len(y)
    if n == 0:
        raise ValueError("client without samples")
    n_val = int(round(val_frac * n))
    if n >= 2:
        n_val = min(max(n_val, 1), n - 1)
    else:
        n_val = 0
    perm = rng.permutation(n)
    vi, ti = perm[:n_val], perm[n_val:]
    return x[ti], y[ti], x[vi], y[vi]


def load_federated(seed: int = 0, val_frac: float = 0.2, data_dir: Path = DATA_DIR, iid: bool = False):
    """Loads all clients and splits each one 80/20. With iid=True all training samples are pooled,
    shuffled and redealt to the clients keeping each client's sample count (used only as a validation
    experiment: same data, same client sizes, but no label skew / writer heterogeneity)."""
    raw, test = load_raw(data_dir)
    if iid:
        sizes = [len(y) for _, y in raw]
        X = np.concatenate([x for x, _ in raw]); Y = np.concatenate([y for _, y in raw])
        perm = np.random.default_rng(10_000 + seed).permutation(len(Y))
        X, Y = X[perm], Y[perm]
        bounds = np.cumsum([0] + sizes)
        raw = [(X[a:b], Y[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
    clients = []
    for cid, (x, y) in enumerate(raw):
        rng = np.random.default_rng([seed, cid])
        xt, yt, xv, yv = split_client(x, y, val_frac, rng)
        clients.append(ClientData(cid, xt, yt, xv, yv))
    return clients, test
