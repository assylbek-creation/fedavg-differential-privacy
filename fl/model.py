"""2-layer fully connected network (784 -> 128 -> ReLU -> 62) and flat-parameter helpers."""
import numpy as np
import torch
from torch import nn

from .data import N_CLASSES

IN_DIM, HIDDEN = 28 * 28, 128


def make_model(seed: int | None = None) -> nn.Module:
    if seed is not None:
        torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(IN_DIM, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, N_CLASSES))


def get_flat(model: nn.Module) -> np.ndarray:
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach().cpu().numpy().copy()


def set_flat(model: nn.Module, flat: np.ndarray) -> nn.Module:
    """Copies `flat` into the model's parameters. NB: torch.nn.utils.vector_to_parameters would make the
    parameters *views* of the numpy array, so local SGD would silently overwrite the server's global
    weights in place (found by test T1, see the report) -- hence the explicit copy."""
    vec = torch.tensor(np.asarray(flat), dtype=torch.float32)
    if vec.numel() != sum(p.numel() for p in model.parameters()):
        raise ValueError("parameter vector has the wrong length")
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(vec[i:i + p.numel()].view_as(p)); i += p.numel()
    return model


N_PARAMS = IN_DIM * HIDDEN + HIDDEN + HIDDEN * N_CLASSES + N_CLASSES


@torch.no_grad()
def evaluate(model: nn.Module, x: np.ndarray, y: np.ndarray, batch: int = 8192):
    """Returns (summed cross-entropy loss, number correct, n) so that callers can aggregate exactly."""
    if len(y) == 0:
        return 0.0, 0, 0
    loss_sum, correct = 0.0, 0
    for i in range(0, len(y), batch):
        xb = torch.as_tensor(x[i:i + batch]); yb = torch.as_tensor(y[i:i + batch])
        out = model(xb)
        loss_sum += nn.functional.cross_entropy(out, yb, reduction="sum").item()
        correct += (out.argmax(1) == yb).sum().item()
    return loss_sum, correct, len(y)


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray) -> np.ndarray:
    return model(torch.as_tensor(x)).argmax(1).numpy()
