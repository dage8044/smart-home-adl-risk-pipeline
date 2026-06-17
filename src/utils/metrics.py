import numpy as np


def mse(y_true, y_pred) -> float:
    values = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(values**2))


def mae(y_true, y_pred) -> float:
    values = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(values)))

