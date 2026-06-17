from src.utils.metrics import mae, mse


def evaluate_predictions(y_true, y_pred) -> dict[str, float]:
    """Evaluate next-day ADL predictions with baseline metrics."""
    return {
        "mse": mse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
    }

