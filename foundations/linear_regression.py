import numpy as np

class Solution:
    def get_model_prediction(self, X: list[list[float]], weights: list[float]) -> list[float]:
        preds = np.asarray(X, dtype=float) @ np.asarray(weights, dtype=float)
        return [round(float(val), 5) for val in np.asarray(preds).reshape(-1)]

    def get_error(self, model_prediction: list[float], ground_truth: list[float]) -> float:
        preds = np.asarray(model_prediction, dtype=float).reshape(-1)
        truths = np.asarray(ground_truth, dtype=float).reshape(-1)
        n = len(preds)
        if n == 0:
            return 0.0

        mse = 0.0
        for p, a in zip(preds, truths):
            diff = float(p) - float(a)
            mse += diff ** 2

        return round(float(mse / n), 5)