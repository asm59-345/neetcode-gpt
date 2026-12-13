import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        eps = 1e-7
        y_true_arr = np.asarray(y_true, dtype=np.float64)
        p = np.clip(np.asarray(y_pred, dtype=np.float64), eps, 1.0 - eps)
        loss = -np.mean(
            y_true_arr * np.log(p) + (1.0 - y_true_arr) * np.log(1.0 - p)
        )
        return float(round(float(loss), 4))

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        eps = 1e-7
        y_true_arr = np.asarray(y_true, dtype=np.float64)
        p = np.clip(np.asarray(y_pred, dtype=np.float64), eps, 1.0 - eps)

        sample_losses = -np.sum(y_true_arr * np.log(p), axis=-1)
        loss = np.mean(sample_losses)
        return float(round(float(loss), 4))