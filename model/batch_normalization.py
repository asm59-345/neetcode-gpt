import numpy as np
from typing import Tuple, List


class Solution:
    def batch_norm(
        self,
        x: List[List[float]],
        gamma: List[float],
        beta: List[float],
        running_mean: List[float],
        running_var: List[float],
        momentum: float,
        eps: float,
        training: bool,
    ) -> Tuple[List[List[float]], List[float], List[float]]:
    
        x_arr = np.asarray(x, dtype=np.float64)
        gamma_arr = np.asarray(gamma, dtype=np.float64)
        beta_arr = np.asarray(beta, dtype=np.float64)
        mean_arr = np.asarray(running_mean, dtype=np.float64).copy()
        var_arr = np.asarray(running_var, dtype=np.float64).copy()

        if training:
            batch_mean = np.mean(x_arr, axis=0)
            batch_var = np.var(x_arr, axis=0)  # population variance (ddof=0)

            x_hat = (x_arr - batch_mean) / np.sqrt(batch_var + eps)

            mean_arr = (1.0 - momentum) * mean_arr + momentum * batch_mean
            var_arr = (1.0 - momentum) * var_arr + momentum * batch_var
        else:
            x_hat = (x_arr - mean_arr) / np.sqrt(var_arr + eps)

        y = gamma_arr * x_hat + beta_arr

        y_rounded = np.round(y, 4).tolist()
        mean_rounded = np.round(mean_arr, 4).tolist()
        var_rounded = np.round(var_arr, 4).tolist()

        return y_rounded, mean_rounded, var_rounded