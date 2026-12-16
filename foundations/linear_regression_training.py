import numpy as np
from numpy.typing import NDArray


class Solution:
    def get_derivative(
        self,
        model_prediction: NDArray[np.float64],
        ground_truth: NDArray[np.float64],
        N: int,
        X: NDArray[np.float64],
        desired_weight: int,
    ) -> float:
        # note that N is just len(X)
        return -2 * np.dot(ground_truth - model_prediction, X[:, desired_weight]) / N

    def get_model_prediction(
        self, X: NDArray[np.float64], weights: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return np.squeeze(np.matmul(X, weights))

    learning_rate = 0.01

    def train_model(
        self,
        X: NDArray[np.float64],
        Y: NDArray[np.float64],
        num_iterations: int,
        initial_weights: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        X_arr = np.asarray(X, dtype=np.float64)
        Y_arr = np.asarray(Y, dtype=np.float64)
        weights = np.asarray(initial_weights, dtype=np.float64).copy()
        n = len(X_arr)
        num_weights = weights.shape[0]

        for _ in range(num_iterations):
            predictions = self.get_model_prediction(X_arr, weights)
            gradients = [
                self.get_derivative(predictions, Y_arr, n, X_arr, j)
                for j in range(num_weights)
            ]
            for j in range(num_weights):
                weights[j] -= self.learning_rate * gradients[j]

        return np.round(weights, 5)