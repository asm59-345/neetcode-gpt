import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(
        self,
        x: NDArray[np.float64],
        weights: List[NDArray[np.float64]],
        biases: List[NDArray[np.float64]],
    ) -> NDArray[np.float64]:
        h = x
        num_layers = len(weights)

        for i, (w, b) in enumerate(zip(weights, biases)):
            z = h @ w + b
            if i < num_layers - 1:
                h = np.maximum(0.0, z)
            else:
                h = z

        return np.round(h, 5)