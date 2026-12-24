import numpy as np
from typing import List


class Solution:
    def rms_norm(self, x: List[float], gamma: List[float], eps: float) -> List[float]:
        # Implement RMS Normalization (similar to LayerNorm but without mean centering or beta)
        # Normalize x, then scale by gamma
        # Return result rounded to 4 decimal places as a list
        n = len(x)
        if n == 0:
            return []

        mean_sq = sum(val* val for val in x ) / n
        rms = math.sqrt(mean_sq + eps)

        return [round((val / rms) * g,4) for val ,g in zip(x, gamma)]