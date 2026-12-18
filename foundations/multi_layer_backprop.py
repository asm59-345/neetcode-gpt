import numpy as np
from typing import List


class Solution:
    def forward_and_backward(self,
                              x: List[float],
                              W1: List[List[float]], b1: List[float],
                              W2: List[List[float]], b2: List[float],
                              y_true: List[float]) -> dict:
      
        h_size = len(W1)
        out_size = len(W2)
        in_size = len(x)

        z1 = [sum(W1[i][j] * x[j] for j in range(in_size)) + b1[i] for i in range(h_size)]
        a1 = [max(0.0,v) for v in z1]
        z2 = [sum(W2[i][j] * a1[j] for j in range(h_size)) + b2[i] for i in range(out_size)]

# MSE loss
        loss = sum((z2[i] - y_true[i]) ** 2 for i in range(out_size)) / out_size

#bckwordpass
        dz2 = [2.0 * (z2[i] - y_true[i]) / out_size for i in range(out_size)]
        dW2 = [[dz2[i] * a1[j] for j in range(h_size)] for i in range(out_size)]
        db2 = dz2[:]


        da1 = [sum(dz2[i] * W2[i][j] for i in range(out_size)) for j in range(h_size)]
        dz1 = [da1[i] if z1[i] > 0 else 0.0 for i in range(h_size)]

        dW1 = [[dz1[i] * x[j] for j in range(in_size)] for i in range(h_size)]
        db1 = dz1[:]

        return {
            'loss': round(loss, 4),
            'dW1': [[round(v, 4) for v in row] for row in dW1],
            'db1': [round(v, 4) for v in db1],
            'dW2': [[round(v, 4) for v in row] for row in dW2],
            'db2': [round(v, 4) for v in db2],
        }



