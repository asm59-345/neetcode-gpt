from typing import List
import torch
import torch.nn as nn


class Solution:
    def detect_dead_neurons(self, model: nn.Module, x: torch.Tensor) -> List[float]:
        dead_fractions: List[float] = []
        hooks = []

        def hook_fn(module: nn.Module, inputs, output: torch.Tensor):
            # output shape: (batch_size, ...)
            # A neuron is dead if its output is 0 for ALL samples in the batch.
            dims = tuple(range(output.ndim - 1)) if output.ndim > 1 else (0,)
            dead_mask = (output == 0).all(dim=dims)
            fraction = dead_mask.float().mean().item()
            dead_fractions.append(round(fraction, 4))

        for module in model.modules():
            if isinstance(module, nn.ReLU):
                hooks.append(module.register_forward_hook(hook_fn))

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                model(x)
        finally:
            for h in hooks:
                h.remove()
            if was_training:
                model.train()

        return dead_fractions

    def suggest_fix(self, dead_fractions: List[float]) -> str:
        if not dead_fractions:
            return "healthy"

        # 1. Any layer > 0.5
        if any(f > 0.5 for f in dead_fractions):
            return "use_leaky_relu"

        # 2. First layer > 0.3
        if dead_fractions[0] > 0.3:
            return "reinitialize"

        # 3. Strictly increasing with depth AND last layer > 0.1
        strictly_increasing = all(
            dead_fractions[i] < dead_fractions[i + 1]
            for i in range(len(dead_fractions) - 1)
        )
        if strictly_increasing and dead_fractions[-1] > 0.1:
            return "reduce_learning_rate"

        # 4. Max dead fraction < 0.1
        if max(dead_fractions) < 0.1:
            return "healthy"

        # 5. Otherwise
        return "healthy"