from typing import Dict, List
import torch
import torch.nn as nn


class Solution:
    def compute_activation_stats(
        self, model: nn.Module, x: torch.Tensor
    ) -> List[Dict[str, float]]:
        stats: List[Dict[str, float]] = []
        hooks = []

        def make_hook():
            def hook(_module, _inp, output):
                # output shape: (batch_size, ..., features)
                out = output.detach()
                flat = out.reshape(-1, out.shape[-1]) if out.ndim > 1 else out.unsqueeze(0)

                mean_val = round(out.mean().item(), 4)
                std_val = round(out.std().item(), 4)

                # Dead neuron: output <= 0 for ALL samples in the batch
                never_active = (flat <= 0).all(dim=0).float().mean().item()
                dead_fraction = round(never_active, 4)

                stats.append(
                    {
                        "mean": mean_val,
                        "std": std_val,
                        "dead_fraction": dead_fraction,
                    }
                )

            return hook

        for module in model.modules():
            if isinstance(module, nn.Linear):
                hooks.append(module.register_forward_hook(make_hook()))

        try:
            with torch.no_grad():
                model(x)
        finally:
            for h in hooks:
                h.remove()

        return stats

    def compute_gradient_stats(
        self, model: nn.Module, x: torch.Tensor, y: torch.Tensor
    ) -> List[Dict[str, float]]:
        model.zero_grad()

        criterion = nn.MSELoss()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()

        grad_stats: List[Dict[str, float]] = []
        for module in model.modules():
            if isinstance(module, nn.Linear) and module.weight.grad is not None:
                grad = module.weight.grad.detach()
                grad_stats.append(
                    {
                        "mean": round(grad.mean().item(), 4),
                        "std": round(grad.std().item(), 4),
                        "norm": round(torch.norm(grad).item(), 4),
                    }
                )

        return grad_stats

    def diagnose(
        self,
        activation_stats: List[Dict[str, float]],
        gradient_stats: List[Dict[str, float]],
    ) -> str:
        # 1. Dead neurons
        if any(s["dead_fraction"] > 0.5 for s in activation_stats):
            return "dead_neurons"

        # 2. Exploding gradients (weight grad norm)
        if any(g["norm"] > 1000 for g in gradient_stats):
            return "exploding_gradients"

        # 3. Vanishing gradients (last layer weight grad norm)
        if gradient_stats and gradient_stats[-1]["norm"] < 1e-5:
            return "vanishing_gradients"

        # 4. Activation std thresholds
        if any(s["std"] < 0.1 for s in activation_stats):
            return "vanishing_gradients"
        if any(s["std"] > 10.0 for s in activation_stats):
            return "exploding_gradients"

        # 5. Healthy
        return "healthy"