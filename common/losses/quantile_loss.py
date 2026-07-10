from typing import List, Optional

import torch
import torch.nn as nn


class MultiQuantilePinballLoss(nn.Module):
    """Multi-quantile pinball (quantile regression) loss.

    Expects channel-last tensors matching FlowCast's convention:
      pred:   (B, T, H, W, Q, C)
      target: (B, T, H, W, C)
    """

    def __init__(
        self,
        quantiles: List[float],
        quantile_weights: Optional[List[float]] = None,
        reduction: str = "none",
    ) -> None:
        super().__init__()

        if len(quantiles) == 0:
            raise ValueError("quantiles must be a non-empty list.")
        for q in quantiles:
            if not (0.0 < q < 1.0):
                raise ValueError(f"Each quantile must be in (0, 1), got {q}.")
        if 0.5 not in quantiles:
            raise ValueError(
                "quantiles must include 0.5 (median) since it is used as the "
                "deterministic velocity during ODE integration."
            )
        if reduction not in ("none", "mean", "sum"):
            raise ValueError(f"Invalid reduction: {reduction}")

        if quantile_weights is None:
            quantile_weights = [1.0] * len(quantiles)
        if len(quantile_weights) != len(quantiles):
            raise ValueError("quantile_weights must have the same length as quantiles.")

        self.reduction = reduction
        self.median_index = quantiles.index(0.5)

        self.register_buffer("quantiles", torch.tensor(quantiles, dtype=torch.float32))
        self.register_buffer(
            "quantile_weights", torch.tensor(quantile_weights, dtype=torch.float32)
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.ndim != target.ndim + 1:
            raise ValueError(
                f"Expected pred to have one more dim than target (the quantile dim), "
                f"got pred.shape={tuple(pred.shape)}, target.shape={tuple(target.shape)}."
            )

        pred = pred.float()
        target = target.float()

        q_dim = pred.ndim - 2
        target = target.unsqueeze(q_dim)

        view_shape = [1] * pred.ndim
        view_shape[q_dim] = self.quantiles.shape[0]
        qvals = self.quantiles.view(*view_shape).to(pred.device)
        qweights = self.quantile_weights.view(*view_shape).to(pred.device)

        error = target - pred
        loss = torch.maximum(qvals * error, (qvals - 1.0) * error)
        loss = loss * qweights

        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "mean":
            return loss.mean()
        return loss
