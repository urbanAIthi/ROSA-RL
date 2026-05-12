import torch
import torch.nn as nn
import torch.nn.functional as F


class BCELoss(nn.Module):
    """
    BCE loss for multi-horizon binary occupancy prediction. --> Balanced FP / FN
    """

    def __init__(
        self,
        horizon: int = 5,
        logit_reg_weight: float = 0.01,
        loss_weight: float = 1.0,
    ):
        super().__init__()

        self.horizon = horizon
        self.logit_reg_weight = logit_reg_weight
        self.loss_weight = loss_weight

        # Equal weighting for all horizons
        self.register_buffer(
            "horizon_weights",
            torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0])
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ):
        """
        Args:
            logits (torch.Tensor): Model outputs of shape (batch_size, 5).
            targets (torch.Tensor): Ground truth tensor with the same shape as outputs.

        Returns:
            total_loss (torch.Tensor): Weighted loss.
            additional_information (Dict): Dictionary containing the individual weighted loss components:
                - 'bce_loss': BCE loss (float)
                - 'logit_reg': Logit regularization (float)
        """

        assert logits.shape == targets.shape

        # Symmetric BCE (core signal)
        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none"
        )

        # Explicit (but uniform) horizon weighting
        bce_loss = (bce * self.horizon_weights.unsqueeze(0)).mean()

        # Logit regularization
        # Keeps logits compact → fewer overconfident FP
        logit_reg = (logits ** 2).mean()

        total_loss = (
            bce_loss +
            self.logit_reg_weight * logit_reg
        ) * self.loss_weight

        additional_information = {
            "bce_loss": bce_loss.detach().item(),
            "logit_reg": logit_reg.detach().item(),
        }

        return total_loss, additional_information


if __name__ == "__main__":
    raise NotImplementedError("This script is not meant to be executed")
