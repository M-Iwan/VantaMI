import torch
from torch import nn, Tensor


class CensoredMSELoss(nn.MSELoss):
    """
    Element-wise mean squared error loss supporting censored targets.
    """

    UPPER = -1
    EXACT = 0
    LOWER = 1

    def forward(self, y_pred: Tensor, y_true: Tensor, y_rel: Tensor) -> Tensor:
        """
        Calculate an element-wise censored mean squared error loss.

        Parameters
        ----------
        y_pred: torch.Tensor
            Model predictions.
        y_true: torch.Tensor
            Exact target values or censoring boundaries.
        y_rel: torch.Tensor
            Per-target relation encoding. `-1` denotes smaller than, `0` denotes exact, and `1` denotes greater than.

        Returns
        -------
        torch.Tensor
            Element-wise loss values with the same shape as `y_pred`.
        """
        exact_loss = super().forward(y_pred, y_true)

        upper_violation = torch.relu(y_pred - y_true)
        lower_violation = torch.relu(y_true - y_pred)

        upper_loss = upper_violation.square()
        lower_loss = lower_violation.square()

        loss = exact_loss.clone()

        upper_mask = y_rel == self.UPPER
        lower_mask = y_rel == self.LOWER

        loss[upper_mask] = upper_loss[upper_mask]
        loss[lower_mask] = lower_loss[lower_mask]

        return loss


class CensoredHuberLoss(nn.SmoothL1Loss):
    """
    Element-wise Smooth L1 loss supporting censored targets.
    """

    UPPER = -1
    EXACT = 0
    LOWER = 1

    def forward(self, y_pred: Tensor, y_true: Tensor, y_rel: Tensor) -> Tensor:
        """
        Calculate an element-wise censored Smooth L1 loss.

        Parameters
        ----------
        y_pred: torch.Tensor
            Model predictions.
        y_true: torch.Tensor
            Exact target values or censoring boundaries.
        y_rel: torch.Tensor
            Per-target relation encoding. `-1` denotes smaller than, `0` denotes exact, and `1` denotes greater than.

        Returns
        -------
        torch.Tensor
            Element-wise loss values with the same shape as `y_pred`.
        """
        exact_loss = super().forward(y_pred, y_true)

        zero = torch.zeros_like(y_pred)
        upper_violation = torch.relu(y_pred - y_true)
        lower_violation = torch.relu(y_true - y_pred)

        upper_loss = super().forward(upper_violation, zero)
        lower_loss = super().forward(lower_violation, zero)

        loss = exact_loss.clone()

        upper_mask = y_rel == self.UPPER
        lower_mask = y_rel == self.LOWER

        loss[upper_mask] = upper_loss[upper_mask]
        loss[lower_mask] = lower_loss[lower_mask]

        return loss


class CensoredGaussianNLLLoss(nn.Module):
    """
    Element-wise Gaussian negative log likelihood supporting censored targets.

    Exact targets use Gaussian negative log likelihood. Upper-censored targets
    use the negative log probability below the target boundary. Lower-censored
    targets use the negative log probability above the target boundary.
    """

    UPPER = -1
    EXACT = 0
    LOWER = 1

    def __init__(self, reduction: str = "none") -> None:
        """
        Initialize the CensoredGaussianNLLLoss.

        Parameters
        ----------
        reduction: str, default="none"
            Reduction applied to loss values. Only `none` is supported.
        """
        super().__init__()

        if reduction != "none":
            raise ValueError("CensoredGaussianNLLLoss requires reduction='none'.")

        self.reduction = reduction

    def forward(self, y_mean: Tensor, y_scale: Tensor, y_true: Tensor, y_rel: Tensor) -> Tensor:
        """
        Calculate element-wise censored Gaussian negative log likelihood.

        Parameters
        ----------
        y_mean: torch.Tensor
            Predicted Gaussian means.
        y_scale: torch.Tensor
            Positive predicted Gaussian standard deviations.
        y_true: torch.Tensor
            Exact target values or censoring boundaries.
        y_rel: torch.Tensor
            Per-target relation encoding. `-1` denotes smaller than, `0` denotes exact, and `1` denotes greater than.

        Returns
        -------
        torch.Tensor
            Element-wise loss values with the same shape as `y_mean`.
        """
        z_score = (y_true - y_mean) / y_scale

        exact_loss = 0.5 * z_score.square() + torch.log(y_scale) + 0.5 * np.log(2.0 * np.pi)
        upper_loss = -torch.special.log_ndtr(z_score)
        lower_loss = -torch.special.log_ndtr(-z_score)

        loss = exact_loss.clone()

        upper_mask = y_rel == self.UPPER
        lower_mask = y_rel == self.LOWER

        loss[upper_mask] = upper_loss[upper_mask]
        loss[lower_mask] = lower_loss[lower_mask]

        return loss
