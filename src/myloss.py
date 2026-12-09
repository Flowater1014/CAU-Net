from torch import nn
import torch


class ReconstructionLoss(nn.Module):
    def __init__(self, weight_amp=1.0, weight_phs=1.0, weight_diff=1.0):
        super(ReconstructionLoss, self).__init__()
        self.weight_amp = weight_amp
        self.weight_phs = weight_phs
        self.weight_diff = weight_diff
        self.mse_loss = nn.MSELoss()

    def forward(self, pred, target, diff, y_rec):
        pred_amp = torch.abs(pred)
        target_amp = torch.abs(target)

        pred_phs = torch.angle(pred)
        target_phs = torch.angle(target)

        amp_loss = self.mse_loss(pred_amp, target_amp)
        phs_loss = self.mse_loss(pred_phs, target_phs)
        diff_loss = self.mse_loss(y_rec, diff)

        total_loss = self.weight_amp * amp_loss + self.weight_phs * phs_loss + self.weight_diff * diff_loss
        return total_loss


