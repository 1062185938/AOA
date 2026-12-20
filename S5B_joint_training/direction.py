"""S5-A direction residuals on the unchanged chart output coordinate system."""

import numpy as np
import torch
from torch import nn
from scipy.special import expit


def quality_weights(obs, q5):
    r_sub = np.stack((obs['h_quality'], obs['v_quality']), axis=-1)
    r_pair = np.stack((obs['h_r_pair'], obs['v_r_pair']), axis=-1)
    snr = np.stack((obs['ap_snr'], obs['v_snr']), axis=-1)
    gate = np.stack((obs['h_pass'], obs['v_pass']), axis=-1)
    continuous = (
        expit((r_sub - q5['r_sub_center']) / q5['r_sub_scale'])
        * expit((r_pair - q5['r_pair_center']) / q5['r_pair_scale'])
        * expit((snr - q5['snr_center_db']) / q5['snr_scale_db'])
    )
    settings = [np.ones_like(r_sub), gate, gate * r_sub, gate * r_pair, gate * r_sub * r_pair, continuous]
    return {f'Q{i}': np.asarray(weights, dtype=np.float32) for i, weights in enumerate(settings)}


class DirectionLoss(nn.Module):
    def __init__(self, centers, axes, wavenumber_spacing, height):
        super().__init__()
        self.register_buffer('centers', torch.as_tensor(centers, dtype=torch.float32))
        self.register_buffer('axes', torch.as_tensor(axes, dtype=torch.float32))
        self.register_buffer('wavenumber_spacing', torch.as_tensor(wavenumber_spacing, dtype=torch.float32))
        self.height = height

    def project(self, xy):
        xyz = torch.cat((xy, torch.full_like(xy[:, :1], self.height)), dim=-1)
        delta = xyz[:, None, :] - self.centers
        vec = delta / (torch.linalg.vector_norm(delta, dim=-1, keepdim=True) + 1e-8)
        return (vec[:, :, None, :] * self.axes).sum(dim=-1)

    def forward(self, xy, target, weights, *, phase=False):
        predicted = self.project(xy)
        if phase:
            predicted = predicted * self.wavenumber_spacing
        target = torch.where(weights > 0, target, predicted.detach())
        residual = predicted - target
        penalty = 1 - torch.cos(residual) if phase else residual.square()
        return (weights * penalty).sum(dim=(0, 1)) / (weights.sum(dim=(0, 1)) + 1e-8)
