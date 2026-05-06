import numpy as np
import torch
from torch import nn


class DDPM(nn.Module):
    def __init__(self,
                 timestep: int,
                 eps_model: nn.Module,
                 ):
        super().__init__()
        self.timestep = timestep
        self.eps_model = eps_model

        beta = torch.linspace(1e-4, 0.02, timestep)  # 生成单步噪声方差,字面意思：在 1e-4（0.0001）和 0.02 之间，均匀地生成 timestep 个数字。

        alpha = 1 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)  # alpha = [a1, a2, a3]->[a1, a1*a2, a1*a2*a3]

        self.register_buffer('alpha', alpha)
        self.register_buffer('beta', beta)
        self.register_buffer('alpha_bar', alpha_bar)

    def q_sample(self,
                 x_0: torch.Tensor,
                 t: torch.Tensor,
                 eps: torch.Tensor,
                 ) -> torch.Tensor:
        # t.shape == (batch_size,)
        # x_0.shape == (batch_size, channel, height, width)
        mean = torch.sqrt(self.alpha_bar[t])[:, None, None, None] * x_0  # 把alpha_bar[t]广播到x_0的形状

        var = (1 - self.alpha_bar[t])[:, None, None, None]
        x_t = mean + torch.sqrt(var) * eps
        return x_t

    def p_sample(self,
                 x_t: torch.Tensor,
                 t: torch.Tensor,
                 z: torch.Tensor, ) -> torch.Tensor:
        eps_theta = self.eps_model(x_t, t)
        alpha = self.alpha[t][:, None, None, None]
        alpha_bar = self.alpha_bar[t][:, None, None, None]

        mean = 1 / torch.sqrt(alpha) * (x_t - (1 - alpha) / torch.sqrt(1 - alpha_bar) * eps_theta)

        var = self.beta[t][:, None, None, None]

        x_0 = mean + torch.sqrt(var) * z
        return x_0


