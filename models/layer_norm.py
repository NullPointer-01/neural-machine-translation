import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = d_model
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        # mean = x.mean(dim=-1, keepdim=True)
        # var = x.var(dim=-1, keepdim=True, unbiased=False)
        # return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta

        # Fused kernel operation
        return F.layer_norm(x, (self.d_model,), self.gamma, self.beta, self.eps)
