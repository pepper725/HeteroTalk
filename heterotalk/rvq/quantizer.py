import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _log(t, eps=1e-20):
    return torch.log(t.clamp(min=eps))


def _gumbel_noise(t):
    noise = torch.zeros_like(t).uniform_(0, 1)
    return -_log(-_log(noise))


def _gumbel_sample(logits, temperature=1.0, stochastic=False, dim=-1, training=True):
    if training and stochastic and temperature > 0:
        sampling_logits = (logits / temperature) + _gumbel_noise(logits)
    else:
        sampling_logits = logits
    return sampling_logits.argmax(dim=dim)


class QuantizeEMAReset(nn.Module):
    """
    单层 EMA 码本量化器（MoMask 迁移）。
    输入/输出通道格式为 (B, C, T)。
    """

    def __init__(self, nb_code, code_dim, mu=0.99):
        super().__init__()
        self.nb_code = nb_code
        self.code_dim = code_dim
        self.mu = mu
        self.reset_codebook()

    def reset_codebook(self):
        self.init = False
        self.code_sum = None
        self.code_count = None
        self.register_buffer("codebook", torch.zeros(self.nb_code, self.code_dim, requires_grad=False))

    def _tile(self, x):
        nb_code_x, code_dim = x.shape
        if nb_code_x < self.nb_code:
            n_repeats = (self.nb_code + nb_code_x - 1) // nb_code_x
            std = 0.01 / np.sqrt(code_dim)
            out = x.repeat(n_repeats, 1) + torch.randn_like(x.repeat(n_repeats, 1)) * std
            return out
        return x

    def init_codebook(self, x):
        out = self._tile(x)
        self.codebook = out[: self.nb_code]
        self.code_sum = self.codebook.clone()
        self.code_count = torch.ones(self.nb_code, device=self.codebook.device)
        self.init = True

    def preprocess(self, x):
        # (B, C, T) -> (B*T, C)
        return x.permute(0, 2, 1).contiguous().view(-1, x.shape[1])

    def quantize(self, x, sample_codebook_temp=0.0):
        # x: (B*T, C)
        k_w = self.codebook.t()  # (C, K)
        distance = (
            torch.sum(x ** 2, dim=-1, keepdim=True)
            - 2 * torch.matmul(x, k_w)
            + torch.sum(k_w ** 2, dim=0, keepdim=True)
        )
        return _gumbel_sample(
            -distance,
            dim=-1,
            temperature=sample_codebook_temp,
            stochastic=True,
            training=self.training,
        )

    def dequantize(self, code_idx):
        return F.embedding(code_idx, self.codebook)

    @torch.no_grad()
    def compute_perplexity(self, code_idx):
        code_onehot = torch.zeros(self.nb_code, code_idx.shape[0], device=code_idx.device)
        code_onehot.scatter_(0, code_idx.view(1, code_idx.shape[0]), 1)
        code_count = code_onehot.sum(dim=-1)
        prob = code_count / torch.sum(code_count)
        return torch.exp(-torch.sum(prob * torch.log(prob + 1e-7)))

    @torch.no_grad()
    def update_codebook(self, x, code_idx):
        code_onehot = torch.zeros(self.nb_code, x.shape[0], device=x.device)
        code_onehot.scatter_(0, code_idx.view(1, x.shape[0]), 1)
        code_sum = torch.matmul(code_onehot, x)
        code_count = code_onehot.sum(dim=-1)

        out = self._tile(x)
        code_rand = out[: self.nb_code]

        self.code_sum = self.mu * self.code_sum + (1.0 - self.mu) * code_sum
        self.code_count = self.mu * self.code_count + (1.0 - self.mu) * code_count

        usage = (self.code_count.view(self.nb_code, 1) >= 1.0).float()
        code_update = self.code_sum.view(self.nb_code, self.code_dim) / self.code_count.view(self.nb_code, 1)
        self.codebook = usage * code_update + (1 - usage) * code_rand

        prob = code_count / torch.sum(code_count)
        return torch.exp(-torch.sum(prob * torch.log(prob + 1e-7)))

    def forward(self, x, return_idx=False, temperature=0.0):
        bsz, _, tlen = x.shape
        x_flat = self.preprocess(x)
        if self.training and not self.init:
            self.init_codebook(x_flat)

        code_idx = self.quantize(x_flat, temperature)
        x_d = self.dequantize(code_idx)

        if self.training:
            perplexity = self.update_codebook(x_flat, code_idx)
        else:
            perplexity = self.compute_perplexity(code_idx)

        commit_loss = F.mse_loss(x_flat, x_d.detach())
        # straight-through
        x_d = x_flat + (x_d - x_flat).detach()
        x_d = x_d.view(bsz, tlen, -1).permute(0, 2, 1).contiguous()
        code_idx = code_idx.view(bsz, tlen).contiguous()

        if return_idx:
            return x_d, code_idx, commit_loss, perplexity
        return x_d, commit_loss, perplexity

