"""HMMR synthesis layers and nearest-code lookup."""

import torch
from torch import nn

from .rvq import ResidualVQ


class ParallelResidualVectorQuantizer(nn.Module):
    """Shared residual codebooks over parallel rest-face tokens."""

    def __init__(
        self,
        n_embed: int,
        token_dim: int,
        num_tokens: int,
        num_quantizers: int,
        mu: float = 0.99,
        shared_codebook: bool = False,
        quantize_dropout_prob: float = 0.0,
        quantize_dropout_cutoff_index: int = 0,
    ):
        super().__init__()
        self.n_embed = int(n_embed)
        self.token_dim = int(token_dim)
        self.num_tokens = int(num_tokens)
        self.num_quantizers = int(num_quantizers)
        self.code_dim = self.token_dim * self.num_tokens
        self.rvq = ResidualVQ(
            num_quantizers=self.num_quantizers,
            nb_code=self.n_embed,
            code_dim=self.token_dim,
            mu=mu,
            shared_codebook=shared_codebook,
            quantize_dropout_prob=quantize_dropout_prob,
            quantize_dropout_cutoff_index=quantize_dropout_cutoff_index,
        )

    def _flatten_tokens(self, x_bct: torch.Tensor):
        bsz, channels, frames = x_bct.shape
        if channels != self.code_dim:
            raise ValueError(
                f"ParallelResidualVectorQuantizer expected C={self.code_dim} "
                f"({self.num_tokens}x{self.token_dim}), got C={channels}"
            )
        x_btc = x_bct.permute(0, 2, 1).contiguous()
        x_btnd = x_btc.view(bsz, frames, self.num_tokens, self.token_dim)
        x_flat = (
            x_btnd.permute(0, 2, 3, 1)
            .contiguous()
            .view(bsz * self.num_tokens, self.token_dim, frames)
        )
        return x_flat, bsz, frames

    def _unflatten_tokens(self, z_flat: torch.Tensor, bsz: int, frames: int):
        z = z_flat.view(bsz, self.num_tokens, self.token_dim, frames)
        return (
            z.permute(0, 3, 1, 2)
            .contiguous()
            .view(bsz, frames, self.code_dim)
            .permute(0, 2, 1)
            .contiguous()
        )

    def forward(self, x_bct):
        tokens, batch, frames = self._flatten_tokens(x_bct)
        quantized, _, _, _ = self.rvq(tokens)
        return self._unflatten_tokens(quantized, batch, frames)


class Decoder(nn.Module):
    """
    Temporal mesh decoder with channels-last output (B, T, C).
    """

    def __init__(self, latent_dim: int, vertex_dim: int):
        super().__init__()
        width = 512
        self.model = nn.Sequential(
            nn.Conv1d(latent_dim, width, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(width, width, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(width, vertex_dim, 3, padding=1),
        )

    def forward(self, x):
        return self.model(x).permute(0, 2, 1)
