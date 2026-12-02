import random
from random import randrange

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quantizer import QuantizeEMAReset


class ResidualVQ(nn.Module):
    """
    MoMask 风格 Residual VQ。
    - 输入:  (B, C, T)
    - 输出:  量化后潜变量 (B, C, T)
    - 索引:  (B, T, Q)
    """

    def __init__(
        self,
        num_quantizers,
        nb_code,
        code_dim,
        mu=0.99,
        shared_codebook=False,
        quantize_dropout_prob=0.0,
        quantize_dropout_cutoff_index=0,
    ):
        super().__init__()
        self.num_quantizers = num_quantizers

        if isinstance(nb_code, (list, tuple)):
            assert not shared_codebook, "shared_codebook + per-layer K incompatible"
            assert len(nb_code) == num_quantizers, \
                f"nb_code list len {len(nb_code)} != num_quantizers {num_quantizers}"
            self.nb_code_per_layer = [int(k) for k in nb_code]
        else:
            self.nb_code_per_layer = [int(nb_code)] * num_quantizers

        if shared_codebook:
            layer = QuantizeEMAReset(nb_code=self.nb_code_per_layer[0], code_dim=code_dim, mu=mu)
            self.layers = nn.ModuleList([layer for _ in range(num_quantizers)])
        else:
            self.layers = nn.ModuleList(
                [QuantizeEMAReset(nb_code=k, code_dim=code_dim, mu=mu) for k in self.nb_code_per_layer]
            )

        self.quantize_dropout_cutoff_index = quantize_dropout_cutoff_index
        self.quantize_dropout_prob = quantize_dropout_prob

    @property
    def codebooks(self):
        if len(set(self.nb_code_per_layer)) == 1:
            return torch.stack([layer.codebook for layer in self.layers], dim=0)  # (Q, K, D)
        return [layer.codebook for layer in self.layers]  # list when K differs

    def get_codes_from_indices(self, indices):
        """
        indices: (B, T, Q')，若 Q' < Q 会自动 pad 为 -1。
        返回 all_codes: (Q, B, T, D)
        """
        batch, tlen, qdim = indices.shape
        if qdim < self.num_quantizers:
            indices = F.pad(indices, (0, self.num_quantizers - qdim), value=-1)

        all_codes = []
        for qi, layer in enumerate(self.layers):
            idx = indices[:, :, qi].long().clone()  # (B, T)
            mask = idx.eq(-1)
            idx = idx.masked_fill(mask, 0)
            code = F.embedding(idx, layer.codebook)  # (B, T, D)
            code = code.masked_fill(mask.unsqueeze(-1), 0.0)
            all_codes.append(code)
        return torch.stack(all_codes, dim=0)  # (Q, B, T, D)

    def get_codebook_entry(self, indices):
        all_codes = self.get_codes_from_indices(indices)  # (Q, B, T, D)
        latent = torch.sum(all_codes, dim=0)  # (B, T, D)
        return latent.permute(0, 2, 1).contiguous()  # (B, D, T)

    def forward(self, x, sample_codebook_temp=None, force_dropout_index=-1):
        num_quant = self.num_quantizers
        quantized_out = 0.0
        residual = x
        all_losses = []
        all_indices = []
        all_perplexity = []

        should_dropout = self.training and random.random() < self.quantize_dropout_prob
        start_drop_quantize_index = num_quant
        null_indices = None

        if should_dropout:
            start_drop_quantize_index = randrange(self.quantize_dropout_cutoff_index, num_quant)
            null_indices = torch.full((x.shape[0], x.shape[-1]), -1, device=x.device, dtype=torch.long)

        if force_dropout_index >= 0:
            should_dropout = True
            start_drop_quantize_index = force_dropout_index
            null_indices = torch.full((x.shape[0], x.shape[-1]), -1, device=x.device, dtype=torch.long)

        for quantizer_index, layer in enumerate(self.layers):
            if should_dropout and quantizer_index > start_drop_quantize_index:
                all_indices.append(null_indices)
                continue

            quantized, embed_idx, loss, perplexity = layer(
                residual,
                return_idx=True,
                temperature=sample_codebook_temp if sample_codebook_temp is not None else 0.0,
            )
            residual = residual - quantized.detach()
            quantized_out = quantized_out + quantized
            all_indices.append(embed_idx)
            all_losses.append(loss)
            all_perplexity.append(perplexity)

        all_indices = torch.stack(all_indices, dim=-1)  # (B, T, Q)
        all_losses = sum(all_losses) / max(len(all_losses), 1)
        all_perplexity = sum(all_perplexity) / max(len(all_perplexity), 1)
        return quantized_out, all_indices, all_losses, all_perplexity

    def quantize(self, x, return_latent=False):
        all_indices = []
        residual = x
        all_codes = []

        for layer in self.layers:
            quantized, embed_idx, _, _ = layer(residual, return_idx=True)
            residual = residual - quantized.detach()
            all_indices.append(embed_idx)
            all_codes.append(quantized)

        code_idx = torch.stack(all_indices, dim=-1)  # (B, T, Q)
        if return_latent:
            return code_idx, torch.stack(all_codes, dim=0)  # (Q, B, C, T)
        return code_idx

