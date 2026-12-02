"""Checkpoint-compatible synthesis path for HeteroTalk."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Wav2Vec2Config, Wav2Vec2Model

from .attention import PeriodicPositionalEncoding, enc_dec_mask, init_biased_mask
from .codec import Decoder, ParallelResidualVectorQuantizer


AUDIO_BACKBONE = "jonatasgrosman/wav2vec2-large-xlsr-53-english"
AUDIO_REVISION = "569a6236e92bd5f7652a0420bfe9bb94c5664080"
MAX_FRAMES = 600
FEATURE_DIM = 1024
LATENT_DIM = 512
ATTENTION_HEADS = 4


@dataclass(frozen=True)
class DatasetSpec:
    model_name: str
    vertex_dim: int
    fps: int
    audio_pad: int
    codebook_size: int
    codebook_depth: int
    subjects: tuple


DATASETS = {
    "biwi": DatasetSpec(
        "BIWI", 70110, 25, 2, 64, 4,
        ("F2", "F3", "F4", "M3", "M4", "M5"),
    ),
    "vocaset": DatasetSpec(
        "vocaset", 15069, 30, 0, 128, 2,
        (
            "FaceTalk_170728_03272_TA",
            "FaceTalk_170904_00128_TA",
            "FaceTalk_170725_00137_TA",
            "FaceTalk_170915_00223_TA",
            "FaceTalk_170811_03274_TA",
            "FaceTalk_170913_03279_TA",
            "FaceTalk_170904_03276_TA",
            "FaceTalk_170912_03278_TA",
        ),
    ),
}


class HMMRSynthesis(nn.Module):
    def __init__(self, spec: DatasetSpec):
        super().__init__()
        self.rvq_1 = ParallelResidualVectorQuantizer(
            n_embed=spec.codebook_size,
            token_dim=128,
            num_tokens=4,
            num_quantizers=spec.codebook_depth,
        )
        self.latent_proj = nn.Linear(2 * LATENT_DIM, LATENT_DIM, bias=False)
        self.full_decoder = Decoder(LATENT_DIM, spec.vertex_dim)

    def forward(self, mouth, rest_query, template):
        mouth_bct = mouth.permute(0, 2, 1).contiguous()
        rest_bct = self.rvq_1(rest_query.permute(0, 2, 1).contiguous())
        joint = torch.cat([mouth_bct, rest_bct], dim=1)
        combined = self.latent_proj(joint.permute(0, 2, 1)).permute(0, 2, 1)
        return self.full_decoder(combined) + template.unsqueeze(1)


class HeteroTalk(nn.Module):
    """Full-waveform, autoregressive inference with deterministic rest-code lookup."""

    def __init__(self, spec: DatasetSpec, audio_config: Wav2Vec2Config):
        super().__init__()
        self.spec = spec
        self.audio_encoder = Wav2Vec2Model(audio_config)
        self.audio_feature_map = nn.Linear(audio_config.hidden_size, FEATURE_DIM)
        self.vertice_map = nn.Linear(spec.vertex_dim, FEATURE_DIM)
        self.PPE = PeriodicPositionalEncoding(FEATURE_DIM, period=spec.fps)
        layer = nn.TransformerDecoderLayer(
            d_model=FEATURE_DIM, nhead=ATTENTION_HEADS,
            dim_feedforward=2 * FEATURE_DIM, batch_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(layer, num_layers=12)
        self.learnable_style_emb = nn.Embedding(len(spec.subjects), FEATURE_DIM)
        self._head_0 = nn.Linear(FEATURE_DIM, LATENT_DIM, bias=False)
        self._head_1 = nn.Linear(FEATURE_DIM, LATENT_DIM, bias=False)
        self.unified_ae = HMMRSynthesis(spec)
        self.register_buffer(
            "biased_mask",
            init_biased_mask(ATTENTION_HEADS, MAX_FRAMES, spec.fps),
            persistent=False,
        )

    def _audio_features(self, audio):
        # Align convolutional features before the XLSR Transformer. This matches
        # the backbone used in the BIWI and VOCASET checkpoints.
        hidden = self.audio_encoder.feature_extractor(audio).transpose(1, 2)
        if self.spec.model_name == "BIWI":
            hidden = hidden[:, : hidden.shape[1] - hidden.shape[1] % 2]
        else:
            frames = int(hidden.shape[1] / 50.0 * 30)
            hidden = F.interpolate(
                hidden.transpose(1, 2), size=frames, align_corners=True, mode="linear",
            ).transpose(1, 2)
        hidden, _ = self.audio_encoder.feature_projection(hidden)
        encoded = self.audio_encoder.encoder(
            hidden, output_attentions=True, output_hidden_states=False, return_dict=True,
        ).last_hidden_state
        return self.audio_feature_map(encoded)

    @torch.inference_mode()
    def predict(self, audio, template, condition):
        feature_frames = int(self.audio_encoder._get_feat_extract_output_lengths(audio.shape[-1]))
        frames = feature_frames // 2 if self.spec.model_name == "BIWI" else int(feature_frames / 50.0 * 30)
        if not 1 <= frames <= MAX_FRAMES:
            raise ValueError(f"Audio yields {frames} mesh frames. Use an input producing 1–{MAX_FRAMES} frames.")

        audio_features = self._audio_features(audio)
        subject = torch.tensor([self.spec.subjects.index(condition)], device=audio.device)
        style = self.learnable_style_emb(subject).unsqueeze(1)
        motion = style
        alignment = enc_dec_mask(
            audio.device, self.spec.model_name, frames, audio_features.shape[1],
            biwi_audio_pad=self.spec.audio_pad,
        )
        for count in range(1, frames + 1):
            features = self.transformer_decoder(
                self.PPE(motion),
                audio_features,
                tgt_mask=self.biased_mask[:, :count, :count],
                memory_mask=alignment[:count],
            )
            vertices = self.unified_ae(self._head_0(features), self._head_1(features), template)
            if count < frames:
                motion = torch.cat((motion, self.vertice_map(vertices[:, -1:, :]) + style), dim=1)
        return vertices


def load_model(checkpoint: Path, dataset: str, audio_backbone: str, device: torch.device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict) or payload.get("format") != "heterotalk_inference_v1":
        raise ValueError("Expected a portable HeteroTalk inference checkpoint.")
    if payload.get("dataset") != dataset:
        raise ValueError(f"Checkpoint dataset {payload.get('dataset')!r} does not match {dataset!r}.")
    revision = AUDIO_REVISION if audio_backbone == AUDIO_BACKBONE else None
    audio_config = Wav2Vec2Config.from_pretrained(audio_backbone, revision=revision)
    audio_config._attn_implementation = "eager"
    model = HeteroTalk(DATASETS[dataset], audio_config)
    model.load_state_dict(payload["state_dict"], strict=True, assign=True)
    return model.to(device).eval()
