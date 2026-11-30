"""AV-HuBERT Large encoder, loaded from safetensors without fairseq.

The published checkpoint (``nguyenvulebinh/AV-HuBERT``) stores its transformer
stack under HuggingFace's ``Wav2Vec2EncoderLayer`` names -- ``attention.q_proj``,
``feed_forward.intermediate_dense``, ``pos_conv_embed.conv`` -- so the 24-layer
trunk is loaded into a stock ``Wav2Vec2Encoder`` and only the two frontends have
to be written here.

Shapes read off the checkpoint, not assumed:

    feature_extractor_audio.proj   (1024, 104)    104 = 26 log-fbank x 4 frames
    feature_extractor_video.proj   (1024, 512)    512 = ResNet-18 pooled
    layer_norm                     (2048,)        <- concat, so 1024 + 1024
    post_extract_proj              (1024, 2048)
    encoder.layers.*               24 layers, 1024 wide, 4096 FFN, 16 heads

``layer_norm`` being 2048 wide is what proves the modality fusion is a
concatenation rather than a sum.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

AUDIO_DIM, VIDEO_DIM, WIDTH = 104, 512, 1024
AUDIO_FEAT = 104
CROP_MEAN, CROP_STD = 0.421, 0.165   # grayscale lip-crop statistics


class BasicBlock(nn.Module):
    """ResNet-18 block with PReLU, as the lip-reading frontend uses."""

    def __init__(self, cin: int, cout: int, stride: int = 1, down: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.relu1 = nn.PReLU(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.relu2 = nn.PReLU(cout)
        self.downsample = nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)
        ) if down else None

    def forward(self, x):
        residual = self.downsample(x) if self.downsample is not None else x
        y = self.relu1(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.relu2(y + residual)


class ResNetTrunk(nn.Module):
    def __init__(self):
        super().__init__()
        def stage(cin, cout, stride):
            return nn.Sequential(BasicBlock(cin, cout, stride, down=stride != 1),
                                 BasicBlock(cout, cout))
        self.layer1 = stage(64, 64, 1)
        self.layer2 = stage(64, 128, 2)
        self.layer3 = stage(128, 256, 2)
        self.layer4 = stage(256, 512, 2)

    def forward(self, x):
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return x.mean(dim=(2, 3))


class VideoFrontend(nn.Module):
    """96x96 grayscale mouth crops -> 512 per frame."""

    def __init__(self):
        super().__init__()
        self.frontend3D = nn.Sequential(
            nn.Conv3d(1, 64, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False),
            nn.BatchNorm3d(64), nn.PReLU(64),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)),
        )
        self.trunk = ResNetTrunk()

    def forward(self, frames):                     # (B, 1, T, 96, 96)
        x = self.frontend3D(frames)                # (B, 64, T, 24, 24)
        b, c, t, h, w = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        return self.trunk(x).view(b, t, VIDEO_DIM)


class AVHubertEncoder(nn.Module):
    def __init__(self, safetensors_path: str, config_path: str):
        super().__init__()
        from transformers import Wav2Vec2Config
        from transformers.models.wav2vec2.modeling_wav2vec2 import (
            Wav2Vec2EncoderStableLayerNorm,
        )

        self.video = VideoFrontend()
        self.proj_audio = nn.Linear(AUDIO_DIM, WIDTH)
        self.proj_video = nn.Linear(VIDEO_DIM, WIDTH)
        self.fuse_norm = nn.LayerNorm(WIDTH * 2)
        self.post_extract = nn.Linear(WIDTH * 2, WIDTH)
        cfg = Wav2Vec2Config(
            hidden_size=WIDTH, num_hidden_layers=24, num_attention_heads=16,
            intermediate_size=4096, hidden_act="gelu", do_stable_layer_norm=False,
            layer_norm_eps=1e-5, num_conv_pos_embeddings=128,
            num_conv_pos_embedding_groups=16, hidden_dropout=0.0,
            attention_dropout=0.0, activation_dropout=0.0, layerdrop=0.0,
        )
        # Pre-norm, not post-norm. The two HF encoders share every parameter
        # name, so both load with zero missing and zero unexpected keys and only
        # behaviour separates them: the post-norm stack returns a vector that is
        # completely input-independent here (temporal std 0.0000, cosine 1.0000
        # between unrelated inputs), while this one responds (0.0439, 0.8619).
        # The ported config.json claims do_stable_layer_norm=False; the weights
        # say otherwise.
        self.encoder = Wav2Vec2EncoderStableLayerNorm(cfg)
        self._load(safetensors_path)

    def _load(self, path: str) -> None:
        raw = load_file(path)
        p = "model.encoder."
        own: dict[str, torch.Tensor] = {}
        for k, v in raw.items():
            if not k.startswith(p):
                continue                            # decoder / lm_head: unused
            k = k[len(p):]
            if k.startswith("feature_extractor_video.resnet."):
                own["video." + k[len("feature_extractor_video.resnet."):]] = v
            elif k.startswith("feature_extractor_audio.proj."):
                own["proj_audio." + k.split(".")[-1]] = v
            elif k.startswith("feature_extractor_video.proj."):
                own["proj_video." + k.split(".")[-1]] = v
            elif k.startswith("layer_norm."):
                own["fuse_norm." + k.split(".")[-1]] = v
            elif k.startswith("post_extract_proj."):
                own["post_extract." + k.split(".")[-1]] = v
            elif k.startswith("encoder."):
                own[k] = v                          # straight into Wav2Vec2Encoder
        missing, unexpected = self.load_state_dict(own, strict=False)
        real_missing = [m for m in missing if "num_batches_tracked" not in m]
        if real_missing or unexpected:
            raise RuntimeError(
                f"state_dict mismatch\n  missing: {real_missing[:8]}\n"
                f"  unexpected: {list(unexpected)[:8]}")

    @torch.no_grad()
    def forward(self, audio: torch.Tensor, frames: torch.Tensor,
                modality: str = "both") -> torch.Tensor:
        """``audio`` (B,T,104), ``frames`` (B,1,T,96,96) -> (B,T,1024) at 25 Hz.

        ``modality`` zeroes one stream's projection. AV-HuBERT is trained with
        modality dropout, so a single-stream pass is a supported input, and it
        is how a per-modality representation is obtained from a fused encoder.
        """
        # AV-HuBERT normalizes both streams before the projections. Without
        # this the log-fbank (around -5) and the [0,1] crops are so far off
        # unit scale that the projections vanish and the transformer emits a
        # near-constant vector: every clip came back mean +0.1257 std 1.9820
        # and zeroing a whole modality moved the output by 2%.
        audio = F.layer_norm(audio, (AUDIO_FEAT,))
        frames = (frames - CROP_MEAN) / CROP_STD
        a = self.proj_audio(audio)
        v = self.proj_video(self.video(frames))
        t = min(a.shape[1], v.shape[1])
        a, v = a[:, :t], v[:, :t]
        if modality == "audio":
            v = torch.zeros_like(v)
        elif modality == "video":
            a = torch.zeros_like(a)
        x = self.post_extract(self.fuse_norm(torch.cat([a, v], dim=-1)))
        return self.encoder(x).last_hidden_state


def load_encoder(root: str = "/home/girish/Girish/DDL/avhubert", device: str = "cuda"):
    enc = AVHubertEncoder(f"{root}/model.safetensors", f"{root}/config.json")
    enc = enc.to(device).eval()
    for q in enc.parameters():
        q.requires_grad_(False)
    return enc
