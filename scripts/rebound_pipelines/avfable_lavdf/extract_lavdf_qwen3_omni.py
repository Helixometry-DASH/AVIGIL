#!/usr/bin/env python
import argparse
import json
import math
import os
import sys
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as m
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeVisionEncoderConfig,
    Qwen3OmniMoeAudioEncoderConfig,
)

ENC_DIR = Path("/media/NAS/DATASET/inzi15_features_cache/qwen3_omni_encoders")
BIN_SEC = 0.25
SAMPLE_FPS = 8.0      # 2 frames per 0.25s bin (temporal_patch_size=2 -> 1 temporal token per 0.25s)
IMG_SIZE = 128        # 128/16=8 -> spatial_merge_size=2 -> 4x4=16 spatial cells
SR = 16000
N_FFT = 400
HOP = 160
N_MELS = 128

def make_mel_filterbank(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=0.0, fmax=8000.0):
    import librosa
    fb = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
    return torch.from_numpy(fb).float()

def load_video_and_audio(path: str, duration: float):
    n_bins = max(2, int(round(duration / BIN_SEC)))
    target_frames = n_bins * 2  # 8 fps -> 2 frames per 0.25s bin

    with av.open(path) as c:
        stream = c.streams.video[0]
        stream.thread_type = "AUTO"
        raw_frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    if len(raw_frames) == 0:
        vid_t = torch.zeros((target_frames, 3, IMG_SIZE, IMG_SIZE), dtype=torch.float32)
    else:
        idxs = np.linspace(0, len(raw_frames) - 1, target_frames).round().astype(int)
        sel = np.stack([raw_frames[i] for i in idxs], axis=0)  # (T, H, W, 3)
        vid_t = torch.from_numpy(sel).permute(0, 3, 1, 2).float() / 255.0
        vid_t = F.interpolate(vid_t, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    vid_t = (vid_t - 0.5) / 0.5  # [-1, 1] normalization matching Qwen3-Omni

    with av.open(path) as c:
        if c.streams.audio:
            res = av.AudioResampler(format="fltp", layout="mono", rate=SR)
            chunks = []
            for fr in c.decode(audio=0):
                chunks.extend(o.to_ndarray().reshape(-1) for o in res.resample(fr))
            chunks.extend(o.to_ndarray().reshape(-1) for o in res.resample(None))
            wav = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(int(n_bins * BIN_SEC * SR), np.float32)
        else:
            wav = np.zeros(int(n_bins * BIN_SEC * SR), np.float32)

    need_samples = int(round(n_bins * BIN_SEC * SR))
    if len(wav) < need_samples:
        wav = np.pad(wav, (0, need_samples - len(wav)))
    else:
        wav = wav[:need_samples]
    return n_bins, vid_t, torch.from_numpy(wav)

def patchify_video(vid_t: torch.Tensor, n_bins: int):
    # vid_t: (2*n_bins, 3, 128, 128), patch=16, temporal_patch=2
    # Reshape to match Qwen3-Omni ViT patch_embed: (n_bins, 2, 3, 8, 16, 8, 16) -> (n_bins*64, 3*2*16*16)
    T = 2 * n_bins
    C, H, W = 3, IMG_SIZE, IMG_SIZE
    x = vid_t.view(n_bins, 2, C, H // 16, 16, W // 16, 16)
    # Qwen ViT PatchEmbed expects (N_patches, C * t_p * p_h * p_w)
    # Note: spatial_merge_size=2 groups 2x2 blocks, so order (n_bins, H//32, W//32, 2, 2, C, 2, 16, 16)
    x = x.view(n_bins, 2, C, H // 32, 2, 16, W // 32, 2, 16)
    x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous()
    patches = x.view(n_bins * 64, C * 2 * 16 * 16)
    grid_thw = torch.tensor([[n_bins, H // 16, W // 16]], dtype=torch.long)
    return patches, grid_thw

def compute_mel(wav: torch.Tensor, mel_fb: torch.Tensor):
    win = torch.hann_window(N_FFT)
    stft = torch.stft(wav, n_fft=N_FFT, hop_length=HOP, window=win, return_complex=True)
    mags = stft.abs().pow(2.0)[:, :-1]
    mel = torch.matmul(mel_fb, mags)
    log_mel = torch.clamp(mel, min=1e-10).log10()
    log_mel = torch.maximum(log_mel, log_mel.max() - 8.0)
    log_mel = (log_mel + 4.0) / 4.0
    return log_mel  # (128, T_mel)

def bin_pool_1d(x: torch.Tensor, n_bins: int) -> torch.Tensor:
    # x: (T_seq, D) -> (n_bins, D) via adaptive_avg_pool1d
    return F.adaptive_avg_pool1d(x.transpose(0, 1).unsqueeze(0).float(), n_bins).squeeze(0).transpose(0, 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    args = ap.parse_args()

    manifest_dir = Path("/media/NAS/DATASET/inzi15_features_cache/AV_FABLE_LAVDF/manifests")
    feat_root = Path("/media/NAS/DATASET/inzi15_features_cache/AV_FABLE_LAVDF/features")
    feat_root.mkdir(parents=True, exist_ok=True)

    items = []
    for sp in ("train", "validation", "test"):
        p = manifest_dir / f"{sp}.jsonl"
        if p.exists():
            with p.open() as f:
                for line in f:
                    if line.strip():
                        items.append(json.loads(line))
    # Deduplicate by feature_key
    seen = set()
    uniq = []
    for it in items:
        if it["feature_key"] not in seen:
            seen.add(it["feature_key"])
            uniq.append(it)
    shard = uniq[args.rank::args.world]
    print(f"[rank {args.rank}/{args.world}] Total unique clips: {len(uniq):,}, assigned: {len(shard):,}")

    cfg = json.loads((ENC_DIR / "config.json").read_text())["thinker_config"]
    v_enc = m.Qwen3OmniMoeVisionEncoder(Qwen3OmniMoeVisionEncoderConfig(**cfg["vision_config"])).to(torch.bfloat16)
    a_enc = m.Qwen3OmniMoeAudioEncoder(Qwen3OmniMoeAudioEncoderConfig(**cfg["audio_config"])).to(torch.bfloat16)

    v_sd, a_sd = {}, {}
    with safe_open(ENC_DIR / "model-00001-of-00015.safetensors", framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("thinker.visual."):
                v_sd[k[len("thinker.visual."):]] = f.get_tensor(k)
            elif k.startswith("thinker.audio_tower."):
                a_sd[k[len("thinker.audio_tower."):]] = f.get_tensor(k)
    v_enc.load_state_dict(v_sd, strict=True)
    a_enc.load_state_dict(a_sd, strict=True)
    v_enc = v_enc.cuda().eval()
    a_enc = a_enc.cuda().eval()

    mel_fb = make_mel_filterbank()

    a_hook_buf = {}
    def a_hook(mod, inp, out):
        a_hook_buf["lay16"] = (out[0] if isinstance(out, tuple) else out).detach()
    a_enc.layers[16].register_forward_hook(a_hook)

    done = skip = fail = 0
    for idx, it in enumerate(shard, 1):
        out_path = feat_root / f"{it['feature_key']}.npz"
        if out_path.exists() and out_path.stat().st_size > 0:
            skip += 1
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            n_bins, vid_t, wav = load_video_and_audio(it["media_path"], it["duration"])
            patches, grid_thw = patchify_video(vid_t, n_bins)
            mel = compute_mel(wav, mel_fb)
            flens = torch.tensor([mel.shape[1]], dtype=torch.long, device="cuda")

            with torch.no_grad():
                v_out = v_enc(patches.cuda().to(torch.bfloat16), grid_thw.cuda())
                # v_out.last_hidden_state: (n_bins*64, 1152) -> 4x4=16 spatial cells via mean over 2x2 merge groups
                v_det = v_out.last_hidden_state.view(n_bins, 16, 4, 1152).mean(dim=2).float().cpu().numpy().astype(np.float16)
                v_sem = v_out.pooler_output.view(n_bins, 16, 2048).mean(dim=1).float().cpu().numpy().astype(np.float16)

                a_out = a_enc(mel.cuda().to(torch.bfloat16), flens)
                a_det = bin_pool_1d(a_hook_buf["lay16"], n_bins).cpu().numpy().astype(np.float16)
                a_sem = bin_pool_1d(a_out.last_hidden_state, n_bins).cpu().numpy().astype(np.float16)

            tmp = out_path.with_suffix(".tmp.npz")
            np.savez(tmp, v_detail=v_det, v_sem=v_sem, a_detail=a_det, a_sem=a_sem)
            tmp.replace(out_path)
            done += 1
        except Exception as exc:
            fail += 1
            if fail <= 10:
                print(f"[rank {args.rank}] ERR on {it['sample_id']}: {exc}", flush=True)
        if idx % 200 == 0 or idx == len(shard):
            print(f"[rank {args.rank}] {idx}/{len(shard)} done={done} skip={skip} fail={fail}", flush=True)

if __name__ == "__main__":
    main()
