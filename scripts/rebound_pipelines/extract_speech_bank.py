#!/usr/bin/env python
"""Build the AV-HuBERT speech bank that ReBound reads but never writes.

ReBound's ``data.py`` / ``media.py`` / ``crossmodal.py`` all load

    <bank>/<clip-key>/features.npz
        audio_features  (T, D)   25 Hz
        video_features  (T, D)   25 Hz

and nothing in that repository produces it; the files were made on another
machine by a script that was never committed. This is that step, rebuilt.

Preprocessing follows the lip-reading convention the checkpoint ships assets
for: dlib's 68-point predictor, a similarity warp onto ``20words_mean_face.npy``
estimated from the five stable points (nose bridge and the four eye corners),
then a 96x96 crop centred on the mouth landmarks. Using the shipped predictor
and mean face matters -- a crop with different geometry puts the video stream
off the distribution the encoder was trained on.

Per-modality features come from two encoder passes with the other stream's
projection zeroed. AV-HuBERT trains with modality dropout, so a single-stream
pass is a supported input rather than an abuse of the model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/girish/Girish/DDL")

STABLE = [33, 36, 39, 42, 45]      # nose bridge + outer/inner eye corners
MOUTH = slice(48, 68)
STD_SIZE = (256, 256)
CROP = 96
FPS, SR = 25.0, 16000


def decode(path: str):
    """-> (frames uint8 (T,H,W,3) RGB, wav float32 mono 16 kHz)."""
    import av
    with av.open(path) as c:
        c.streams.video[0].thread_type = "AUTO"
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    vid = np.stack(frames) if frames else np.zeros((0, 2, 2, 3), np.uint8)
    with av.open(path) as c:
        if not c.streams.audio:
            raise RuntimeError("no audio stream")
        res = av.AudioResampler(format="fltp", layout="mono", rate=SR)
        chunks = []
        for fr in c.decode(audio=0):
            chunks.extend(o.to_ndarray().reshape(-1) for o in res.resample(fr))
        chunks.extend(o.to_ndarray().reshape(-1) for o in res.resample(None))
    wav = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)
    return vid, wav


class Cropper:
    """dlib landmarks -> mean-face-aligned 96x96 mouth crops."""

    def __init__(self, root: Path):
        import dlib
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(str(root / "shape_predictor_68_face_landmarks.dat"))
        mean = np.load(root / "20words_mean_face.npy").astype(np.float64)
        # the shipped mean face is in a 256x256 frame already
        self.mean = mean

    def landmarks(self, gray):
        import numpy as np
        boxes = self.detector(gray, 0)
        if not boxes:
            return None
        box = max(boxes, key=lambda b: b.width() * b.height())
        shape = self.predictor(gray, box)
        return np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)], np.float64)

    def crops(self, frames):
        """-> (T,96,96) float32 in [0,1], or None if no face was ever found."""
        import cv2
        out, last = [], None
        for f in frames:
            gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
            pts = self.landmarks(gray)
            if pts is None:
                pts = last                      # hold the previous frame's geometry
            else:
                last = pts
            if pts is None:
                out.append(None)
                continue
            m, _ = cv2.estimateAffinePartial2D(
                pts[STABLE].astype(np.float32), self.mean[STABLE].astype(np.float32),
                method=cv2.LMEDS)
            if m is None:
                out.append(None)
                continue
            warped = cv2.warpAffine(gray, m, STD_SIZE, flags=cv2.INTER_LINEAR)
            wpts = (m[:, :2] @ pts.T).T + m[:, 2]
            cx, cy = wpts[MOUTH].mean(0)
            x0, y0 = int(round(cx - CROP / 2)), int(round(cy - CROP / 2))
            x0 = max(0, min(STD_SIZE[0] - CROP, x0))
            y0 = max(0, min(STD_SIZE[1] - CROP, y0))
            out.append(warped[y0:y0 + CROP, x0:x0 + CROP])
        if all(o is None for o in out):
            return None
        fill = next(o for o in out if o is not None)
        arr = np.stack([fill if o is None else o for o in out]).astype(np.float32) / 255.0
        return arr


def fbank104(wav: np.ndarray, n_frames: int) -> np.ndarray:
    """26 log-fbank at 100 Hz, stacked x4 -> (n_frames, 104) at 25 Hz."""
    from python_speech_features import logfbank
    feat = logfbank(wav, samplerate=SR, nfilt=26, winlen=0.025, winstep=0.01)
    need = n_frames * 4
    if len(feat) < need:
        feat = np.pad(feat, ((0, need - len(feat)), (0, 0)), mode="edge")
    return feat[:need].reshape(n_frames, 104).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--metadata", default="metadata.min.json")
    ap.add_argument("--subset", required=True, help="json list of relative clip paths")
    ap.add_argument("--out", required=True)
    ap.add_argument("--assets", default="/home/girish/Girish/DDL/avhubert")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    files = json.loads(Path(args.subset).read_text())[args.rank::args.world]
    out.mkdir(parents=True, exist_ok=True)

    from avhubert_encoder import load_encoder
    enc = load_encoder(args.assets, device="cuda")
    cropper = Cropper(Path(args.assets))

    done = skipped = failed = 0
    import time
    t0 = time.time()
    for i, rel in enumerate(files):
        dst = out / Path(rel).with_suffix("") / "features.npz"
        if dst.exists():
            skipped += 1
            continue
        try:
            vid, wav = decode(str(root / rel))
            crops = cropper.crops(vid)
            if crops is None or len(crops) < 2:
                failed += 1
                continue
            n = len(crops)
            audio = fbank104(wav, n)
            a = torch.from_numpy(audio)[None].cuda()
            f = torch.from_numpy(crops)[None, None].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                af = enc(a, f, modality="audio").float().cpu().numpy()[0]
                vf = enc(a, f, modality="video").float().cpu().numpy()[0]
            dst.parent.mkdir(parents=True, exist_ok=True)
            # np.savez appends '.npz' to any name lacking it, so the temp file
            # is written through a handle and keeps the name it is given.
            tmp = dst.with_name("features.npz.tmp")
            with open(tmp, "wb") as fh:
                np.savez(fh, audio_features=af.astype(np.float16),
                         video_features=vf.astype(np.float16))
            tmp.replace(dst)
            done += 1
        except Exception as exc:
            failed += 1
            if failed <= 5:
                print(f"[rank{args.rank}] FAIL {rel}: {type(exc).__name__}: {exc}", flush=True)
        if (i + 1) % 200 == 0:
            el = time.time() - t0
            rate = max(done, 1) / el
            print(f"[rank{args.rank}] {i+1}/{len(files)}  done {done} skip {skipped} "
                  f"fail {failed}  {rate:.2f} clip/s  eta {(len(files)-i-1)/rate/60:.0f} min",
                  flush=True)
    print(f"[rank{args.rank}] DONE done={done} skipped={skipped} failed={failed} "
          f"in {(time.time()-t0)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
