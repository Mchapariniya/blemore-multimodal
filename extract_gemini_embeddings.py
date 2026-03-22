#!/usr/bin/env python3
"""
Extract Gemini Embedding 2.0 vectors from BLEMORE video clips (first ~2 seconds).

The FG 2026 paper uses the first ~2 seconds to match API constraints while still
obtaining strong presence accuracy (see paper Table I).

Prerequisites
-------------
  pip install google-genai tqdm pandas

  export GEMINI_API_KEY="your-key"   # https://aistudio.google.com/apikey

Official multimodal embedding usage (see Google AI embeddings docs):
  model: gemini-embedding-2-preview
  contents: types.Part.from_bytes(data=..., mime_type='video/mp4')

Usage
-----
  python extract_gemini_embeddings.py \\
      --video_dir /path/to/BlEmoRe/train_videos \\
      --metadata_csv /path/to/train_metadata.csv \\
      --output_dir /path/to/gemini_emb_train \\
      --max_seconds 2.0 \\
      --resume

Output: one float32 .npy per video stem, shape (D,) (typically 3072 dimensions).
Train a small MLP with soft-label KL loss (same protocol as other encoders; see README).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from tqdm import tqdm

try:
    from google import genai
    from google.genai import types
except ImportError as e:
    raise SystemExit(
        "Install: pip install google-genai\n" f"Import error: {e}"
    ) from e


def _trim_video_ffmpeg(src: Path, dst: Path, max_seconds: float) -> None:
    cmd = [
        "ffmpeg", "-y", "-i", str(src),
        "-t", str(max_seconds),
        "-c", "copy",
        str(dst),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _mime_for_path(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".mp4":
        return "video/mp4"
    if ext in (".mov", ".MOV"):
        return "video/quicktime"
    return "video/mp4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--metadata_csv", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_seconds", type=float, default=2.0)
    ap.add_argument(
        "--model",
        default="gemini-embedding-2-preview",
        help="Gemini embedding model id (see https://ai.google.dev/gemini-api/docs/embeddings)",
    )
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY or GOOGLE_API_KEY.")

    import pandas as pd

    df = pd.read_csv(args.metadata_csv)
    stems = df["filename"].astype(str).str.strip().str.replace(r"\.[^.]+$", "", regex=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_root = Path(args.video_dir)

    client = genai.Client(api_key=api_key)

    for stem in tqdm(stems.tolist(), desc="Gemini embeddings"):
        dst = out_dir / f"{stem}.npy"
        if args.resume and dst.exists() and dst.stat().st_size > 0:
            continue

        vid = None
        for ext in (".mov", ".mp4", ".MOV", ".MP4"):
            p = video_root / f"{stem}{ext}"
            if p.is_file():
                vid = p
                break
        if vid is None:
            for p in video_root.rglob(stem + "*"):
                if p.suffix.lower() in (".mov", ".mp4"):
                    vid = p
                    break
        if vid is None:
            tqdm.write(f"  skip (no video): {stem}")
            continue

        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / f"{stem}_head.mp4"
            try:
                _trim_video_ffmpeg(vid, clip, args.max_seconds)
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                tqdm.write(f"  ffmpeg failed for {stem}: {e}")
                continue

            mime = _mime_for_path(clip)
            with open(clip, "rb") as f:
                video_bytes = f.read()

            result = client.models.embed_content(
                model=args.model,
                contents=[
                    types.Part.from_bytes(data=video_bytes, mime_type=mime),
                ],
            )
            vec = np.array(result.embeddings[0].values, dtype=np.float32)
            np.save(str(dst), vec)

    print(f"Done. Embeddings in {out_dir}")


if __name__ == "__main__":
    main()
