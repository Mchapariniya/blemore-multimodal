# """
# step3_aggregate_features.py
# ============================
# Aggregate per-video (T, 1024) Wav2Vec2 features into a fixed-size
# (7 × 1024 = 7168,) vector and pack everything into one .npz file.

# The 7 statistics (mean, std, p10, p25, p50, p75, p90) are exactly
# what the official BlEmoRe timeseries2aggregate.py computes for
# HuBERT and WavLM, so our output is directly comparable.

# Output .npz structure:
#     X         : np.ndarray (N, 7168)  float32
#     filenames : np.ndarray (N,)       str

# Usage:
#     python step3_aggregate_features.py \
#         --features_dir /path/to/wav2vec2_features \
#         --output_npz   /path/to/audio_static/wav2vec2_static_features.npz \
#         --metadata_csv /path/to/train_metadata.csv   # used for order/completeness check

# Expected runtime: < 2 minutes for 2456 files on CPU.
# """

# import os
# import argparse
# import numpy as np
# import pandas as pd
# from pathlib import Path
# from tqdm import tqdm


# STATS = ["mean", "std", "p10", "p25", "p50", "p75", "p90"]  # 7 statistics
# FEATURE_DIM = 1024   # Wav2Vec2-large output dim
# AGG_DIM = len(STATS) * FEATURE_DIM   # 7168


# def aggregate_single(npy_path: str) -> np.ndarray:
#     """
#     Load (T, 1024) float16, compute 7 statistics across T, return (7168,) float32.
#     """
#     x = np.load(npy_path).astype(np.float32)   # (T, 1024)

#     if x.ndim != 2 or x.shape[1] != FEATURE_DIM:
#         raise ValueError(f"Unexpected shape {x.shape}, expected (T, {FEATURE_DIM})")
#     if x.shape[0] == 0:
#         raise ValueError("Feature array has 0 time frames")

#     agg = np.concatenate([
#         x.mean(axis=0),                          # (1024,)
#         x.std(axis=0),                           # (1024,)
#         np.percentile(x, 10, axis=0),            # (1024,)
#         np.percentile(x, 25, axis=0),            # (1024,)
#         np.percentile(x, 50, axis=0),            # (1024,) median
#         np.percentile(x, 75, axis=0),            # (1024,)
#         np.percentile(x, 90, axis=0),            # (1024,)
#     ])   # (7168,)

#     return agg.astype(np.float32)


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--features_dir", required=True,
#                     help="Directory containing per-video .npy files from step2")
#     ap.add_argument("--output_npz",   required=True,
#                     help="Output .npz path, e.g. audio_static/wav2vec2_static_features.npz")
#     ap.add_argument("--metadata_csv", default=None,
#                     help="train_metadata.csv — used to verify coverage and sort filenames")
#     args = ap.parse_args()

#     feat_dir = Path(args.features_dir)
#     out_path = Path(args.output_npz)
#     out_path.parent.mkdir(parents=True, exist_ok=True)

#     # ── Determine processing order ────────────────────────────────────────────
#     # If metadata provided, use its filename list (ensures consistent ordering)
#     # and warns about any gaps.
#     if args.metadata_csv:
#         df = pd.read_csv(args.metadata_csv)
#         ordered_stems = df["filename"].str.strip().tolist()
#         all_stems = ordered_stems
#         print(f"Using metadata CSV order: {len(all_stems)} filenames")
#     else:
#         all_stems = sorted([p.stem for p in feat_dir.glob("*.npy")])
#         print(f"No metadata CSV — using alphabetical order: {len(all_stems)} filenames")

#     # ── Aggregate ─────────────────────────────────────────────────────────────
#     features, filenames, missing = [], [], []

#     for stem in tqdm(all_stems, desc="Aggregating"):
#         npy_path = feat_dir / f"{stem}.npy"
#         if not npy_path.exists():
#             missing.append(stem)
#             continue
#         try:
#             agg = aggregate_single(str(npy_path))
#             features.append(agg)
#             filenames.append(stem)
#         except Exception as e:
#             print(f"  WARNING: {stem} — {e}")
#             missing.append(stem)

#     # ── Save ──────────────────────────────────────────────────────────────────
#     X = np.stack(features, axis=0)          # (N, 7168)
#     filenames_arr = np.array(filenames)      # (N,)

#     np.savez(str(out_path), X=X, filenames=filenames_arr)

#     # ── Report ────────────────────────────────────────────────────────────────
#     print(f"\n{'='*50}")
#     print(f"Saved: {out_path}")
#     print(f"  X shape    : {X.shape}   (N × {AGG_DIM})")
#     print(f"  dtype      : {X.dtype}")
#     print(f"  Filenames  : {len(filenames)}")
#     if missing:
#         print(f"\n  WARNING: {len(missing)} missing files:")
#         for m in missing[:10]:
#             print(f"    {m}")
#         if len(missing) > 10:
#             print(f"    ... and {len(missing)-10} more")
#     else:
#         print(f"  Coverage   : 100% ({len(filenames)}/{len(all_stems)})")

#     # Sanity check: verify range
#     print(f"\n  Feature stats (global):")
#     print(f"    min={X.min():.4f}  max={X.max():.4f}  "
#           f"mean={X.mean():.4f}  std={X.std():.4f}")

#     print(f"\nNext step: python step4_train_audio_mlp.py ...")


# if __name__ == "__main__":
#     main()
"""
step3_aggregate_features_v2.py
================================
Improved aggregation: splits each video's (T, 1024) into temporal
segments and aggregates each segment independently.

Why segments help:
    Mean/std/percentiles across ALL frames discard WHEN in time an
    emotion occurs. Splitting into thirds captures:
      - Early segment: onset, first impression
      - Mid segment:   peak expression
      - Late segment:  decay, fade-out
    This is especially important for SALIENCE: a 30/70 blend often
    shows the weaker emotion early and stronger emotion at peak —
    temporal segments can detect this difference.

Output options (controlled by --n_segments):
    n_segments=1: 7 stats × 1024 =  7168  (same as v1, baseline)
    n_segments=3: 7 stats × 1024 × 3 = 21504  ← recommended
    n_segments=5: 7 stats × 1024 × 5 = 35840

.npz structure:
    X         : (N, D)  float32  where D = n_segments × 7 × 1024
    filenames : (N,)    str

Usage:
    python step3_aggregate_features_v2.py \
        --features_dir BlEmoRe/wav2vec2_features \
        --output_npz   BlEmoRe/audio_static/wav2vec2_3seg_features.npz \
        --metadata_csv BlEmoRe/train_metadata.csv \
        --n_segments   3

Then update step4 to point at the new .npz:
    python step4_train_audio_mlp_v2.py \
        --features_npz BlEmoRe/audio_static/wav2vec2_3seg_features.npz \
        ...
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

FEATURE_DIM = 1024
STATS       = ['mean', 'std', 'p10', 'p25', 'p50', 'p75', 'p90']  # 7
N_STATS     = len(STATS)


def aggregate_segment(x: np.ndarray) -> np.ndarray:
    """
    Aggregate a (T, 1024) segment into (7*1024,) = (7168,) float32.
    Uses the same 7 statistics as the official BlEmoRe pipeline.
    """
    if x.shape[0] == 0:
        return np.zeros(N_STATS * FEATURE_DIM, dtype=np.float32)
    return np.concatenate([
        x.mean(axis=0),
        x.std(axis=0),
        np.percentile(x, 10, axis=0),
        np.percentile(x, 25, axis=0),
        np.percentile(x, 50, axis=0),
        np.percentile(x, 75, axis=0),
        np.percentile(x, 90, axis=0),
    ]).astype(np.float32)


def aggregate_with_segments(npy_path: str, n_segments: int) -> np.ndarray:
    """
    Load (T, 1024) float16, split into n_segments equal-length chunks,
    aggregate each, concatenate → (n_segments * 7 * 1024,) float32.

    If T < n_segments, all segments get the full sequence (graceful fallback).
    """
    x = np.load(npy_path).astype(np.float32)   # (T, 1024)

    if x.ndim != 2 or x.shape[1] != FEATURE_DIM:
        raise ValueError(f"Unexpected shape {x.shape}")

    T = x.shape[0]

    if T < n_segments:
        # Very short clip — replicate stats for all segments
        seg_agg = aggregate_segment(x)
        return np.tile(seg_agg, n_segments)

    # Split into n_segments (may have slightly unequal lengths at boundaries)
    boundaries = np.linspace(0, T, n_segments + 1, dtype=int)
    segments   = [x[boundaries[i]: boundaries[i+1]] for i in range(n_segments)]

    return np.concatenate([aggregate_segment(seg) for seg in segments])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features_dir', required=True,
                    help='Directory containing per-video .npy files from step2')
    ap.add_argument('--output_npz',   required=True,
                    help='Output .npz path')
    ap.add_argument('--metadata_csv', default=None,
                    help='train_metadata.csv — for ordering and coverage check')
    ap.add_argument('--n_segments',   type=int, default=3,
                    help='Number of temporal segments (1=same as v1, 3=recommended)')
    args = ap.parse_args()

    feat_dir = Path(args.features_dir)
    out_path = Path(args.output_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    agg_dim = args.n_segments * N_STATS * FEATURE_DIM
    print(f'n_segments  = {args.n_segments}')
    print(f'Output dim  = {args.n_segments} × {N_STATS} stats × {FEATURE_DIM} = {agg_dim}')

    # Determine processing order
    if args.metadata_csv:
        df        = pd.read_csv(args.metadata_csv)
        all_stems = df['filename'].str.strip().tolist()
        print(f'Using metadata CSV order: {len(all_stems)} filenames')
    else:
        all_stems = sorted(p.stem for p in feat_dir.glob('*.npy'))
        print(f'Alphabetical order: {len(all_stems)} filenames')

    features, filenames, missing = [], [], []

    for stem in tqdm(all_stems, desc='Aggregating with segments'):
        npy_path = feat_dir / f'{stem}.npy'
        if not npy_path.exists():
            missing.append(stem)
            continue
        try:
            agg = aggregate_with_segments(str(npy_path), args.n_segments)
            assert agg.shape == (agg_dim,), f"Expected ({agg_dim},) got {agg.shape}"
            features.append(agg)
            filenames.append(stem)
        except Exception as e:
            print(f'  WARNING: {stem} — {e}')
            missing.append(stem)

    X            = np.stack(features, axis=0)
    filenames_arr = np.array(filenames)

    np.savez(str(out_path), X=X, filenames=filenames_arr)

    print(f'\n{"="*50}')
    print(f'Saved: {out_path}')
    print(f'  X shape    : {X.shape}')
    print(f'  dtype      : {X.dtype}')
    print(f'  Coverage   : {len(filenames)}/{len(all_stems)}')
    if missing:
        print(f'  Missing    : {len(missing)} files')
        for m in missing[:5]:
            print(f'    {m}')
    print(f'\n  Feature stats: min={X.min():.3f}  max={X.max():.3f}  '
          f'mean={X.mean():.4f}  std={X.std():.4f}')

    print(f'\nNext: python step4_train_audio_mlp_v2.py --features_npz {out_path} ...')


if __name__ == '__main__':
    main()