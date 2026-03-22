#!/usr/bin/env python3
"""
Stack per-video Gemini embedding .npy files into a single .npz for train_gemini_mlp
(or reuse step4_train_audio_mlp_v2.py with --model mlp_1024 and adjusted --features_npz).

Input : extract_gemini_embeddings.py output directory (one {stem}.npy per clip)
Output: NPZ with keys X (N, D), filenames (N,) ordered like train_metadata.csv
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", required=True, help="Directory of stem.npy from extract_gemini_embeddings.py")
    ap.add_argument("--metadata_csv", required=True)
    ap.add_argument("--output_npz", required=True)
    args = ap.parse_args()

    emb_dir = Path(args.emb_dir)
    df = pd.read_csv(args.metadata_csv)

    feats, names, missing = [], [], []
    for fn in tqdm(df["filename"].astype(str).str.strip(), desc="pack"):
        stem = Path(fn).stem
        p = emb_dir / f"{stem}.npy"
        if not p.exists():
            missing.append(fn)
            continue
        v = np.load(str(p)).astype(np.float32)
        if v.ndim != 1:
            raise ValueError(f"{p}: expected 1D embedding, got {v.shape}")
        feats.append(v)
        names.append(fn)

    if missing:
        print(f"WARNING: {len(missing)} missing embeddings (e.g. {missing[:3]})")

    X = np.stack(feats, axis=0)
    fn = np.array(names, dtype=object)
    np.savez(args.output_npz, X=X, filenames=fn)
    print(f"Saved {args.output_npz}  X.shape={X.shape}")


if __name__ == "__main__":
    main()
