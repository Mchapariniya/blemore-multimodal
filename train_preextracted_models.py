#!/usr/bin/env python3
"""
train_preextracted_models.py
============================
Train MLP classifiers on ALL pre-extracted features from the BlEmoRe competition
and save softmax probability files for use in ensemble_fusion.py.

Supported file formats — confirmed from competition data:
─────────────────────────────────────────────────────────────────────────────
  .npy  →  HiCMAE, ImageBind, WavLM_large, HuBERT_large, VideoMAEv2, DINOv2
  .pt   →  DINOv3, CLIP, VideoSwinTransformer  (PyTorch tensors)
  .csv  →  OpenFace_2, OpenFace_3              (OpenFace 2.0 output CSV)
─────────────────────────────────────────────────────────────────────────────

OpenFace CSV columns (standard OpenFace 2.0 output):
  frame, timestamp, confidence, success,          ← dropped (metadata)
  gaze_0_x ... gaze_1_z,                          ← kept as features
  pose_Tx ... pose_Rz,                             ← kept as features
  x_0 ... x_67, y_0 ... y_67,                     ← 2D landmarks, kept
  X_0 ... X_67, Y_0 ... Y_67, Z_0 ... Z_67,      ← 3D landmarks, kept
  p_0 ... p_n,                                     ← PDM params, kept
  AU01_r ... AU28_c                                ← action units, kept

  Rows where success==0 are dropped before aggregation.
  Any zero-variance columns are dropped.
  Remaining (T_valid, D) → aggregate_temporal → D×7.

Temporal aggregation for all 2D/3D features (T, D):
  output = concat[mean, std, p10, p25, p50, p75, p90]  →  D×7
  This is IDENTICAL for train and test regardless of clip length T.

Usage:
    python train_preextracted_models.py \\
        --train_feat_dir  BlEmoRe/pre_extracted_train_data \\
        --test_feat_dir   BlEmoRe/pre_extracted_test_data \\
        --metadata_csv    BlEmoRe/train_metadata.csv \\
        --encoders        HiCMAE ImageBind WavLM_large HuBERT_large \\
                          VideoMAEv2 VideoSwinTransformer CLIP \\
                          DINOv2 DINOv3 OpenFace_2 OpenFace_3 \\
        --output_dir      results/preextracted_probs \\
        --epochs          300 \\
        --hidden          512 \\
        --lr              5e-4 \\
        --dropout         0.3 \\
        --device          cuda:0
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

# ── BlEmoRe constants ─────────────────────────────────────────────────────────
EMOTIONS       = ['ang', 'disg', 'fea', 'hap', 'sad', 'neu']
EMOTION_TO_IDX = {e: i for i, e in enumerate(EMOTIONS)}
NUM_CLASSES    = 6

# ── File format per encoder ───────────────────────────────────────────────────
ENCODER_FORMAT = {
    # .npy encoders
    'HiCMAE':               'npy',
    'ImageBind':            'npy',
    'WavLM_large':          'npy',
    'HuBERT_large':         'npy',
    'VideoMAEv2':           'npy',
    'VideoMAE2':            'npy',   # alias
    'DINOv2':               'npy',
    # .pt encoders
    'DINOv3':               'pt',
    'CLIP':                 'pt',
    'VideoSwinTransformer': 'pt',
    'VideoSwin':            'pt',
    # .csv encoders (OpenFace 2.0 per-frame output)
    'OpenFace_2':           'csv',
    'OpenFace-2':           'csv',   # alias with dash
    'OpenFace_3':           'csv',
    'OpenFace-3':           'csv',   # alias with dash
}

# ── Folder name aliases ───────────────────────────────────────────────────────
# FIX 1: Added VideoMAE2, OpenFace-2, OpenFace-3 as recognised encoder names
ENCODER_ALIASES = {
    'HiCMAE':               ['HiCMAE', 'hicmae'],
    'ImageBind':            ['ImageBind', 'imagebind'],
    'WavLM_large':          ['WavLM_large', 'WavLM', 'wavlm_large', 'wavlm'],
    'HuBERT_large':         ['HuBERT_large', 'HuBERT', 'hubert_large', 'hubert'],
    'VideoMAEv2':           ['VideoMAEv2', 'VideoMAE2', 'videomae', 'VideoMAE_v2'],
    'VideoMAE2':            ['VideoMAEv2', 'VideoMAE2', 'videomae', 'VideoMAE_v2'],
    'VideoSwinTransformer': ['VideoSwinTransformer', 'VideoSwin', 'videoswin'],
    'VideoSwin':            ['VideoSwinTransformer', 'VideoSwin', 'videoswin'],
    'CLIP':                 ['CLIP', 'clip'],
    'DINOv2':               ['DINOv2', 'dinov2'],
    'DINOv3':               ['DINOv3', 'dinov3'],
    'OpenFace_2':           ['OpenFace_2', 'OpenFace-2', 'openface_2', 'OpenFace2'],
    'OpenFace-2':           ['OpenFace_2', 'OpenFace-2', 'openface_2', 'OpenFace2'],
    'OpenFace_3':           ['OpenFace_3', 'OpenFace-3', 'openface_3', 'OpenFace3'],
    'OpenFace-3':           ['OpenFace_3', 'OpenFace-3', 'openface_3', 'OpenFace3'],
}

# ── OpenFace metadata columns to exclude ─────────────────────────────────────
OPENFACE_DROP_COLS = {'frame', 'timestamp', 'confidence', 'success'}


# =============================================================================
# Format auto-detection
# =============================================================================

def autodetect_format(feat_dir):
    counts = {'npy': 0, 'pt': 0, 'csv': 0}
    for f in Path(feat_dir).iterdir():
        ext = f.suffix.lstrip('.')
        if ext in counts:
            counts[ext] += 1
        if sum(counts.values()) >= 10:
            break
    if not any(counts.values()):
        return None
    return max(counts, key=counts.get)


# =============================================================================
# Low-level file loaders
# =============================================================================

def _load_npy(path):
    return np.load(path)


def _load_pt(path):
    obj = torch.load(path, map_location='cpu')
    if isinstance(obj, torch.Tensor):
        return obj.numpy()
    if isinstance(obj, dict):
        for key in ('feat', 'feature', 'features', 'embedding', 'embeddings'):
            if key in obj and isinstance(obj[key], torch.Tensor):
                return obj[key].numpy()
        for v in obj.values():
            if isinstance(v, torch.Tensor):
                return v.numpy()
        raise ValueError(f'No Tensor found in dict keys: {list(obj.keys())}')
    if isinstance(obj, (list, tuple)):
        for item in obj:
            if isinstance(item, torch.Tensor):
                return item.numpy()
    raise ValueError(f'Cannot parse .pt file {path}: unsupported type {type(obj)}')


def _load_csv(path):
    """
    Load an OpenFace 2.0 .csv → numpy array (T_valid, D_features).
    Drops metadata cols, failed frames, and zero-variance columns.
    """
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f'Cannot read CSV {path}: {e}')

    df.columns = df.columns.str.strip()

    if 'success' in df.columns:
        valid_mask = df['success'] == 1
        if valid_mask.sum() > 0:
            df = df[valid_mask].copy()

    drop_cols = [c for c in df.columns
                 if c.strip().lower() in OPENFACE_DROP_COLS]
    df = df.drop(columns=drop_cols, errors='ignore')
    df = df.select_dtypes(include=[np.number])

    if df.empty or df.shape[1] == 0:
        raise ValueError(f'No numeric feature columns in {path}')

    col_std = df.std(axis=0)
    df = df.loc[:, col_std > 1e-8]

    if df.shape[1] == 0:
        raise ValueError(f'All columns are constant in {path}')

    return df.values.astype(np.float32)


def _load_raw(path, fmt):
    loaders = {'npy': _load_npy, 'pt': _load_pt, 'csv': _load_csv}
    if fmt not in loaders:
        raise ValueError(f'Unknown format: {fmt!r}. Expected npy/pt/csv.')
    return loaders[fmt](path)


def _find_file(feat_dir, stem, fmt):
    for s in [stem, stem.strip()]:
        p = os.path.join(feat_dir, f'{s}.{fmt}')
        if os.path.exists(p):
            return p
    return None


# =============================================================================
# Temporal aggregation
# =============================================================================

def aggregate_temporal(arr_2d):
    """(T, D) → (D*7,) using mean/std/p10/p25/p50/p75/p90."""
    a = arr_2d.astype(np.float64)
    return np.concatenate([
        np.mean(a, axis=0),
        np.std(a,  axis=0),
        np.percentile(a, 10, axis=0),
        np.percentile(a, 25, axis=0),
        np.percentile(a, 50, axis=0),
        np.percentile(a, 75, axis=0),
        np.percentile(a, 90, axis=0),
    ]).astype(np.float32)


def to_feature_vector(raw, fmt):
    if raw.ndim == 1:
        return raw.astype(np.float32)
    elif raw.ndim == 2:
        return aggregate_temporal(raw)
    else:
        T = raw.shape[0]
        return aggregate_temporal(raw.reshape(T, -1))


# =============================================================================
# Directory helpers and batch loading
# =============================================================================

def find_encoder_dir(base_dir, encoder_name, split):
    aliases  = ENCODER_ALIASES.get(encoder_name, [encoder_name])
    suffixes = [f'_{split}', f'-{split}', '']
    for alias in aliases:
        for suffix in suffixes:
            cand = os.path.join(base_dir, f'{alias}{suffix}')
            if os.path.isdir(cand):
                return cand
    return None


def discover_stems(feat_dir, fmt):
    ext_map = {'npy': '.npy', 'pt': '.pt', 'csv': '.csv'}
    ext     = ext_map.get(fmt, '.npy')
    return [f.stem for f in sorted(Path(feat_dir).glob(f'*{ext}'))]


def load_features_from_dir(feat_dir, filenames, fmt):
    """
    Load and aggregate features for a list of video stems.
    Returns (X, found, missing) where X is (N, D_agg) float32 or None.
    """
    X_list  = []
    found   = []
    missing = []

    for fn in filenames:
        stem = fn.replace('.mov', '').strip()
        path = _find_file(feat_dir, stem, fmt)

        if path is None:
            missing.append(fn)
            continue

        try:
            raw  = _load_raw(path, fmt)
            feat = to_feature_vector(raw, fmt)
        except Exception as e:
            print(f'    WARNING: failed to load {path}: {e}')
            missing.append(fn)
            continue

        X_list.append(feat)
        found.append(fn)

    if not X_list:
        return None, found, missing

    dims       = [x.shape[0] for x in X_list]
    target_dim = max(set(dims), key=dims.count)

    inconsistent = sum(1 for d in dims if d != target_dim)
    if inconsistent:
        print(f'    NOTE: {inconsistent} files have dim ≠ {target_dim}; '
              f'padding/trimming to modal dim.')

    X_fixed = []
    for x in X_list:
        if x.shape[0] == target_dim:
            X_fixed.append(x)
        elif x.shape[0] < target_dim:
            pad = np.zeros(target_dim - x.shape[0], dtype=np.float32)
            X_fixed.append(np.concatenate([x, pad]))
        else:
            X_fixed.append(x[:target_dim])

    return np.stack(X_fixed, axis=0), found, missing


# =============================================================================
# Label helpers
# =============================================================================

def make_soft_label(row):
    vec = np.zeros(NUM_CLASSES, dtype=np.float32)
    if row['mix'] == 0:
        vec[EMOTION_TO_IDX[row['emotion_1']]] = 1.0
    else:
        s1 = float(row['emotion_1_salience']) / 100.0
        s2 = float(row['emotion_2_salience']) / 100.0
        vec[EMOTION_TO_IDX[row['emotion_1']]] = s1
        vec[EMOTION_TO_IDX[row['emotion_2']]] = s2
    return vec


# =============================================================================
# MLP model
# =============================================================================

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, dropout=0.3):
        super().__init__()
        layers = [nn.BatchNorm1d(input_dim)]
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, NUM_CLASSES))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# =============================================================================
# Training utilities
# =============================================================================
# FIX 2 & 3: Added gradient clipping (prevents NaN in low-dim encoders like
# OpenFace with only 28 features) and NaN guard (returns uniform predictions
# as fallback instead of crashing when val_loss is always NaN).

def train_fold(X_train, y_train_soft, X_val, y_val_soft,
               hidden_dims, epochs, lr, dropout, device, verbose=True):
    """
    Train one MLP with KL-divergence loss.
    Returns best val probs (N_val, 6).
    Includes gradient clipping and NaN guard for stability.
    """
    model     = MLP(X_train.shape[1], hidden_dims, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs)

    X_vl_t = torch.tensor(X_val,      dtype=torch.float32).to(device)
    y_vl_t = torch.tensor(y_val_soft, dtype=torch.float32).to(device)

    ds     = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                           torch.tensor(y_train_soft, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=32, shuffle=True, drop_last=False)

    best_loss  = float('inf')
    best_probs = None

    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb  = xb.to(device), yb.to(device)
            log_p   = F.log_softmax(model(xb), dim=-1)
            loss    = F.kl_div(log_p, yb, reduction='batchmean')
            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping — prevents NaN explosion in low-dim features
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            logits   = model(X_vl_t)
            probs_v  = F.softmax(logits, dim=-1).cpu().numpy()
            val_loss = F.kl_div(F.log_softmax(logits, dim=-1),
                                y_vl_t, reduction='batchmean').item()

        # NaN guard — skip epoch if loss exploded
        if not np.isfinite(val_loss):
            if verbose and (epoch + 1) % 50 == 0:
                print(f'    epoch {epoch+1:3d}/{epochs}  val_kl=NaN  (skipping)')
            continue

        if val_loss < best_loss:
            best_loss  = val_loss
            best_probs = probs_v.copy()

        if verbose and (epoch + 1) % 50 == 0:
            print(f'    epoch {epoch+1:3d}/{epochs}  '
                  f'val_kl={val_loss:.5f}  best={best_loss:.5f}')

    # If ALL epochs produced NaN, fall back to uniform predictions
    if best_probs is None:
        print(f'    WARNING: all epochs produced NaN loss — '
              f'returning uniform predictions')
        best_probs = np.full(
            (X_val.shape[0], NUM_CLASSES),
            1.0 / NUM_CLASSES,
            dtype=np.float32)

    return best_probs


def train_for_test(X_train, y_train_soft, X_test_scaled,
                   hidden_dims, epochs, lr, dropout, device):
    """
    Re-train on full fold-train split, return test probs (N_test, 6).
    X_test_scaled must already be scaled with this fold's scaler.
    Includes gradient clipping and NaN fallback.
    """
    model     = MLP(X_train.shape[1], hidden_dims, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs)

    ds     = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                           torch.tensor(y_train_soft, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=32, shuffle=True)

    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb  = xb.to(device), yb.to(device)
            log_p   = F.log_softmax(model(xb), dim=-1)
            loss    = F.kl_div(log_p, yb, reduction='batchmean')
            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        X_te_t     = torch.tensor(X_test_scaled,
                                  dtype=torch.float32).to(device)
        test_probs = F.softmax(model(X_te_t), dim=-1).cpu().numpy()

    # NaN fallback
    if not np.all(np.isfinite(test_probs)):
        print(f'    WARNING: NaN in test probs — returning uniform predictions')
        test_probs = np.full(
            (X_test_scaled.shape[0], NUM_CLASSES),
            1.0 / NUM_CLASSES,
            dtype=np.float32)

    return test_probs


# =============================================================================
# Quick evaluation helpers
# =============================================================================

def _parse_fn(fn):
    parts = fn.split('_')
    if parts[1] == 'mix':
        return {'mix': 1, 'e1': parts[2], 'e2': parts[3],
                's1': float(parts[4]), 's2': float(parts[5])}
    return {'mix': 0, 'e1': parts[1]}


def quick_eval(probs, filenames, alpha=0.25, beta=0.15):
    """
    Compute presence accuracy and salience accuracy with simple thresholding.
    Returns (presence_acc, salience_acc).
    """
    pres_hits = sal_hits = sal_total = 0

    for fn, vec in zip(filenames, probs):
        vec  = vec.copy()
        top2 = np.argsort(-vec)[:2]
        mask = np.zeros(NUM_CLASSES, dtype=bool)
        mask[top2] = True
        vec[~mask]  = 0.0
        top = int(np.argmax(vec))

        if vec[top] < alpha:
            pred_set = {EMOTIONS[top]}
            pred_sal = {EMOTIONS[top]: 100.0}
        else:
            vec[vec < alpha] = 0.0
            nz = np.where(vec > 0)[0]

            if len(nz) == 1:
                pred_set = {EMOTIONS[nz[0]]}
                pred_sal = {EMOTIONS[nz[0]]: 100.0}

            elif 5 in nz:
                non_neu = [i for i in nz if i != 5]
                win = (non_neu[0]
                       if (non_neu and vec[non_neu[0]] >= vec[5])
                       else 5)
                pred_set = {EMOTIONS[win]}
                pred_sal = {EMOTIONS[win]: 100.0}

            else:
                i, j   = int(nz[0]), int(nz[1])
                p1, p2 = float(vec[i]), float(vec[j])
                pred_set = {EMOTIONS[i], EMOTIONS[j]}
                if abs(p1 - p2) <= beta:
                    pred_sal = {EMOTIONS[i]: 50.0, EMOTIONS[j]: 50.0}
                elif p1 > p2:
                    pred_sal = {EMOTIONS[i]: 70.0, EMOTIONS[j]: 30.0}
                else:
                    pred_sal = {EMOTIONS[i]: 30.0, EMOTIONS[j]: 70.0}

        meta = _parse_fn(fn)
        lset = ({meta['e1']} if meta['mix'] == 0
                else {meta['e1'], meta['e2']})

        if pred_set == lset:
            pres_hits += 1

        if meta['mix'] == 1:
            sal_total += 1
            lsal = {meta['e1']: meta['s1'], meta['e2']: meta['s2']}
            if pred_sal == lsal:
                sal_hits += 1

    n    = len(filenames)
    pres = pres_hits / n         if n        > 0 else 0.0
    sal  = sal_hits  / sal_total if sal_total > 0 else 0.0
    return pres, sal


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Train MLP classifiers on BlEmoRe pre-extracted features')
    parser.add_argument('--train_feat_dir', required=True,
                        help='Root dir with <Encoder>_train/ sub-dirs')
    parser.add_argument('--test_feat_dir', required=True,
                        help='Root dir with <Encoder>_test/ sub-dirs')
    parser.add_argument('--metadata_csv', required=True)
    parser.add_argument('--encoders', nargs='+',
                        default=['HiCMAE', 'ImageBind', 'WavLM_large',
                                 'HuBERT_large', 'VideoMAEv2',
                                 'VideoSwinTransformer', 'CLIP',
                                 'DINOv2', 'DINOv3',
                                 'OpenFace_2', 'OpenFace_3'])
    parser.add_argument('--output_dir',  default='results/preextracted_probs')
    parser.add_argument('--epochs',      type=int,   default=300)
    parser.add_argument('--hidden',      type=int,   default=512)
    parser.add_argument('--lr',          type=float, default=5e-4)
    parser.add_argument('--dropout',     type=float, default=0.3)
    parser.add_argument('--device',      default='cuda:0')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(
        args.device if torch.cuda.is_available() else 'cpu')
    print(f'Device : {device}')

    df = pd.read_csv(args.metadata_csv)
    df['filename'] = df['filename'].str.strip()
    all_files      = df['filename'].tolist()
    all_labels     = {row['filename']: make_soft_label(row)
                      for _, row in df.iterrows()}

    results_summary = {}

    print(f'\n{"="*70}')
    print(f'Encoders : {args.encoders}')
    print(f'{"="*70}')

    for encoder in args.encoders:
        print(f'\n{"─"*70}')
        print(f'Encoder : {encoder}')
        print(f'{"─"*70}')

        fmt = ENCODER_FORMAT.get(encoder)

        train_dir = find_encoder_dir(args.train_feat_dir, encoder, 'train')
        test_dir  = find_encoder_dir(args.test_feat_dir,  encoder, 'test')

        if train_dir is None:
            print(f'  ✗ train dir not found for {encoder}')
            print(f'    Aliases tried: {ENCODER_ALIASES.get(encoder, [encoder])}')
            print(f'    Skipping.')
            continue
        if test_dir is None:
            print(f'  ✗ test dir not found for {encoder}')
            print(f'    Aliases tried: {ENCODER_ALIASES.get(encoder, [encoder])}')
            print(f'    Skipping.')
            continue

        if fmt is None:
            fmt = autodetect_format(train_dir)
            if fmt is None:
                print(f'  ✗ Could not detect file format in {train_dir}')
                print(f'    Skipping.')
                continue
            print(f'  Auto-detected format: .{fmt}')
        else:
            print(f'  Format   : .{fmt}')

        print(f'  Train dir: {train_dir}')
        print(f'  Test dir : {test_dir}')

        # ── Load train features ───────────────────────────────────────────────
        print(f'  Loading train features...')
        X_all, found_train, missing_train = load_features_from_dir(
            train_dir, all_files, fmt)

        if X_all is None:
            print(f'  ✗ No train features loaded for {encoder}. Skipping.')
            continue

        pct_found = 100.0 * len(found_train) / len(all_files)
        print(f'  Train : {X_all.shape}  '
              f'({len(found_train)}/{len(all_files)} = {pct_found:.1f}% found)')
        if missing_train:
            print(f'           {len(missing_train)} missing: '
                  f'{missing_train[:3]}{"..." if len(missing_train)>3 else ""}')

        found_set = set(found_train)
        fn2idx    = {fn: i for i, fn in enumerate(found_train)}

        # ── Load test features ────────────────────────────────────────────────
        test_stems = discover_stems(test_dir, fmt)
        if not test_stems:
            print(f'  ✗ No .{fmt} files found in {test_dir}. Skipping.')
            continue
        print(f'  Test files: {len(test_stems)} found in {test_dir}')

        print(f'  Loading test features...')
        X_test_all, found_test, missing_test = load_features_from_dir(
            test_dir, test_stems, fmt)

        if X_test_all is None:
            print(f'  ✗ No test features loaded. Skipping.')
            continue

        if X_all.shape[1] != X_test_all.shape[1]:
            print(f'  ✗ Feature dim mismatch: '
                  f'train={X_all.shape[1]} vs test={X_test_all.shape[1]}')
            continue

        print(f'  Test  : {X_test_all.shape}  ({len(found_test)} files)')

        # ── 5-fold cross-validation ───────────────────────────────────────────
        fold_val_results = []
        fold_data        = []

        for fold in range(5):
            val_fns   = df[df['fold'] == fold]['filename'].tolist()
            train_fns = df[df['fold'] != fold]['filename'].tolist()

            val_fns_   = [f for f in val_fns   if f in found_set]
            train_fns_ = [f for f in train_fns if f in found_set]

            if not val_fns_ or not train_fns_:
                print(f'  Fold {fold}: insufficient data, skipping')
                continue

            X_tr_raw = X_all[[fn2idx[f] for f in train_fns_]]
            X_vl_raw = X_all[[fn2idx[f] for f in val_fns_]]
            y_tr     = np.stack([all_labels[f] for f in train_fns_])
            y_vl     = np.stack([all_labels[f] for f in val_fns_])

            scaler = StandardScaler()
            X_tr   = scaler.fit_transform(X_tr_raw).astype(np.float32)
            X_vl   = scaler.transform(X_vl_raw).astype(np.float32)
            X_te   = scaler.transform(X_test_all).astype(np.float32)

            print(f'\n  Fold {fold}  '
                  f'train={len(train_fns_)}  val={len(val_fns_)}  '
                  f'feat_dim={X_tr.shape[1]}')

            val_probs = train_fold(
                X_tr, y_tr, X_vl, y_vl,
                hidden_dims=[args.hidden],
                epochs=args.epochs, lr=args.lr,
                dropout=args.dropout, device=device, verbose=True)

            pres, sal = quick_eval(val_probs, val_fns_)
            score     = 0.5 * pres + 0.5 * sal
            print(f'    → P={pres:.4f}  S={sal:.4f}  Score={score:.4f}')
            fold_val_results.append(
                {'fold': fold, 'P': pres, 'S': sal, 'score': score})

            out_path = os.path.join(
                args.output_dir, f'{encoder}_val_probs_fold{fold}.npz')
            np.savez(out_path,
                     filenames=np.array(val_fns_), probs=val_probs)
            print(f'    Saved: {out_path}')

            fold_data.append((X_tr, y_tr, X_te))

        # ── CV summary ────────────────────────────────────────────────────────
        if fold_val_results:
            mean_P     = np.mean([r['P']     for r in fold_val_results])
            mean_S     = np.mean([r['S']     for r in fold_val_results])
            mean_score = np.mean([r['score'] for r in fold_val_results])
            print(f'\n  ── {encoder} CV:  '
                  f'P={mean_P:.4f}  S={mean_S:.4f}  '
                  f'Score={mean_score:.4f} ──')
            results_summary[encoder] = {
                'mean_P':     float(mean_P),
                'mean_S':     float(mean_S),
                'mean_score': float(mean_score),
                'per_fold':   fold_val_results,
                'feat_dim':   int(X_all.shape[1]),
                'fmt':        fmt,
                'n_train':    len(found_train),
                'n_test':     len(found_test),
            }

        # ── Test ensemble ─────────────────────────────────────────────────────
        if not fold_data:
            print(f'  No folds completed — skipping test probs for {encoder}')
            continue

        print(f'\n  Building test ensemble ({len(fold_data)} fold models)...')
        test_probs_list = []
        for fi, (X_tr, y_tr, X_te) in enumerate(fold_data):
            print(f'    fold {fi}...', end=' ', flush=True)
            tp = train_for_test(
                X_tr, y_tr, X_te,
                hidden_dims=[args.hidden],
                epochs=args.epochs, lr=args.lr,
                dropout=args.dropout, device=device)
            test_probs_list.append(tp)
            print('done')

        test_ensemble = np.mean(test_probs_list, axis=0)
        out_path = os.path.join(
            args.output_dir, f'{encoder}_test_probs.npz')
        np.savez(out_path,
                 filenames=np.array(found_test),
                 probs=test_ensemble)
        print(f'  Saved test probs: {out_path}')

    # ── Save summary ──────────────────────────────────────────────────────────
    summary_path = os.path.join(
        args.output_dir, 'preextracted_training_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(results_summary, f, indent=2)
    print(f'\nSummary saved: {summary_path}')

    print(f'\n{"="*70}')
    print(f'{"ENCODER":<25} {"FMT":<5} {"DIM":<8} {"P":>7} {"S":>7} {"SCORE":>7}')
    print(f'{"─"*25} {"─"*5} {"─"*8} {"─"*7} {"─"*7} {"─"*7}')
    for enc, res in results_summary.items():
        print(f'{enc:<25} {res["fmt"]:<5} {res["feat_dim"]:<8} '
              f'{res["mean_P"]:>7.4f} {res["mean_S"]:>7.4f} '
              f'{res["mean_score"]:>7.4f}')
    print(f'{"="*70}')


if __name__ == '__main__':
    main()