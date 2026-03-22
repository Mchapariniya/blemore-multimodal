#!/usr/bin/env python3
"""
step0_save_val_probs.py
========================
Pre-extract and save validation probabilities from trained models.

Run this ONCE on your GPU server for each modality, then use the saved
.npz files with step1_late_fusion.py (no model loading needed).

This avoids the hassle of loading both S4D and audio models in the same script
and makes the fusion step fast and portable.

Usage (audio):
    for FOLD in 0 1 2 3 4; do
        python step0_save_val_probs.py \
            --mode audio \
            --audio_results_dir results/wav2vec2_v2_best/mlp_1024 \
            --audio_features_npz BlEmoRe/audio_static/wav2vec2_v2_3seg.npz \
            --metadata_csv BlEmoRe/train_metadata.csv \
            --output_dir results/fusion_probs \
            --fold $FOLD
    done

Usage (S4D video):
    for FOLD in 0 1 2 3 4; do
        python step0_save_val_probs.py \
            --mode s4d \
            --s4d_results_dir results/blemore_s4d_v2 \
            --metadata_csv BlEmoRe/train_metadata.csv \
            --data_path BlEmoRe/videos \
            --face_frames_dir BlEmoRe/face_frames \
            --output_dir results/fusion_probs \
            --fold $FOLD --device cuda:0
    done
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

NUM_CLASSES = 6
BLEMORE_EMOTIONS = ['ang', 'disg', 'fea', 'hap', 'sad', 'neu']


# ── Audio model (same as in step4_train_audio_mlp_v2.py) ─────────────────────

class ImprovedMLP(torch.nn.Module):
    CONFIGS = {
        'linear': [], 'mlp_64': [64], 'mlp_128': [128], 'mlp_256': [256],
        'mlp_512': [512], 'mlp_1024': [1024, 512], 'mlp_2048': [2048, 1024],
    }
    def __init__(self, input_dim, model_type='mlp_1024', dropout=0.3):
        super().__init__()
        hidden_dims = self.CONFIGS[model_type]
        layers = [torch.nn.BatchNorm1d(input_dim)]
        prev = input_dim
        for h in hidden_dims:
            layers += [torch.nn.Linear(prev, h), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
            prev = h
        layers.append(torch.nn.Linear(prev, NUM_CLASSES))
        self.fc = torch.nn.Sequential(*layers)

    def forward(self, x, targets=None):
        logits = self.fc(x)
        probs  = F.softmax(logits, dim=-1)
        return probs, logits, None


def save_audio_probs(args):
    """Save audio val probs for one fold."""
    fold = args.fold
    ckpt_path = os.path.join(args.audio_results_dir, f'fold{fold}', 'checkpoint_best.pth')
    ckpt = torch.load(ckpt_path, map_location='cpu')

    model = ImprovedMLP(ckpt['input_dim'], ckpt['model_type'], dropout=0.0)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    scaler = StandardScaler()
    scaler.mean_  = ckpt['scaler_mean']
    scaler.scale_ = ckpt['scaler_scale']
    scaler.var_   = scaler.scale_ ** 2
    scaler.n_features_in_ = len(scaler.mean_)

    data       = np.load(args.audio_features_npz)
    X_all      = data['X'].astype(np.float32)
    fnames_all = data['filenames'].tolist()
    name2feat  = {n: i for i, n in enumerate(fnames_all)}

    df = pd.read_csv(args.metadata_csv)
    df['filename'] = df['filename'].str.strip()
    val_files = df[df['fold'] == fold]['filename'].tolist()

    val_idx = [name2feat[fn] for fn in val_files]
    X_val   = scaler.transform(X_all[val_idx])

    with torch.no_grad():
        probs, _, _ = model(torch.tensor(X_val, dtype=torch.float32))
        probs = probs.numpy()

    out_path = os.path.join(args.output_dir, f'audio_val_probs_fold{fold}.npz')
    np.savez(out_path, filenames=np.array(val_files), probs=probs)
    print(f"Saved {len(val_files)} audio probs → {out_path}")
    print(f"  Checkpoint: epoch={ckpt.get('epoch','?')}, "
          f"P={ckpt.get('acc_presence','?')}, S={ckpt.get('acc_salience','?')}")


def save_s4d_probs(args):
    """Save S4D val probs for one fold."""
    fold = args.fold
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    fold_dir  = os.path.join(args.s4d_results_dir, f'fold_{fold}')
    ckpt_path = os.path.join(fold_dir, 'checkpoint-best.pth')
    ckpt = torch.load(ckpt_path, map_location='cpu')
    args_dict = ckpt.get('args', {})

    print(f"Loading S4D fold {fold}, epoch={ckpt.get('epoch','?')}")

    # ── Reconstruct model (requires S4D on PYTHONPATH) ────────────────────────
    # Adjust these imports to match your S4D project structure
    from run_blemore_finetuning import build_model
    from blemore_dataset import (
        parse_blemore_metadata, get_fold_splits, BlEmoReTestDataset,
    )

    class ArgNamespace:
        pass
    model_args = ArgNamespace()
    for k, v in args_dict.items():
        setattr(model_args, k, v)

    model = build_model(model_args, device)
    model.load_state_dict(ckpt['model'], strict=True)
    model.eval()

    all_samples    = parse_blemore_metadata(args.metadata_csv)
    _, val_samples = get_fold_splits(all_samples, fold)

    val_dataset = BlEmoReTestDataset(
        samples=val_samples,
        data_path=args.data_path,
        num_frames=model_args.num_frames,
        sampling_rate=model_args.sampling_rate,
        input_size=model_args.input_size,
        short_side_size=model_args.short_side_size,
        num_segment=model_args.test_num_segment,
        num_crop=model_args.test_num_crop,
        face_frames_dir=args.face_frames_dir or None,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=16, shuffle=False, num_workers=4, pin_memory=True,
    )

    all_probs = defaultdict(list)
    with torch.no_grad():
        for batch in val_loader:
            videos, targets, filenames, seg_nb, crop_nb = batch
            videos = videos.to(device)
            with torch.cuda.amp.autocast():
                result = model(videos)
                outputs = result[0] if isinstance(result, (tuple, list)) else result
            probs = F.softmax(outputs, dim=-1).cpu().numpy()
            for i, fname in enumerate(filenames):
                all_probs[fname].append(probs[i])

    # Average across clips
    filenames_ordered = sorted(all_probs.keys())
    avg_probs = np.stack([np.mean(all_probs[fn], axis=0) for fn in filenames_ordered])

    out_path = os.path.join(args.output_dir, f's4d_val_probs_fold{fold}.npz')
    np.savez(out_path, filenames=np.array(filenames_ordered), probs=avg_probs)
    print(f"Saved {len(filenames_ordered)} S4D probs → {out_path}")


def main():
    p = argparse.ArgumentParser('Save validation probabilities')
    p.add_argument('--mode', required=True, choices=['audio', 's4d'])
    p.add_argument('--fold', type=int, required=True, choices=range(5))
    p.add_argument('--metadata_csv', type=str, required=True)
    p.add_argument('--output_dir', type=str, default='results/fusion_probs')

    # Audio-specific
    p.add_argument('--audio_results_dir',  type=str, default='')
    p.add_argument('--audio_features_npz', type=str, default='')

    # S4D-specific
    p.add_argument('--s4d_results_dir', type=str, default='')
    p.add_argument('--data_path',       type=str, default='')
    p.add_argument('--face_frames_dir', type=str, default='')
    p.add_argument('--device',          type=str, default='cuda:0')

    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.mode == 'audio':
        save_audio_probs(args)
    elif args.mode == 's4d':
        save_s4d_probs(args)


if __name__ == '__main__':
    main()
