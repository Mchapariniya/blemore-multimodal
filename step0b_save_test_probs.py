#!/usr/bin/env python3
"""
step0b_save_test_probs.py
==========================
Save test-set probabilities from trained models.

For final submission, you train each modality on ALL training data
(all 5 folds combined) and predict on the test set.

Two approaches:
  A) RETRAIN on full training set (recommended for competition):
     Train a new model on all 2456 samples, predict test set.
  B) ENSEMBLE fold models (quick alternative):
     Average predictions from all 5 fold models (each trained on 4/5 data).
     Slightly noisier but requires no retraining.

This script implements approach B (ensemble of fold models).

Usage (audio):
    python step0b_save_test_probs.py \
        --mode audio \
        --audio_results_dir results/wav2vec2_v2_best/mlp_1024 \
        --audio_features_npz BlEmoRe/audio_static/wav2vec2_v2_3seg.npz \
        --test_features_npz BlEmoRe/audio_static/wav2vec2_v2_3seg_test.npz \
        --output_dir results/fusion_probs

Usage (S4D video):
    python step0b_save_test_probs.py \
        --mode s4d \
        --s4d_results_dir results/blemore_s4d_v2 \
        --metadata_csv BlEmoRe/train_metadata.csv \
        --test_data_path BlEmoRe/test_videos \
        --test_face_frames_dir BlEmoRe/test_face_frames \
        --output_dir results/fusion_probs \
        --device cuda:0
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

NUM_CLASSES = 6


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

    def forward(self, x):
        return F.softmax(self.fc(x), dim=-1)


def ensemble_audio_test(args):
    """
    Ensemble 5 fold audio models on test set.
    Each fold model predicts independently → average all 5.
    """
    # Load test features
    test_data  = np.load(args.test_features_npz)
    X_test     = test_data['X'].astype(np.float32)
    test_files = test_data['filenames'].tolist()

    all_fold_probs = []

    for fold in range(5):
        ckpt_path = os.path.join(args.audio_results_dir, f'fold{fold}', 'checkpoint_best.pth')
        ckpt = torch.load(ckpt_path, map_location='cpu')

        model = ImprovedMLP(ckpt['input_dim'], ckpt['model_type'], dropout=0.0)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()

        # Reconstruct scaler from checkpoint
        scaler = StandardScaler()
        scaler.mean_  = ckpt['scaler_mean']
        scaler.scale_ = ckpt['scaler_scale']
        scaler.var_   = scaler.scale_ ** 2
        scaler.n_features_in_ = len(scaler.mean_)

        X_scaled = scaler.transform(X_test)

        with torch.no_grad():
            probs = model(torch.tensor(X_scaled, dtype=torch.float32)).numpy()
        all_fold_probs.append(probs)

        print(f"  Fold {fold}: epoch={ckpt.get('epoch','?')}, "
              f"val_score={ckpt.get('val_score','?')}")

    # Average across folds
    avg_probs = np.mean(all_fold_probs, axis=0)

    out_path = os.path.join(args.output_dir, 'audio_test_probs.npz')
    np.savez(out_path, filenames=np.array(test_files), probs=avg_probs)
    print(f"\nSaved ensemble audio test probs ({len(test_files)} samples) → {out_path}")


def ensemble_s4d_test(args):
    """
    Ensemble 5 fold S4D models on test set.
    Requires S4D on PYTHONPATH.
    """
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    from run_blemore_finetuning import build_model
    from blemore_dataset import BlEmoReTestDataset

    all_fold_probs = defaultdict(list)  # fname -> list of 5 prob vectors

    for fold in range(5):
        fold_dir  = os.path.join(args.s4d_results_dir, f'fold_{fold}')
        ckpt_path = os.path.join(fold_dir, 'checkpoint-best.pth')
        ckpt = torch.load(ckpt_path, map_location='cpu')
        args_dict = ckpt.get('args', {})

        class ArgNamespace:
            pass
        model_args = ArgNamespace()
        for k, v in args_dict.items():
            setattr(model_args, k, v)

        model = build_model(model_args, device)
        model.load_state_dict(ckpt['model'], strict=True)
        model.eval()

        # Build test dataset
        # For test set, we don't have labels — use dummy samples
        test_samples = _build_test_samples(args.test_data_path)

        test_dataset = BlEmoReTestDataset(
            samples=test_samples,
            data_path=args.test_data_path,
            num_frames=model_args.num_frames,
            sampling_rate=model_args.sampling_rate,
            input_size=model_args.input_size,
            short_side_size=model_args.short_side_size,
            num_segment=model_args.test_num_segment,
            num_crop=model_args.test_num_crop,
            face_frames_dir=args.test_face_frames_dir or None,
        )

        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=16, shuffle=False, num_workers=4, pin_memory=True,
        )

        clip_probs = defaultdict(list)
        with torch.no_grad():
            for batch in test_loader:
                videos, targets, filenames, seg_nb, crop_nb = batch
                videos = videos.to(device)
                with torch.cuda.amp.autocast():
                    result = model(videos)
                    outputs = result[0] if isinstance(result, (tuple, list)) else result
                probs = F.softmax(outputs, dim=-1).cpu().numpy()
                for i, fname in enumerate(filenames):
                    clip_probs[fname].append(probs[i])

        # Average across clips for this fold
        for fname, clips in clip_probs.items():
            avg = np.mean(clips, axis=0)
            all_fold_probs[fname].append(avg)

        print(f"  Fold {fold}: epoch={ckpt.get('epoch','?')}, "
              f"{len(clip_probs)} test samples")

        del model
        torch.cuda.empty_cache()

    # Average across folds
    filenames_ordered = sorted(all_fold_probs.keys())
    avg_probs = np.stack([np.mean(all_fold_probs[fn], axis=0) for fn in filenames_ordered])

    out_path = os.path.join(args.output_dir, 's4d_test_probs.npz')
    np.savez(out_path, filenames=np.array(filenames_ordered), probs=avg_probs)
    print(f"\nSaved ensemble S4D test probs ({len(filenames_ordered)} samples) → {out_path}")


def _build_test_samples(test_data_path):
    """
    Build dummy sample list for test videos.
    Test videos don't have labels, so we create minimal sample dicts.
    """
    import glob
    samples = []
    for ext in ('*.mov', '*.mp4', '*.avi'):
        for path in glob.glob(os.path.join(test_data_path, '**', ext), recursive=True):
            fname = os.path.splitext(os.path.basename(path))[0]
            samples.append({
                'filename': fname,
                'video_id': fname.split('_')[0],
                'emotion_1': 'ang',  # dummy
                'emotion_2': '',
                'emotion_1_salience': 0.0,
                'emotion_2_salience': 0.0,
                'mix': 0,
                'fold': -1,
                'soft_label': np.zeros(6, dtype=np.float32),
                'blemore_label': [{'emotion': 'ang', 'salience': 100.0}],
            })
    return samples


def main():
    p = argparse.ArgumentParser('Save test probabilities')
    p.add_argument('--mode', required=True, choices=['audio', 's4d'])
    p.add_argument('--output_dir', type=str, default='results/fusion_probs')

    # Audio
    p.add_argument('--audio_results_dir',  type=str, default='')
    p.add_argument('--audio_features_npz', type=str, default='')
    p.add_argument('--test_features_npz',  type=str, default='')

    # S4D
    p.add_argument('--s4d_results_dir',       type=str, default='')
    p.add_argument('--metadata_csv',          type=str, default='')
    p.add_argument('--test_data_path',        type=str, default='')
    p.add_argument('--test_face_frames_dir',  type=str, default='')
    p.add_argument('--device',                type=str, default='cuda:0')

    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.mode == 'audio':
        ensemble_audio_test(args)
    elif args.mode == 's4d':
        ensemble_s4d_test(args)


if __name__ == '__main__':
    main()