#!/usr/bin/env python3
"""
step1_late_fusion.py
====================
Late fusion of S4D (visual) and Wav2Vec2 (audio) modalities for BlEmoRe.

Strategy: Weighted probability averaging
─────────────────────────────────────────
1. Load per-fold best checkpoints from each modality.
2. Run inference on validation set → get softmax probabilities from each.
3. Fuse: P_fused = w_v * P_video + w_a * P_audio
4. Grid-search alpha/beta thresholds on the fused probabilities.
5. Sweep w_v in [0.0, 0.1, ..., 1.0] to find optimal weighting.
6. Report best fusion weight + metrics per fold, and cross-fold average.

Why late fusion (not early)?
─────────────────────────────
- Your models are already trained and strong individually.
- Avoids retraining (saves GPU hours).
- Avoids curse of dimensionality from concatenation.
- Each modality preserves its own learned representation.
- Weight tuning gives fine-grained control over modality balance.
- The official scoring goes through post-processing thresholds anyway,
  so fusing at the probability level feeds directly into that pipeline.

Usage:
    python step1_late_fusion.py \
        --s4d_results_dir    results/blemore_s4d_v2 \
        --audio_results_dir  results/wav2vec2_v2_best/mlp_1024 \
        --audio_features_npz BlEmoRe/audio_static/wav2vec2_v2_3seg.npz \
        --metadata_csv       BlEmoRe/train_metadata.csv \
        --data_path          BlEmoRe/videos \
        --face_frames_dir    BlEmoRe/face_frames \
        --output_dir         results/fusion_late \
        --device cuda:0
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

# ── You'll need these from your existing codebase ────────────────────────────
# Adjust imports based on your project structure
sys.path.insert(0, str(Path(__file__).resolve().parent))


# ── BlEmoRe constants ────────────────────────────────────────────────────────
BLEMORE_EMOTIONS       = ['ang', 'disg', 'fea', 'hap', 'sad', 'neu']
BLEMORE_EMOTION_TO_IDX = {e: i for i, e in enumerate(BLEMORE_EMOTIONS)}
NUM_CLASSES            = 6
NEUTRAL_INDEX          = 5


# ── Post-processing (self-contained, no external deps) ───────────────────────

def get_top_2_predictions(y_pred):
    y_pred = np.copy(y_pred)
    sorted_indices = np.argsort(-y_pred, axis=1)
    top_k_indices  = sorted_indices[:, :2]
    mask           = np.zeros_like(y_pred, dtype=bool)
    np.put_along_axis(mask, top_k_indices, True, axis=1)
    y_pred[~mask] = 0.0
    return y_pred


def probs2dict(y_pred, filenames, presence_threshold=0.1, salience_threshold=0.1):
    y_pred = np.copy(y_pred)
    result = {}
    for fname, vec in zip(filenames, y_pred):
        pred_top_index = int(np.argmax(vec))
        if vec[pred_top_index] < presence_threshold:
            result[fname] = [{"emotion": BLEMORE_EMOTIONS[pred_top_index], "salience": 100.0}]
            continue
        vec[vec < presence_threshold] = 0.0
        nonzero = np.where(vec > 0)[0]
        if len(nonzero) == 1:
            result[fname] = [{"emotion": BLEMORE_EMOTIONS[nonzero[0]], "salience": 100.0}]
            continue
        if NEUTRAL_INDEX in nonzero:
            non_neu = [idx for idx in nonzero if idx != NEUTRAL_INDEX]
            if vec[non_neu[0]] >= vec[NEUTRAL_INDEX]:
                result[fname] = [{"emotion": BLEMORE_EMOTIONS[non_neu[0]], "salience": 100.0}]
            else:
                result[fname] = [{"emotion": BLEMORE_EMOTIONS[NEUTRAL_INDEX], "salience": 100.0}]
            continue
        i, j = nonzero[0], nonzero[1]
        p1, p2 = vec[i], vec[j]
        if abs(p1 - p2) <= salience_threshold:
            sal1, sal2 = 50.0, 50.0
        elif p1 > p2:
            sal1, sal2 = 70.0, 30.0
        else:
            sal1, sal2 = 30.0, 70.0
        result[fname] = [
            {"emotion": BLEMORE_EMOTIONS[i], "salience": round(sal1, 1)},
            {"emotion": BLEMORE_EMOTIONS[j], "salience": round(sal2, 1)},
        ]
    return result


def parse_filename(filename):
    metadata = filename.split("_")
    video_id = metadata[0]
    item = {"filename": filename, "video_id": video_id}
    temp_mix = metadata[1]
    if temp_mix == "mix":
        item.update({
            "mix": 1, "emotion_1": metadata[2], "emotion_2": metadata[3],
            "emotion_1_salience": metadata[4], "emotion_2_salience": metadata[5],
            "version": metadata[6][3]
        })
    else:
        item.update({"mix": 0, "emotion_1": metadata[1], "version": metadata[3][3]})
        sit_int = metadata[2]
        if sit_int[0:3] == "int":
            item["intensity_level"] = sit_int[3]
        elif sit_int[0:3] == "sit":
            item["situation"] = sit_int[3]
    return item


def metadata2label(metadata):
    fn = metadata['filename']
    if metadata.get('mix', 0) == 0:
        return {fn: [{'emotion': metadata['emotion_1'], 'salience': 100.0}]}
    else:
        return {fn: [
            {'emotion': metadata['emotion_1'], 'salience': float(metadata['emotion_1_salience'])},
            {'emotion': metadata['emotion_2'], 'salience': float(metadata['emotion_2_salience'])},
        ]}


def acc_presence_single(label, pred):
    return set(l['emotion'] for l in label) == set(p['emotion'] for p in pred)


def acc_salience_single(label, pred):
    if len(label) != 2 or len(pred) != 2:
        raise ValueError("Both must have exactly 2 emotions")
    label_dict = {l["emotion"]: round(float(l["salience"])) for l in label}
    pred_dict  = {p["emotion"]: round(float(p["salience"])) for p in pred}
    return label_dict == pred_dict


def acc_presence_total(preds):
    res = []
    for filename, predictions in preds.items():
        metadata = parse_filename(filename)
        label = metadata2label(metadata)[filename]
        res.append(acc_presence_single(label, predictions))
    return np.mean(res).item()


def acc_salience_total(preds):
    res = []
    for filename, predictions in preds.items():
        metadata = parse_filename(filename)
        label = metadata2label(metadata)[filename]
        if len(label) != 2:
            continue
        if len(predictions) == 2:
            res.append(acc_salience_single(label, predictions))
        else:
            res.append(False)
    return np.mean(res).item() if res else 0.0


def grid_search_thresholds(avg_probs, filenames, labels_dict=None, presence_weight=0.5):
    """Grid search alpha/beta on fused probs."""
    masked = get_top_2_predictions(avg_probs)
    alpha_grid = np.linspace(0.05, 0.95, 20)
    beta_grid  = np.linspace(0.05, 0.95, 20)
    grid = []
    for a in alpha_grid:
        for b in beta_grid:
            preds = probs2dict(masked, filenames, float(a), float(b))
            p = acc_presence_total(preds)
            s = acc_salience_total(preds)
            grid.append((float(a), float(b), p, s))
    presence_only = max(g[2] for g in grid)
    salience_only = max(g[3] for g in grid)
    scored = sorted(grid, key=lambda x: presence_weight * x[2] + (1 - presence_weight) * x[3], reverse=True)
    best_alpha, best_beta, best_presence, best_salience = scored[0]
    val_score = 0.5 * best_presence + 0.5 * best_salience
    return {
        "alpha": best_alpha, "beta": best_beta,
        "acc_presence": best_presence, "acc_salience": best_salience,
        "presence_only": presence_only, "salience_only": salience_only,
        "val_score": val_score,
    }


# ── Audio model (must match your training code) ──────────────────────────────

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


# ── Load audio probabilities per fold ─────────────────────────────────────────

def load_audio_val_probs(audio_results_dir, features_npz, metadata_csv, fold):
    """
    Load best audio checkpoint for a fold, run inference on val split,
    return {filename: prob_vector} dict.
    """
    # Load checkpoint
    ckpt_path = os.path.join(audio_results_dir, f'fold{fold}', 'checkpoint_best.pth')
    ckpt = torch.load(ckpt_path, map_location='cpu')

    model_type = ckpt['model_type']
    input_dim  = ckpt['input_dim']
    model = ImprovedMLP(input_dim, model_type, dropout=0.0)  # no dropout at inference
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # Reconstruct scaler
    scaler = StandardScaler()
    scaler.mean_  = ckpt['scaler_mean']
    scaler.scale_ = ckpt['scaler_scale']
    scaler.var_   = scaler.scale_ ** 2
    scaler.n_features_in_ = len(scaler.mean_)

    # Load features
    data      = np.load(features_npz)
    X_all     = data['X'].astype(np.float32)
    fnames_all = data['filenames'].tolist()
    name2feat = {n: i for i, n in enumerate(fnames_all)}

    # Load metadata, get val split
    df = pd.read_csv(metadata_csv)
    df['filename'] = df['filename'].str.strip()
    val_rows  = df[df['fold'] == fold]
    val_files = val_rows['filename'].tolist()

    # Get features for val set
    val_idx = [name2feat[fn] for fn in val_files]
    X_val   = scaler.transform(X_all[val_idx])

    # Inference
    with torch.no_grad():
        X_tensor = torch.tensor(X_val, dtype=torch.float32)
        probs, _, _ = model(X_tensor)
        probs = probs.numpy()

    return {fn: probs[i] for i, fn in enumerate(val_files)}


# ── Load S4D video probabilities per fold ─────────────────────────────────────

def load_s4d_val_probs(s4d_results_dir, fold, metadata_csv, data_path,
                       face_frames_dir, device):
    """
    Load best S4D checkpoint for a fold, run inference on val split,
    return {filename: prob_vector} dict.

    NOTE: This requires the S4D codebase to be importable.
    If you've already saved per-fold val probabilities as .npz files,
    use load_s4d_val_probs_from_npz() instead (see below).
    """
    fold_dir  = os.path.join(s4d_results_dir, f'fold_{fold}')
    ckpt_path = os.path.join(fold_dir, 'checkpoint-best.pth')

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"S4D checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location='cpu')
    args_dict = ckpt.get('args', {})

    # This is the full S4D model reconstruction — requires S4D on PYTHONPATH
    # You'll need to adapt this based on your exact setup
    print(f"  Loading S4D fold {fold} from {ckpt_path}")
    print(f"  Epoch {ckpt.get('epoch', '?')}, "
          f"P={ckpt.get('acc_presence', '?'):.4f}, "
          f"S={ckpt.get('acc_salience', '?'):.4f}")

    # Import your S4D model builder
    from run_blemore_finetuning import build_model, get_args
    from blemore_dataset import (
        parse_blemore_metadata, get_fold_splits,
        BlEmoReTestDataset,
    )

    # Build model with saved args
    class ArgNamespace:
        pass
    args = ArgNamespace()
    for k, v in args_dict.items():
        setattr(args, k, v)

    model = build_model(args, device)
    model.load_state_dict(ckpt['model'], strict=True)
    model.eval()

    # Load val data
    all_samples         = parse_blemore_metadata(metadata_csv)
    _, val_samples      = get_fold_splits(all_samples, fold)

    val_dataset = BlEmoReTestDataset(
        samples=val_samples, data_path=data_path,
        num_frames=args.num_frames, sampling_rate=args.sampling_rate,
        input_size=args.input_size, short_side_size=args.short_side_size,
        num_segment=args.test_num_segment, num_crop=args.test_num_crop,
        face_frames_dir=face_frames_dir,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=16, shuffle=False, num_workers=4, pin_memory=True,
    )

    # Inference: accumulate multi-clip probs
    all_probs = defaultdict(list)
    with torch.no_grad():
        for batch in val_loader:
            videos, targets, filenames, seg_nb, crop_nb = batch
            videos = videos.to(device)
            with torch.cuda.amp.autocast():
                result = model(videos)
                if isinstance(result, (tuple, list)):
                    outputs = result[0]
                else:
                    outputs = result
            probs = F.softmax(outputs, dim=-1).cpu().numpy()
            for i, fname in enumerate(filenames):
                all_probs[fname].append(probs[i])

    # Average across clips
    return {fn: np.mean(clips, axis=0) for fn, clips in all_probs.items()}


def load_s4d_val_probs_from_npz(npz_path, fold, metadata_csv):
    """
    Alternative: load pre-saved S4D val probabilities from a .npz file.

    Use save_s4d_val_probs.py (step0) to generate these first.

    Expected npz format:
        filenames: array of filename strings
        probs: (N, 6) probability array
    """
    data = np.load(npz_path)
    filenames = data['filenames'].tolist()
    probs     = data['probs']
    return {fn: probs[i] for i, fn in enumerate(filenames)}


# ── Main fusion logic ─────────────────────────────────────────────────────────

def fuse_and_evaluate(video_probs, audio_probs, weight_video, filenames):
    """
    Fuse two probability dicts and evaluate.

    P_fused = w_v * P_video + (1 - w_v) * P_audio
    """
    weight_audio = 1.0 - weight_video

    fused_probs = []
    fused_files = []

    for fn in filenames:
        if fn in video_probs and fn in audio_probs:
            p_v = video_probs[fn]
            p_a = audio_probs[fn]
            p_f = weight_video * p_v + weight_audio * p_a
            fused_probs.append(p_f)
            fused_files.append(fn)

    if not fused_probs:
        return None

    fused_arr = np.stack(fused_probs, axis=0)
    stats = grid_search_thresholds(fused_arr, fused_files)
    return stats


def run_fusion_sweep(video_probs, audio_probs, filenames, weight_steps=21):
    """
    Sweep video weight from 0.0 to 1.0, return best weight and stats.
    """
    weights = np.linspace(0.0, 1.0, weight_steps)
    results = []

    for w_v in weights:
        stats = fuse_and_evaluate(video_probs, audio_probs, w_v, filenames)
        if stats:
            stats['weight_video'] = float(w_v)
            stats['weight_audio'] = float(1.0 - w_v)
            results.append(stats)

    # Best by val_score
    best = max(results, key=lambda x: x['val_score'])
    return results, best


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser('BlEmoRe Late Fusion')

    # ── Saved probability files (RECOMMENDED path — no model reload needed) ──
    p.add_argument('--s4d_probs_dir', type=str, default='',
                   help='Directory with per-fold s4d_val_probs_fold{N}.npz files '
                        '(from step0_save_val_probs.py). If set, skips model loading.')
    p.add_argument('--audio_probs_dir', type=str, default='',
                   help='Directory with per-fold audio_val_probs_fold{N}.npz files. '
                        'If set, skips model loading for audio.')

    # ── Model-based inference (fallback if no pre-saved probs) ────────────────
    p.add_argument('--s4d_results_dir',    type=str, default='')
    p.add_argument('--audio_results_dir',  type=str, default='')
    p.add_argument('--audio_features_npz', type=str, default='')
    p.add_argument('--data_path',          type=str, default='')
    p.add_argument('--face_frames_dir',    type=str, default='')

    # ── Common ────────────────────────────────────────────────────────────────
    p.add_argument('--metadata_csv', type=str, required=True)
    p.add_argument('--output_dir',   type=str, default='results/fusion_late')
    p.add_argument('--device',       type=str, default='cuda:0')
    p.add_argument('--weight_steps', type=int, default=21,
                   help='Number of weight values to try (21 = 0.0, 0.05, ..., 1.0)')

    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.metadata_csv)
    df['filename'] = df['filename'].str.strip()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    all_fold_results = []

    print(f"\n{'='*70}")
    print(f"BlEmoRe Late Fusion: S4D (visual) + Wav2Vec2 (audio)")
    print(f"{'='*70}")

    for fold in range(5):
        print(f"\n{'─'*70}")
        print(f"Fold {fold}")
        print(f"{'─'*70}")

        val_files = df[df['fold'] == fold]['filename'].tolist()

        # ── Load video probs ──────────────────────────────────────────────────
        if args.s4d_probs_dir:
            npz_path = os.path.join(args.s4d_probs_dir, f's4d_val_probs_fold{fold}.npz')
            video_probs = load_s4d_val_probs_from_npz(npz_path, fold, args.metadata_csv)
            print(f"  Video: loaded {len(video_probs)} probs from {npz_path}")
        elif args.s4d_results_dir:
            video_probs = load_s4d_val_probs(
                args.s4d_results_dir, fold, args.metadata_csv,
                args.data_path, args.face_frames_dir, device,
            )
            print(f"  Video: inferred {len(video_probs)} probs from S4D model")
        else:
            raise ValueError("Must provide either --s4d_probs_dir or --s4d_results_dir")

        # ── Load audio probs ──────────────────────────────────────────────────
        if args.audio_probs_dir:
            npz_path = os.path.join(args.audio_probs_dir, f'audio_val_probs_fold{fold}.npz')
            data = np.load(npz_path)
            audio_probs = {fn: data['probs'][i] for i, fn in enumerate(data['filenames'])}
            print(f"  Audio: loaded {len(audio_probs)} probs from {npz_path}")
        elif args.audio_results_dir and args.audio_features_npz:
            audio_probs = load_audio_val_probs(
                args.audio_results_dir, args.audio_features_npz,
                args.metadata_csv, fold,
            )
            print(f"  Audio: inferred {len(audio_probs)} probs from audio model")
        else:
            raise ValueError("Must provide either --audio_probs_dir or --audio_results_dir + --audio_features_npz")

        # ── Individual modality baselines ─────────────────────────────────────
        video_only = fuse_and_evaluate(video_probs, audio_probs, 1.0, val_files)
        audio_only = fuse_and_evaluate(video_probs, audio_probs, 0.0, val_files)

        print(f"\n  Video only:  P={video_only['acc_presence']:.4f}  "
              f"S={video_only['acc_salience']:.4f}  "
              f"Score={video_only['val_score']:.4f}")
        print(f"  Audio only:  P={audio_only['acc_presence']:.4f}  "
              f"S={audio_only['acc_salience']:.4f}  "
              f"Score={audio_only['val_score']:.4f}")

        # ── Fusion sweep ──────────────────────────────────────────────────────
        results, best = run_fusion_sweep(
            video_probs, audio_probs, val_files,
            weight_steps=args.weight_steps,
        )

        print(f"\n  BEST FUSION: w_video={best['weight_video']:.2f}  "
              f"w_audio={best['weight_audio']:.2f}")
        print(f"    P={best['acc_presence']:.4f}  "
              f"S={best['acc_salience']:.4f}  "
              f"Score={best['val_score']:.4f}  "
              f"α={best['alpha']:.2f}  β={best['beta']:.2f}")

        # ── Improvement over best individual ──────────────────────────────────
        best_individual = max(video_only['val_score'], audio_only['val_score'])
        improvement = best['val_score'] - best_individual
        print(f"    Improvement over best single modality: "
              f"{'+' if improvement >= 0 else ''}{improvement:.4f}")

        fold_result = {
            'fold': fold,
            'video_P': video_only['acc_presence'],
            'video_S': video_only['acc_salience'],
            'video_score': video_only['val_score'],
            'audio_P': audio_only['acc_presence'],
            'audio_S': audio_only['acc_salience'],
            'audio_score': audio_only['val_score'],
            'fused_P': best['acc_presence'],
            'fused_S': best['acc_salience'],
            'fused_score': best['val_score'],
            'best_w_video': best['weight_video'],
            'best_alpha': best['alpha'],
            'best_beta': best['beta'],
        }
        all_fold_results.append(fold_result)

        # Save per-fold details
        fold_dir = os.path.join(args.output_dir, f'fold{fold}')
        os.makedirs(fold_dir, exist_ok=True)
        with open(os.path.join(fold_dir, 'sweep_results.json'), 'w') as f:
            json.dump(results, f, indent=2)
        with open(os.path.join(fold_dir, 'best_fusion.json'), 'w') as f:
            json.dump(fold_result, f, indent=2)

    # ── Cross-fold summary ────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"CROSS-FOLD SUMMARY")
    print(f"{'='*70}")

    metrics = defaultdict(list)
    for r in all_fold_results:
        for k, v in r.items():
            if k != 'fold':
                metrics[k].append(v)

    print(f"\n  {'Metric':<20} {'Mean':>10} {'± Std':>10}")
    print(f"  {'─'*40}")
    for k in ['video_score', 'audio_score', 'fused_score',
              'fused_P', 'fused_S', 'best_w_video']:
        vals = metrics[k]
        print(f"  {k:<20} {np.mean(vals):>10.4f} {np.std(vals):>10.4f}")

    # ── Comparison table ──────────────────────────────────────────────────────
    print(f"\n  Per-fold breakdown:")
    print(f"  {'Fold':>4}  {'Video':>8}  {'Audio':>8}  {'Fused':>8}  {'w_v':>5}  {'Δ':>8}")
    print(f"  {'─'*48}")
    for r in all_fold_results:
        delta = r['fused_score'] - max(r['video_score'], r['audio_score'])
        print(f"  {r['fold']:>4}  {r['video_score']:>8.4f}  "
              f"{r['audio_score']:>8.4f}  {r['fused_score']:>8.4f}  "
              f"{r['best_w_video']:>5.2f}  {delta:>+8.4f}")

    mean_fused_P = np.mean(metrics['fused_P'])
    mean_fused_S = np.mean(metrics['fused_S'])
    mean_fused   = np.mean(metrics['fused_score'])
    mean_video   = np.mean(metrics['video_score'])
    mean_audio   = np.mean(metrics['audio_score'])

    print(f"\n  FUSION RESULT: P={mean_fused_P:.4f}±{np.std(metrics['fused_P']):.4f}  "
          f"S={mean_fused_S:.4f}±{np.std(metrics['fused_S']):.4f}  "
          f"Score={mean_fused:.4f}±{np.std(metrics['fused_score']):.4f}")
    print(f"  vs Video only: Score={mean_video:.4f}  (Δ={mean_fused - mean_video:+.4f})")
    print(f"  vs Audio only: Score={mean_audio:.4f}  (Δ={mean_fused - mean_audio:+.4f})")

    # Save summary
    summary = {
        'method': 'late_fusion_weighted_avg',
        'modalities': ['S4D_visual', 'Wav2Vec2_audio'],
        'mean_fused_P': float(mean_fused_P),
        'std_fused_P': float(np.std(metrics['fused_P'])),
        'mean_fused_S': float(mean_fused_S),
        'std_fused_S': float(np.std(metrics['fused_S'])),
        'mean_fused_score': float(mean_fused),
        'std_fused_score': float(np.std(metrics['fused_score'])),
        'mean_video_score': float(mean_video),
        'mean_audio_score': float(mean_audio),
        'per_fold': all_fold_results,
    }
    with open(os.path.join(args.output_dir, 'fusion_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Saved: {args.output_dir}/fusion_summary.json")


if __name__ == '__main__':
    main()