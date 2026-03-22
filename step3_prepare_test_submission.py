#!/usr/bin/env python3
"""
step3_prepare_test_submission.py
=================================
Complete pipeline to generate the final test submission for BlEmoRe.

This script handles the ENTIRE test pipeline:
  1. Extract audio (.wav) from test videos
  2. Extract Wav2Vec2 features from test audio
  3. Aggregate features into static representations
  4. Run audio MLP ensemble (5 folds) on test features
  5. Run S4D video ensemble (5 folds) on test videos
  6. Fuse probabilities with optimal weight
  7. Apply thresholds → generate submission.json

You can run individual steps or the full pipeline.

Usage (individual steps):
    # Step A: Extract audio from test videos
    python step3_prepare_test_submission.py --step extract_audio \
        --test_video_dir BlEmoRe/test_videos \
        --test_audio_dir BlEmoRe/test_audio_wav

    # Step B: Extract Wav2Vec2 features (needs GPU)
    python step3_prepare_test_submission.py --step extract_features \
        --test_audio_dir BlEmoRe/test_audio_wav \
        --test_features_dir BlEmoRe/test_wav2vec2_features \
        --device cuda:0

    # Step C: Aggregate features
    python step3_prepare_test_submission.py --step aggregate_features \
        --test_features_dir BlEmoRe/test_wav2vec2_features \
        --test_features_npz BlEmoRe/test_audio_static/wav2vec2_test.npz

    # Step D: Audio ensemble inference
    python step3_prepare_test_submission.py --step audio_inference \
        --audio_results_dir results/wav2vec2_v2_best/mlp_1024 \
        --train_features_npz BlEmoRe/audio_static/wav2vec2_v2_3seg.npz \
        --test_features_npz BlEmoRe/test_audio_static/wav2vec2_test.npz \
        --metadata_csv BlEmoRe/train_metadata.csv \
        --output_dir results/fusion_probs

    # Step E: S4D ensemble inference (needs GPU)
    python step3_prepare_test_submission.py --step s4d_inference \
        --s4d_results_dir results/blemore_s4d_v2 \
        --test_video_dir BlEmoRe/test_videos \
        --test_face_frames_dir BlEmoRe/test_face_frames \
        --metadata_csv BlEmoRe/train_metadata.csv \
        --output_dir results/fusion_probs \
        --device cuda:0

    # Step F: Fuse and generate submission
    python step3_prepare_test_submission.py --step fuse \
        --s4d_test_probs results/fusion_probs/s4d_test_probs.npz \
        --audio_test_probs results/fusion_probs/audio_test_probs.npz \
        --submission_template data/submission_template.json \
        --weight_video 0.70 \
        --alpha 0.14 --beta 0.19 \
        --output_path submission.json
"""

import os
import sys
import json
import glob
import argparse
import subprocess
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict
from sklearn.preprocessing import StandardScaler

NUM_CLASSES = 6
BLEMORE_EMOTIONS = ['ang', 'disg', 'fea', 'hap', 'sad', 'neu']
NEUTRAL_INDEX = 5


# ══════════════════════════════════════════════════════════════════════════════
# STEP A: Extract audio from test videos
# ══════════════════════════════════════════════════════════════════════════════

def extract_audio(test_video_dir, test_audio_dir):
    """
    Extract .wav audio from test .mov videos using ffmpeg.
    Resamples to 16kHz mono (required by Wav2Vec2).
    """
    os.makedirs(test_audio_dir, exist_ok=True)

    video_files = sorted(
        glob.glob(os.path.join(test_video_dir, '*.mov')) +
        glob.glob(os.path.join(test_video_dir, '*.mp4'))
    )

    print(f"Found {len(video_files)} test videos in {test_video_dir}")

    for vf in video_files:
        stem = Path(vf).stem
        wav_path = os.path.join(test_audio_dir, f'{stem}.wav')

        if os.path.exists(wav_path):
            continue

        cmd = [
            'ffmpeg', '-i', vf,
            '-ac', '1',           # mono
            '-ar', '16000',       # 16kHz
            '-vn',                # no video
            '-y',                 # overwrite
            wav_path
        ]

        try:
            subprocess.run(cmd, capture_output=True, check=True)
        except subprocess.CalledProcessError as e:
            print(f"  ERROR extracting {stem}: {e.stderr.decode()[:200]}")
            continue

    n_wav = len(glob.glob(os.path.join(test_audio_dir, '*.wav')))
    print(f"Extracted {n_wav} .wav files → {test_audio_dir}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP B: Extract Wav2Vec2 features
# ══════════════════════════════════════════════════════════════════════════════

def extract_wav2vec2_features(test_audio_dir, test_features_dir, device='cuda:0',
                               layers=None, cache_dir='hf_cache'):
    """
    Extract Wav2Vec2 features from test audio.

    NOTE: This is a simplified version. If you used a custom extraction script
    (step2_extract_wav2vec2_features_v2.py) for training, use that SAME script
    for test to ensure feature consistency. Just point it to test_audio_dir.

    E.g.:
        python step2_extract_wav2vec2_features_v2.py \
            --wav_dir BlEmoRe/test_audio_wav \
            --output_dir BlEmoRe/test_wav2vec2_features \
            --layers 6 7 8 9 10 11 12 \
            --cache_dir hf_cache --device cuda:0 --batch_size 4
    """
    print("\n" + "="*60)
    print("IMPORTANT: Use your SAME feature extraction script!")
    print("="*60)
    print(f"""
Run this command (adjust paths as needed):

    python step2_extract_wav2vec2_features_v2.py \\
        --wav_dir {test_audio_dir} \\
        --output_dir {test_features_dir} \\
        --layers 6 7 8 9 10 11 12 \\
        --cache_dir {cache_dir} --device {device} --batch_size 4

Then run step 'aggregate_features' next.
""")


# ══════════════════════════════════════════════════════════════════════════════
# STEP C: Aggregate features
# ══════════════════════════════════════════════════════════════════════════════

def aggregate_features(test_features_dir, test_features_npz, n_segments=3):
    """
    Aggregate per-frame features into static representation.

    NOTE: Use your SAME aggregation script for consistency.

    E.g.:
        python step3_aggregate_features_v2.py \
            --features_dir BlEmoRe/test_wav2vec2_features \
            --output_npz BlEmoRe/test_audio_static/wav2vec2_test.npz \
            --n_segments 3
    """
    print("\n" + "="*60)
    print("IMPORTANT: Use your SAME aggregation script!")
    print("="*60)
    print(f"""
Run this command:

    python step3_aggregate_features_v2.py \\
        --features_dir {test_features_dir} \\
        --output_npz {test_features_npz} \\
        --n_segments {n_segments}

Then run step 'audio_inference' next.
""")


# ══════════════════════════════════════════════════════════════════════════════
# STEP D: Audio MLP ensemble inference on test set
# ══════════════════════════════════════════════════════════════════════════════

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


def audio_ensemble_inference(audio_results_dir, train_features_npz,
                              test_features_npz, metadata_csv, output_dir):
    """
    Ensemble 5 fold audio models on test set.
    Each fold model uses its OWN scaler (fit on its training split).

    For proper scaling of test features, each fold's scaler was trained
    on that fold's training data (4/5 of all data). We apply each fold's
    scaler independently, predict, then average the 5 probability vectors.
    """
    import pandas as pd

    os.makedirs(output_dir, exist_ok=True)

    # Load test features
    test_data  = np.load(test_features_npz)
    X_test     = test_data['X'].astype(np.float32)
    test_files = test_data['filenames'].tolist()

    print(f"Test features: {X_test.shape} ({len(test_files)} samples)")

    # We need train features to reconstruct per-fold scalers
    # But the checkpoint already saves scaler_mean and scaler_scale!
    all_fold_probs = []

    for fold in range(5):
        ckpt_path = os.path.join(audio_results_dir, f'fold{fold}', 'checkpoint_best.pth')
        if not os.path.exists(ckpt_path):
            print(f"  WARNING: {ckpt_path} not found, skipping fold {fold}")
            continue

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

        # Scale test features with this fold's scaler
        X_scaled = scaler.transform(X_test)

        with torch.no_grad():
            probs = model(torch.tensor(X_scaled, dtype=torch.float32)).numpy()

        all_fold_probs.append(probs)
        print(f"  Fold {fold}: epoch={ckpt.get('epoch','?')}, "
              f"val_score={ckpt.get('val_score','?'):.4f}")

    # Average across folds
    avg_probs = np.mean(all_fold_probs, axis=0)

    out_path = os.path.join(output_dir, 'audio_test_probs.npz')
    np.savez(out_path, filenames=np.array(test_files), probs=avg_probs)
    print(f"\nSaved audio test probs ({len(test_files)} samples) → {out_path}")
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
# STEP E: S4D video ensemble inference on test set
# ══════════════════════════════════════════════════════════════════════════════

def s4d_ensemble_inference(s4d_results_dir, test_video_dir, test_face_frames_dir,
                            metadata_csv, output_dir, device='cuda:0'):
    """
    Ensemble 5 S4D fold models on test set.

    Processes ONE FOLD AT A TIME to avoid OOM:
      1. Create model architecture (no pretrained base loading)
      2. Load finetuned state_dict directly
      3. Run inference
      4. Delete model, clear GPU
      5. Next fold
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    os.makedirs(output_dir, exist_ok=True)

    # Build test sample list from the video directory
    test_samples = []
    video_files = sorted(
        glob.glob(os.path.join(test_video_dir, '**', '*.mov'), recursive=True) +
        glob.glob(os.path.join(test_video_dir, '**', '*.mp4'), recursive=True)
    )

    for vf in video_files:
        stem = Path(vf).stem
        test_samples.append({
            'filename': stem,
            'video_id': stem.split('_')[0] if '_' in stem else stem,
            'emotion_1': 'ang',  # dummy — not used for inference
            'emotion_2': '',
            'emotion_1_salience': 0.0,
            'emotion_2_salience': 0.0,
            'mix': 0,
            'fold': -1,
            'soft_label': np.zeros(NUM_CLASSES, dtype=np.float32),
            'blemore_label': [{'emotion': 'ang', 'salience': 100.0}],
        })

    print(f"Found {len(test_samples)} test videos")

    if not test_samples:
        print("ERROR: No test videos found!")
        return None

    # Import S4D modules
    try:
        from run_blemore_finetuning import build_model
        from blemore_dataset import BlEmoReTestDataset
    except ImportError:
        print("ERROR: Cannot import S4D modules. Set PYTHONPATH correctly.")
        print("  export PYTHONPATH=$PYTHONPATH:/path/to/S4D/finetune/s4d:/path/to/your/code")
        return None

    all_fold_probs = defaultdict(list)  # fname → list of 5 prob vectors

    for fold in range(5):
        fold_dir  = os.path.join(s4d_results_dir, f'fold_{fold}')
        ckpt_path = os.path.join(fold_dir, 'checkpoint-best.pth')

        if not os.path.exists(ckpt_path):
            print(f"  WARNING: {ckpt_path} not found, skipping fold {fold}")
            continue

        print(f"\n  Loading fold {fold}...")
        ckpt = torch.load(ckpt_path, map_location='cpu')
        args_dict = ckpt.get('args', {})

        # Reconstruct args
        class ArgNamespace:
            pass
        model_args = ArgNamespace()
        for k, v in args_dict.items():
            setattr(model_args, k, v)

        # CRITICAL: Don't load pretrained base → just build architecture + load finetuned weights
        # Override finetune path to empty so build_model skips pretrained loading
        model_args.finetune = ''  # ← THIS prevents OOM from loading base weights

        model = build_model(model_args, device)

        # Now load the finetuned weights
        msg = model.load_state_dict(ckpt['model'], strict=False)
        print(f"  Loaded fold {fold}: epoch={ckpt.get('epoch','?')}, "
              f"missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}")
        model.eval()

        # Build test dataset
        test_dataset = BlEmoReTestDataset(
            samples=test_samples,
            data_path=test_video_dir,
            num_frames=getattr(model_args, 'num_frames', 16),
            sampling_rate=getattr(model_args, 'sampling_rate', 4),
            input_size=getattr(model_args, 'input_size', 160),
            short_side_size=getattr(model_args, 'short_side_size', 160),
            num_segment=getattr(model_args, 'test_num_segment', 2),
            num_crop=getattr(model_args, 'test_num_crop', 2),
            face_frames_dir=test_face_frames_dir or None,
        )

        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=8, shuffle=False, num_workers=2, pin_memory=True,
        )

        # Inference
        clip_probs = defaultdict(list)
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                videos, targets, filenames, seg_nb, crop_nb = batch
                videos = videos.to(device)
                with torch.cuda.amp.autocast():
                    result = model(videos)
                    outputs = result[0] if isinstance(result, (tuple, list)) else result
                probs = F.softmax(outputs, dim=-1).cpu().numpy()
                for i, fname in enumerate(filenames):
                    clip_probs[fname].append(probs[i])

                if (batch_idx + 1) % 50 == 0:
                    print(f"    Batch {batch_idx+1}/{len(test_loader)}")

        # Average across clips for this fold
        for fname, clips in clip_probs.items():
            avg = np.mean(clips, axis=0)
            all_fold_probs[fname].append(avg)

        print(f"  Fold {fold}: {len(clip_probs)} test samples processed")

        # Free GPU memory
        del model
        torch.cuda.empty_cache()

    # Average across folds
    filenames_ordered = sorted(all_fold_probs.keys())
    avg_probs = np.stack([np.mean(all_fold_probs[fn], axis=0) for fn in filenames_ordered])

    out_path = os.path.join(output_dir, 's4d_test_probs.npz')
    np.savez(out_path, filenames=np.array(filenames_ordered), probs=avg_probs)
    print(f"\nSaved S4D test probs ({len(filenames_ordered)} samples) → {out_path}")
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
# STEP F: Fuse and generate submission
# ══════════════════════════════════════════════════════════════════════════════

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
            if non_neu and vec[non_neu[0]] >= vec[NEUTRAL_INDEX]:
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


def fuse_and_submit(s4d_test_probs_path, audio_test_probs_path,
                     submission_template_path, weight_video, alpha, beta,
                     output_path):
    """
    Fuse test probabilities and generate submission.json.
    """
    # Load probs
    s4d_data   = np.load(s4d_test_probs_path)
    audio_data = np.load(audio_test_probs_path)

    s4d_lookup   = {fn: s4d_data['probs'][i]   for i, fn in enumerate(s4d_data['filenames'])}
    audio_lookup = {fn: audio_data['probs'][i]  for i, fn in enumerate(audio_data['filenames'])}

    # Get test filenames from submission template
    with open(submission_template_path, 'r') as f:
        template = json.load(f)
    test_mov_files = list(template['predictions'].keys())

    weight_audio = 1.0 - weight_video

    print(f"\nFusing {len(test_mov_files)} test samples")
    print(f"  Weight: video={weight_video:.2f}, audio={weight_audio:.2f}")
    print(f"  Thresholds: alpha={alpha:.4f}, beta={beta:.4f}")
    print(f"  S4D probs available: {len(s4d_lookup)}")
    print(f"  Audio probs available: {len(audio_lookup)}")

    fused_probs = []
    fused_stems = []
    n_both = n_video_only = n_audio_only = n_missing = 0

    for mov_file in test_mov_files:
        stem = mov_file.replace('.mov', '')

        p_v = s4d_lookup.get(stem)
        p_a = audio_lookup.get(stem)

        if p_v is not None and p_a is not None:
            p_f = weight_video * p_v + weight_audio * p_a
            n_both += 1
        elif p_v is not None:
            p_f = p_v
            n_video_only += 1
        elif p_a is not None:
            p_f = p_a
            n_audio_only += 1
        else:
            # Fallback: uniform distribution → will predict most common single emotion
            p_f = np.ones(NUM_CLASSES) / NUM_CLASSES
            n_missing += 1

        fused_probs.append(p_f)
        fused_stems.append(stem)

    print(f"  Both modalities: {n_both}")
    if n_video_only: print(f"  Video only: {n_video_only}")
    if n_audio_only: print(f"  Audio only: {n_audio_only}")
    if n_missing:    print(f"  Missing both: {n_missing}")

    fused_arr = np.stack(fused_probs, axis=0)
    masked    = get_top_2_predictions(fused_arr)
    pred_dict = probs2dict(masked, fused_stems, alpha, beta)

    # Build submission
    submission = {"predictions": {}}
    for stem, mov_file in zip(fused_stems, test_mov_files):
        if stem in pred_dict:
            submission["predictions"][mov_file] = pred_dict[stem]
        else:
            # Should not happen, but fallback
            submission["predictions"][mov_file] = [{"emotion": "sad", "salience": 100.0}]

    # Verify all template keys are present
    missing = set(test_mov_files) - set(submission["predictions"].keys())
    if missing:
        print(f"  WARNING: {len(missing)} template keys missing from submission!")

    with open(output_path, 'w') as f:
        json.dump(submission, f, indent=4)

    # Stats
    n_single = sum(1 for v in submission["predictions"].values() if len(v) == 1)
    n_blend  = sum(1 for v in submission["predictions"].values() if len(v) == 2)
    print(f"\nSubmission saved: {output_path}")
    print(f"  Total: {len(submission['predictions'])} predictions")
    print(f"  Single emotion: {n_single}  ({100*n_single/len(submission['predictions']):.1f}%)")
    print(f"  Blend (2 emo):  {n_blend}  ({100*n_blend/len(submission['predictions']):.1f}%)")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser('BlEmoRe Test Submission Pipeline')
    p.add_argument('--step', required=True,
                   choices=['extract_audio', 'extract_features', 'aggregate_features',
                            'audio_inference', 's4d_inference', 'fuse', 'all_audio', 'all'])

    # Paths
    p.add_argument('--test_video_dir',       type=str, default='')
    p.add_argument('--test_audio_dir',       type=str, default='')
    p.add_argument('--test_features_dir',    type=str, default='')
    p.add_argument('--test_features_npz',    type=str, default='')
    p.add_argument('--train_features_npz',   type=str, default='')
    p.add_argument('--test_face_frames_dir', type=str, default='')
    p.add_argument('--audio_results_dir',    type=str, default='')
    p.add_argument('--s4d_results_dir',      type=str, default='')
    p.add_argument('--metadata_csv',         type=str, default='')
    p.add_argument('--output_dir',           type=str, default='results/fusion_probs')
    p.add_argument('--submission_template',  type=str, default='')

    # Fusion params (from step1 results)
    p.add_argument('--s4d_test_probs',   type=str, default='')
    p.add_argument('--audio_test_probs', type=str, default='')
    p.add_argument('--weight_video',     type=float, default=0.70)
    p.add_argument('--alpha',            type=float, default=0.14)
    p.add_argument('--beta',             type=float, default=0.19)
    p.add_argument('--output_path',      type=str, default='submission.json')

    p.add_argument('--device',   type=str, default='cuda:0')
    p.add_argument('--n_segments', type=int, default=3)

    args = p.parse_args()

    if args.step == 'extract_audio':
        extract_audio(args.test_video_dir, args.test_audio_dir)

    elif args.step == 'extract_features':
        extract_wav2vec2_features(args.test_audio_dir, args.test_features_dir,
                                   args.device)

    elif args.step == 'aggregate_features':
        aggregate_features(args.test_features_dir, args.test_features_npz,
                           args.n_segments)

    elif args.step == 'audio_inference':
        audio_ensemble_inference(
            args.audio_results_dir, args.train_features_npz,
            args.test_features_npz, args.metadata_csv, args.output_dir,
        )

    elif args.step == 's4d_inference':
        s4d_ensemble_inference(
            args.s4d_results_dir, args.test_video_dir, args.test_face_frames_dir,
            args.metadata_csv, args.output_dir, args.device,
        )

    elif args.step == 'fuse':
        fuse_and_submit(
            args.s4d_test_probs, args.audio_test_probs,
            args.submission_template, args.weight_video,
            args.alpha, args.beta, args.output_path,
        )

    elif args.step == 'all_audio':
        # Run steps A → C → D
        print("="*60 + "\nStep A: Extract audio\n" + "="*60)
        extract_audio(args.test_video_dir, args.test_audio_dir)
        print("\n" + "="*60 + "\nStep B+C: Extract & aggregate features\n" + "="*60)
        extract_wav2vec2_features(args.test_audio_dir, args.test_features_dir, args.device)
        aggregate_features(args.test_features_dir, args.test_features_npz, args.n_segments)


if __name__ == '__main__':
    main()