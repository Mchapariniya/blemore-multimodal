#!/usr/bin/env python3
"""
step6_finetune_video_transformer.py
======================================
End-to-end finetuning of TimeSformer or VideoMAE on BlEmoRe for blended emotion recognition.

Uses FULL FRAMES (no face crop) to capture body language, posture, and gestures.
This is complementary to your face-only S4D model.

Supports both models via HuggingFace:
  - TimeSformer (facebook/timesformer-base-finetuned-k600)  — 8 frames, 768-dim
  - VideoMAE    (MCG-NJU/videomae-base-finetuned-kinetics)  — 16 frames, 768-dim

Features:
  - 5-fold cross-validation (same folds as your S4D/audio pipeline)
  - Soft label training with KL divergence loss
  - Discriminative learning rates (backbone: 1e-5, head: 1e-3)
  - Multi-clip test-time augmentation
  - Saves val probs per fold for fusion
  - Early stopping with patience

Requirements:
    pip install transformers decord tqdm

Usage:
    # TimeSformer (recommended — faster, 8 frames)
    python step6_finetune_video_transformer.py \
        --model_name facebook/timesformer-base-finetuned-k600 \
        --video_dir BlEmoRe/train_videos \
        --metadata_csv BlEmoRe/train_metadata.csv \
        --output_dir results/timesformer_body \
        --epochs 30 --lr_backbone 1e-5 --lr_head 1e-3 \
        --batch_size 8 --num_frames 8 \
        --device cuda:0

    # VideoMAE alternative
    python step6_finetune_video_transformer.py \
        --model_name MCG-NJU/videomae-base-finetuned-kinetics \
        --video_dir BlEmoRe/train_videos \
        --metadata_csv BlEmoRe/train_metadata.csv \
        --output_dir results/videomae_body \
        --epochs 30 --lr_backbone 1e-5 --lr_head 1e-3 \
        --batch_size 4 --num_frames 16 \
        --device cuda:0
"""

import os
import sys
import json
import glob
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

# ── Constants ─────────────────────────────────────────────────────────────────

BLEMORE_EMOTIONS = ['ang', 'disg', 'fea', 'hap', 'sad', 'neu']
BLEMORE_EMOTION_TO_IDX = {e: i for i, e in enumerate(BLEMORE_EMOTIONS)}
NUM_CLASSES = 6
NEUTRAL_INDEX = 5


# ── Dataset ───────────────────────────────────────────────────────────────────

class BlEmoReVideoDataset(Dataset):
    """
    Dataset that loads full-frame video clips for TimeSformer/VideoMAE.
    Returns preprocessed pixel_values ready for the model.
    """

    def __init__(self, samples, video_dir, processor, num_frames=8,
                 num_clips=1, is_train=True):
        self.samples = samples
        self.video_dir = video_dir
        self.processor = processor
        self.num_frames = num_frames
        self.num_clips = num_clips
        self.is_train = is_train

        # Build video path cache
        self._video_cache = {}
        for ext in ('*.mov', '*.mp4', '*.avi', '*.MOV'):
            for path in glob.glob(os.path.join(video_dir, '**', ext), recursive=True):
                basename = os.path.splitext(os.path.basename(path))[0]
                if basename not in self._video_cache:
                    self._video_cache[basename] = path

        found = sum(1 for s in samples if s['filename'] in self._video_cache)
        print(f"  Dataset: {found}/{len(samples)} videos found "
              f"({'train' if is_train else 'val'}, {num_clips} clips)")

    def __len__(self):
        return len(self.samples) * self.num_clips

    def _find_video(self, filename):
        if filename in self._video_cache:
            return self._video_cache[filename]
        for ext in ['.mov', '.mp4', '.avi']:
            p = os.path.join(self.video_dir, filename + ext)
            if os.path.exists(p):
                return p
        return None

    def _load_frames(self, video_path, clip_idx=0):
        """Load frames from video using decord."""
        import decord
        decord.bridge.set_bridge('native')

        try:
            vr = decord.VideoReader(video_path, num_threads=1)
        except Exception:
            return None

        total = len(vr)
        if total == 0:
            return None

        n = self.num_frames

        if self.is_train:
            # Random clip sampling for training
            max_start = max(0, total - n)
            start = np.random.randint(0, max_start + 1)
        else:
            # Evenly spaced clips for validation
            if self.num_clips > 1:
                step = max((total - n) / (self.num_clips - 1), 0)
                start = int(round(clip_idx * step))
            else:
                start = max((total - n) // 2, 0)

        start = min(start, max(0, total - n))
        indices = list(range(start, min(start + n, total)))

        # Pad if needed
        while len(indices) < n:
            indices.append(indices[-1])

        frames = vr.get_batch(indices[:n]).asnumpy()  # (T, H, W, 3)
        return frames

    def __getitem__(self, idx):
        sample_idx = idx // self.num_clips
        clip_idx = idx % self.num_clips
        sample = self.samples[sample_idx]
        fname = sample['filename']

        video_path = self._find_video(fname)

        try:
            frames = self._load_frames(video_path, clip_idx) if video_path else None
        except Exception:
            frames = None

        if frames is not None:
            # Convert to list of frames for processor
            frames_list = [frames[i] for i in range(len(frames))]
            inputs = self.processor(frames_list, return_tensors="pt")
            pixel_values = inputs['pixel_values'].squeeze(0)  # (C, T, H, W) or (T, C, H, W)
        else:
            # Black frames fallback
            if 'timesformer' in str(type(self.processor)).lower() or True:
                pixel_values = torch.zeros(3, self.num_frames, 224, 224)
            else:
                pixel_values = torch.zeros(self.num_frames, 3, 224, 224)

        soft_label = torch.from_numpy(sample['soft_label']).float()
        return pixel_values, soft_label, fname, clip_idx


# ── Model wrapper ─────────────────────────────────────────────────────────────

class VideoEmotionClassifier(nn.Module):
    """
    Wraps a HuggingFace video model with a custom classification head.
    Replaces the original classification head with one for 6 BlEmoRe emotions.
    """

    def __init__(self, model_name, num_classes=6, dropout=0.3, cache_dir='hf_cache'):
        super().__init__()

        os.environ['HF_HOME'] = cache_dir
        os.environ['TRANSFORMERS_CACHE'] = cache_dir

        if 'timesformer' in model_name.lower():
            from transformers import TimesformerForVideoClassification
            base = TimesformerForVideoClassification.from_pretrained(
                model_name, cache_dir=cache_dir, ignore_mismatched_sizes=True)
            self.backbone = base.timesformer
            hidden_size = base.config.hidden_size  # 768
            self.model_type = 'timesformer'
        elif 'videomae' in model_name.lower():
            from transformers import VideoMAEForVideoClassification
            base = VideoMAEForVideoClassification.from_pretrained(
                model_name, cache_dir=cache_dir, ignore_mismatched_sizes=True)
            self.backbone = base.videomae
            hidden_size = base.config.hidden_size  # 768
            self.model_type = 'videomae'
        else:
            raise ValueError(f"Unsupported model: {model_name}")

        # Custom classification head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

        # Initialize classifier
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

        self.hidden_size = hidden_size

        n_params = sum(p.numel() for p in self.parameters()) / 1e6
        print(f"  Model: {model_name}")
        print(f"  Hidden size: {hidden_size}, Params: {n_params:.1f}M")

    def forward(self, pixel_values):
        if self.model_type == 'timesformer':
            outputs = self.backbone(pixel_values)
            # CLS token from last hidden state
            cls_output = outputs.last_hidden_state[:, 0]
        elif self.model_type == 'videomae':
            outputs = self.backbone(pixel_values)
            # Mean pool all tokens (VideoMAE doesn't have CLS token by default)
            cls_output = outputs.last_hidden_state.mean(dim=1)

        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        return logits


# ── Post-processing / evaluation ──────────────────────────────────────────────

def get_top_2_predictions(y_pred):
    y_pred = np.copy(y_pred)
    sorted_indices = np.argsort(-y_pred, axis=1)
    top_k_indices = sorted_indices[:, :2]
    mask = np.zeros_like(y_pred, dtype=bool)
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
            if len(non_neu) > 0 and vec[non_neu[0]] >= vec[NEUTRAL_INDEX]:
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
        raise ValueError
    label_dict = {l["emotion"]: round(float(l["salience"])) for l in label}
    pred_dict = {p["emotion"]: round(float(p["salience"])) for p in pred}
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


def evaluate_probs(probs_dict, alpha=0.12, beta=0.24):
    """Evaluate a dict of {filename: prob_vector}."""
    filenames = sorted(probs_dict.keys())
    probs_arr = np.stack([probs_dict[fn] for fn in filenames])
    masked = get_top_2_predictions(probs_arr)
    preds = probs2dict(masked, filenames, alpha, beta)
    p = acc_presence_total(preds)
    s = acc_salience_total(preds)
    return p, s, 0.5 * p + 0.5 * s


def grid_search_eval(probs_dict):
    """Quick grid search for best alpha/beta."""
    filenames = sorted(probs_dict.keys())
    probs_arr = np.stack([probs_dict[fn] for fn in filenames])
    masked = get_top_2_predictions(probs_arr)

    best_score = -1
    best_params = (0.12, 0.24)
    for a in np.linspace(0.05, 0.35, 10):
        for b in np.linspace(0.05, 0.35, 10):
            preds = probs2dict(masked, filenames, float(a), float(b))
            p = acc_presence_total(preds)
            s = acc_salience_total(preds)
            score = 0.5 * p + 0.5 * s
            if score > best_score:
                best_score = score
                best_params = (float(a), float(b))
                best_ps = (p, s)

    return best_params[0], best_params[1], best_ps[0], best_ps[1], best_score


# ── Metadata parsing ──────────────────────────────────────────────────────────

def parse_blemore_metadata(csv_path):
    """Parse metadata into sample dicts with soft labels."""
    samples = []
    df = pd.read_csv(csv_path)
    for _, row in df.iterrows():
        fn = str(row['filename']).strip()
        mix = int(row['mix'])
        e1 = row['emotion_1'].strip()
        e2 = (str(row.get('emotion_2', '')) or '').strip()
        e1_sal = float(row.get('emotion_1_salience') or 0)
        e2_sal = float(row.get('emotion_2_salience') or 0)

        soft_label = np.zeros(NUM_CLASSES, dtype=np.float32)
        if mix == 0:
            soft_label[BLEMORE_EMOTION_TO_IDX[e1]] = 1.0
        else:
            soft_label[BLEMORE_EMOTION_TO_IDX[e1]] = e1_sal / 100.0
            if e2 and e2 != 'nan':
                soft_label[BLEMORE_EMOTION_TO_IDX[e2]] = e2_sal / 100.0
            total = soft_label.sum()
            if total > 0:
                soft_label /= total

        samples.append({
            'filename': fn,
            'fold': int(row['fold']),
            'soft_label': soft_label,
        })
    return samples


# ── Training loop ─────────────────────────────────────────────────────────────

def train_one_epoch(model, dataloader, optimizer, scheduler, device, epoch):
    model.train()
    total_loss = 0
    n_batches = 0
    criterion = nn.KLDivLoss(reduction='batchmean')

    for batch in tqdm(dataloader, desc=f"  Train epoch {epoch+1}", leave=False):
        pixel_values, targets, fnames, clip_ids = batch
        pixel_values = pixel_values.to(device)
        targets = targets.to(device)

        logits = model(pixel_values)
        log_probs = F.log_softmax(logits, dim=-1)
        loss = criterion(log_probs, targets)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    scheduler.step()
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(model, dataloader, device):
    """Run validation with multi-clip averaging."""
    model.eval()
    all_probs = defaultdict(list)

    for batch in tqdm(dataloader, desc="  Validating", leave=False):
        pixel_values, targets, fnames, clip_ids = batch
        pixel_values = pixel_values.to(device)

        with torch.cuda.amp.autocast():
            logits = model(pixel_values)
        probs = F.softmax(logits, dim=-1).cpu().numpy()

        for i, fname in enumerate(fnames):
            all_probs[fname].append(probs[i])

    # Average across clips
    avg_probs = {fn: np.mean(clips, axis=0) for fn, clips in all_probs.items()}
    return avg_probs


def train_fold(fold, train_samples, val_samples, args, device):
    """Train one fold and return val probs."""
    print(f"\n{'─'*60}")
    print(f"Fold {fold} — Train: {len(train_samples)}, Val: {len(val_samples)}")
    print(f"{'─'*60}")

    # Load processor
    if 'timesformer' in args.model_name.lower():
        from transformers import VideoMAEImageProcessor
        processor = VideoMAEImageProcessor.from_pretrained(
            args.model_name, cache_dir=args.cache_dir)
    else:
        from transformers import VideoMAEImageProcessor
        processor = VideoMAEImageProcessor.from_pretrained(
            args.model_name, cache_dir=args.cache_dir)

    # Create datasets
    train_dataset = BlEmoReVideoDataset(
        train_samples, args.video_dir, processor,
        num_frames=args.num_frames, num_clips=1, is_train=True
    )
    val_dataset = BlEmoReVideoDataset(
        val_samples, args.video_dir, processor,
        num_frames=args.num_frames, num_clips=args.test_num_clips, is_train=False
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    # Build model
    model = VideoEmotionClassifier(
        args.model_name, NUM_CLASSES, dropout=args.dropout,
        cache_dir=args.cache_dir
    ).to(device)

    # Discriminative learning rates
    backbone_params = list(model.backbone.parameters())
    head_params = list(model.classifier.parameters())

    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': args.lr_backbone, 'weight_decay': 0.05},
        {'params': head_params, 'lr': args.lr_head, 'weight_decay': 0.01},
    ])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-7
    )

    # Training loop
    best_score = -1
    best_state = None
    best_probs = None
    no_improve = 0

    for epoch in range(args.epochs):
        avg_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device, epoch)

        # Validate
        val_probs = validate(model, val_loader, device)
        alpha, beta, pres, sal, score = grid_search_eval(val_probs)

        print(f"  Epoch {epoch+1:2d}/{args.epochs}: loss={avg_loss:.4f}  "
              f"P={pres:.4f}  S={sal:.4f}  Score={score:.4f}  "
              f"α={alpha:.2f}  β={beta:.2f}"
              f"{'  ★ BEST' if score > best_score else ''}")

        if score > best_score:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_probs = val_probs
            best_epoch = epoch
            best_metrics = (pres, sal, alpha, beta)
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= args.patience:
            print(f"  Early stopping at epoch {epoch+1} (patience={args.patience})")
            break

    # Save checkpoint
    fold_dir = os.path.join(args.output_dir, f'fold_{fold}')
    os.makedirs(fold_dir, exist_ok=True)

    pres, sal, alpha, beta = best_metrics
    ckpt = {
        'model': best_state,
        'epoch': best_epoch,
        'acc_presence': pres,
        'acc_salience': sal,
        'val_score': best_score,
        'alpha': alpha,
        'beta': beta,
        'model_name': args.model_name,
        'num_frames': args.num_frames,
        'args': vars(args),
    }
    ckpt_path = os.path.join(fold_dir, 'checkpoint-best.pth')
    torch.save(ckpt, ckpt_path)

    # Save val probs
    filenames_ordered = sorted(best_probs.keys())
    probs_arr = np.stack([best_probs[fn] for fn in filenames_ordered])
    probs_path = os.path.join(args.output_dir, f'body_val_probs_fold{fold}.npz')
    np.savez(probs_path, filenames=np.array(filenames_ordered), probs=probs_arr)

    print(f"\n  Fold {fold} BEST: epoch={best_epoch+1}, P={pres:.4f}, S={sal:.4f}, "
          f"Score={best_score:.4f}")
    print(f"  Saved: {ckpt_path}")
    print(f"  Val probs: {probs_path}")

    # Cleanup GPU
    del model
    torch.cuda.empty_cache()

    return {
        'fold': fold,
        'best_epoch': best_epoch,
        'presence': pres,
        'salience': sal,
        'score': best_score,
        'alpha': alpha,
        'beta': beta,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser('Finetune TimeSformer/VideoMAE on BlEmoRe')

    # Model
    parser.add_argument('--model_name', type=str,
                        default='facebook/timesformer-base-finetuned-k600',
                        help='HuggingFace model name')
    parser.add_argument('--num_frames', type=int, default=8,
                        help='8 for TimeSformer, 16 for VideoMAE')

    # Data
    parser.add_argument('--video_dir', type=str, required=True,
                        help='Path to training videos (e.g., BlEmoRe/train_videos)')
    parser.add_argument('--metadata_csv', type=str, required=True)

    # Training
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr_backbone', type=float, default=1e-5)
    parser.add_argument('--lr_head', type=float, default=1e-3)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--num_workers', type=int, default=4)

    # Test-time
    parser.add_argument('--test_num_clips', type=int, default=4,
                        help='Number of clips per video at test time')

    # Output
    parser.add_argument('--output_dir', type=str, default='results/timesformer_body')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--cache_dir', type=str, default='hf_cache')

    # Fold selection (run specific folds, or all)
    parser.add_argument('--folds', type=str, default='0,1,2,3,4',
                        help='Comma-separated fold numbers to train')

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    folds_to_run = [int(f) for f in args.folds.split(',')]

    print(f"\n{'='*60}")
    print(f"BlEmoRe Video Transformer Finetuning")
    print(f"{'='*60}")
    print(f"  Model: {args.model_name}")
    print(f"  Frames: {args.num_frames}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  LR backbone: {args.lr_backbone}")
    print(f"  LR head: {args.lr_head}")
    print(f"  Folds: {folds_to_run}")
    print(f"  Device: {device}")

    # Parse metadata
    all_samples = parse_blemore_metadata(args.metadata_csv)
    print(f"  Total samples: {len(all_samples)}")

    # Run folds
    all_results = []
    for fold in folds_to_run:
        train_samples = [s for s in all_samples if s['fold'] != fold]
        val_samples = [s for s in all_samples if s['fold'] == fold]

        result = train_fold(fold, train_samples, val_samples, args, device)
        all_results.append(result)

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"CROSS-VALIDATION SUMMARY")
    print(f"{'='*60}")

    scores = [r['score'] for r in all_results]
    presences = [r['presence'] for r in all_results]
    saliences = [r['salience'] for r in all_results]

    print(f"\n  Presence:  {np.mean(presences):.4f} ± {np.std(presences):.4f}")
    print(f"  Salience:  {np.mean(saliences):.4f} ± {np.std(saliences):.4f}")
    print(f"  Average:   {np.mean(scores):.4f} ± {np.std(scores):.4f}")

    print(f"\n  Per-fold:")
    for r in all_results:
        print(f"    Fold {r['fold']}: P={r['presence']:.4f}  S={r['salience']:.4f}  "
              f"Score={r['score']:.4f}  (epoch {r['best_epoch']+1})")

    # Save summary
    summary = {
        'model_name': args.model_name,
        'num_frames': args.num_frames,
        'mean_presence': float(np.mean(presences)),
        'mean_salience': float(np.mean(saliences)),
        'mean_score': float(np.mean(scores)),
        'per_fold': all_results,
        'args': vars(args),
    }
    with open(os.path.join(args.output_dir, 'training_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n  Summary saved to {args.output_dir}/training_summary.json")
    print(f"  Val probs at {args.output_dir}/body_val_probs_fold{{0..4}}.npz")

    print(f"\n  NEXT STEPS:")
    print(f"  1. Run 3-way fusion grid search:")
    print(f"     python step5c_three_way_fusion.py \\")
    print(f"       --s4d_probs_dir results/fusion_probs \\")
    print(f"       --body_probs_dir {args.output_dir} \\")
    print(f"       --audio_probs_dir results/fusion_probs \\")
    print(f"       --metadata_csv {args.metadata_csv}")


if __name__ == '__main__':
    main()