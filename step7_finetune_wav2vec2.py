#!/usr/bin/env python3
"""
step7_finetune_wav2vec2.py
============================
End-to-end finetuning of Wav2Vec2 for BlEmoRe blended emotion recognition.

Instead of using Wav2Vec2 as a frozen feature extractor + MLP (your current approach),
this script finetunes the ENTIRE Wav2Vec2 model on BlEmoRe audio.

This allows the model to learn emotion-specific audio patterns:
  - Voice trembling (fear)
  - Pitch changes (anger vs sadness)
  - Speaking rate (happiness vs neutral)
  - Breath patterns (disgust)

Uses HuggingFace Wav2Vec2ForSequenceClassification with:
  - Attentive pooling over time frames
  - Custom 6-class head for BlEmoRe emotions
  - Soft label training (KL divergence)
  - Discriminative learning rates
  - 5-fold cross-validation

Requirements:
    pip install transformers librosa soundfile tqdm

Usage:
    python step7_finetune_wav2vec2.py \
        --audio_dir BlEmoRe/test_audio_wav \
        --metadata_csv BlEmoRe/train_metadata.csv \
        --output_dir results/wav2vec2_finetuned \
        --epochs 20 --batch_size 8 \
        --lr_backbone 1e-5 --lr_head 1e-3 \
        --max_audio_len 10.0 \
        --device cuda:0

    # If your audio is in .wav format extracted previously:
    python step7_finetune_wav2vec2.py \
        --audio_dir BlEmoRe/audio_wav \
        --metadata_csv BlEmoRe/train_metadata.csv \
        --output_dir results/wav2vec2_finetuned \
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
SAMPLE_RATE = 16000


# ── Dataset ───────────────────────────────────────────────────────────────────

class BlEmoReAudioDataset(Dataset):
    """
    Dataset that loads audio waveforms for Wav2Vec2 finetuning.
    Handles variable-length audio with padding/truncation.
    """

    def __init__(self, samples, audio_dir, processor, max_audio_len=10.0,
                 is_train=True):
        self.samples = samples
        self.audio_dir = audio_dir
        self.processor = processor
        self.max_samples = int(max_audio_len * SAMPLE_RATE)  # 10s = 160000 samples
        self.is_train = is_train

        # Build audio path cache
        self._audio_cache = {}
        for ext in ('*.wav', '*.flac', '*.mp3'):
            for path in glob.glob(os.path.join(audio_dir, '**', ext), recursive=True):
                basename = os.path.splitext(os.path.basename(path))[0]
                if basename not in self._audio_cache:
                    self._audio_cache[basename] = path

        found = sum(1 for s in samples if s['filename'] in self._audio_cache)
        print(f"  AudioDataset: {found}/{len(samples)} audio files found "
              f"({'train' if is_train else 'val'})")

    def __len__(self):
        return len(self.samples)

    def _load_audio(self, filename):
        """Load audio waveform at 16kHz."""
        path = self._audio_cache.get(filename)
        if path is None:
            return None

        try:
            import librosa
            waveform, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
            return waveform
        except Exception as e:
            try:
                import soundfile as sf
                waveform, sr = sf.read(path)
                if sr != SAMPLE_RATE:
                    import librosa
                    waveform = librosa.resample(waveform, orig_sr=sr, target_sr=SAMPLE_RATE)
                if waveform.ndim > 1:
                    waveform = waveform.mean(axis=1)
                return waveform
            except Exception as e2:
                print(f"  Error loading {filename}: {e2}")
                return None

    def __getitem__(self, idx):
        sample = self.samples[idx]
        fname = sample['filename']

        waveform = self._load_audio(fname)

        if waveform is None:
            # Return silence
            waveform = np.zeros(self.max_samples, dtype=np.float32)

        # Truncate or pad
        if len(waveform) > self.max_samples:
            if self.is_train:
                # Random crop during training
                start = np.random.randint(0, len(waveform) - self.max_samples)
                waveform = waveform[start:start + self.max_samples]
            else:
                # Center crop during validation
                start = (len(waveform) - self.max_samples) // 2
                waveform = waveform[start:start + self.max_samples]

        # Process with Wav2Vec2 processor
        inputs = self.processor(
            waveform,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding="max_length",
            max_length=self.max_samples,
            truncation=True,
        )

        input_values = inputs.input_values.squeeze(0)  # (seq_len,)
        attention_mask = inputs.get('attention_mask', torch.ones_like(input_values)).squeeze(0)

        soft_label = torch.from_numpy(sample['soft_label']).float()
        return input_values, attention_mask, soft_label, fname


def collate_fn(batch):
    """Custom collate that handles variable length audio."""
    input_values = torch.stack([b[0] for b in batch])
    attention_mask = torch.stack([b[1] for b in batch])
    labels = torch.stack([b[2] for b in batch])
    filenames = [b[3] for b in batch]
    return input_values, attention_mask, labels, filenames


# ── Model ─────────────────────────────────────────────────────────────────────

class Wav2Vec2EmotionClassifier(nn.Module):
    """
    Wav2Vec2 with attentive pooling + classification head for emotion recognition.

    Architecture:
        Wav2Vec2 backbone → hidden states (T, 768)
        → Attentive pooling → (768,)
        → Dropout → Linear → (6,)
    """

    def __init__(self, model_name='facebook/wav2vec2-base', num_classes=6,
                 dropout=0.3, freeze_feature_extractor=True, cache_dir='hf_cache'):
        super().__init__()

        os.environ['HF_HOME'] = cache_dir
        os.environ['TRANSFORMERS_CACHE'] = cache_dir

        from transformers import Wav2Vec2Model

        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name, cache_dir=cache_dir)
        hidden_size = self.wav2vec2.config.hidden_size  # 768

        # Freeze the CNN feature extractor (first few layers)
        # This is standard practice — the CNN layers are very stable
        if freeze_feature_extractor:
            self.wav2vec2.feature_extractor._freeze_parameters()
            print("  Froze CNN feature extractor")

        # Attentive pooling: learn to weight time frames
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

        self.hidden_size = hidden_size
        n_params = sum(p.numel() for p in self.parameters()) / 1e6
        print(f"  Model: {model_name}")
        print(f"  Hidden size: {hidden_size}, Params: {n_params:.1f}M")

    def forward(self, input_values, attention_mask=None):
        # Wav2Vec2 backbone
        outputs = self.wav2vec2(
            input_values=input_values,
            attention_mask=attention_mask,
        )
        hidden_states = outputs.last_hidden_state  # (B, T, 768)

        # Attentive pooling
        attn_weights = self.attention(hidden_states)  # (B, T, 1)
        if attention_mask is not None:
            # Create mask for padded positions
            # The wav2vec2 output length differs from input length due to CNN
            output_len = hidden_states.size(1)
            if attention_mask.size(1) != output_len:
                # Downsample attention mask to match output length
                attention_mask = attention_mask[:, :output_len * (attention_mask.size(1) // output_len)]
                attention_mask = attention_mask.view(attention_mask.size(0), output_len, -1).float().mean(-1)
                attention_mask = (attention_mask > 0.5).float()

            attn_weights = attn_weights.masked_fill(
                attention_mask.unsqueeze(-1) == 0, float('-inf')
            )

        attn_weights = F.softmax(attn_weights, dim=1)  # (B, T, 1)
        pooled = (hidden_states * attn_weights).sum(dim=1)  # (B, 768)

        # Classify
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)  # (B, 6)
        return logits

    def get_backbone_params(self):
        """Return backbone (wav2vec2 transformer) parameters."""
        return list(self.wav2vec2.encoder.parameters())

    def get_head_params(self):
        """Return classification head + attention parameters."""
        return (list(self.attention.parameters()) +
                list(self.classifier.parameters()))


# ── Post-processing / evaluation (same as other scripts) ─────────────────────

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


def grid_search_eval(probs_dict):
    """Quick grid search for best alpha/beta."""
    filenames = sorted(probs_dict.keys())
    probs_arr = np.stack([probs_dict[fn] for fn in filenames])
    masked = get_top_2_predictions(probs_arr)

    best_score = -1
    best_params = (0.12, 0.24)
    best_ps = (0.0, 0.0)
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


# ── Training ──────────────────────────────────────────────────────────────────

def train_one_epoch(model, dataloader, optimizer, scheduler, device, epoch,
                    grad_accum_steps=1):
    model.train()
    total_loss = 0
    n_batches = 0
    criterion = nn.KLDivLoss(reduction='batchmean')

    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(dataloader, desc=f"  Train epoch {epoch+1}",
                                       leave=False)):
        input_values, attention_mask, targets, fnames = batch
        input_values = input_values.to(device)
        attention_mask = attention_mask.to(device)
        targets = targets.to(device)

        with torch.cuda.amp.autocast():
            logits = model(input_values, attention_mask)
            log_probs = F.log_softmax(logits, dim=-1)
            loss = criterion(log_probs, targets)
            loss = loss / grad_accum_steps

        loss.backward()

        if (step + 1) % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum_steps
        n_batches += 1

    scheduler.step()
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(model, dataloader, device):
    model.eval()
    all_probs = {}

    for batch in tqdm(dataloader, desc="  Validating", leave=False):
        input_values, attention_mask, targets, fnames = batch
        input_values = input_values.to(device)
        attention_mask = attention_mask.to(device)

        with torch.cuda.amp.autocast():
            logits = model(input_values, attention_mask)
        probs = F.softmax(logits, dim=-1).cpu().numpy()

        for i, fname in enumerate(fnames):
            all_probs[fname] = probs[i]

    return all_probs


def train_fold(fold, train_samples, val_samples, args, device):
    print(f"\n{'─'*60}")
    print(f"Fold {fold} — Train: {len(train_samples)}, Val: {len(val_samples)}")
    print(f"{'─'*60}")

    from transformers import Wav2Vec2FeatureExtractor

    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        args.model_name, cache_dir=args.cache_dir)

    # Create datasets
    train_dataset = BlEmoReAudioDataset(
        train_samples, args.audio_dir, processor,
        max_audio_len=args.max_audio_len, is_train=True
    )
    val_dataset = BlEmoReAudioDataset(
        val_samples, args.audio_dir, processor,
        max_audio_len=args.max_audio_len, is_train=False
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
        collate_fn=collate_fn, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        collate_fn=collate_fn
    )

    # Build model
    model = Wav2Vec2EmotionClassifier(
        args.model_name, NUM_CLASSES, dropout=args.dropout,
        freeze_feature_extractor=True, cache_dir=args.cache_dir
    ).to(device)

    # Discriminative learning rates
    backbone_params = model.get_backbone_params()
    head_params = model.get_head_params()

    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': args.lr_backbone, 'weight_decay': 0.01},
        {'params': head_params, 'lr': args.lr_head, 'weight_decay': 0.01},
    ])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-7
    )

    # Gradient accumulation for effective larger batch size
    grad_accum = max(1, args.effective_batch_size // args.batch_size)
    if grad_accum > 1:
        print(f"  Gradient accumulation: {grad_accum} steps "
              f"(effective batch size: {args.batch_size * grad_accum})")

    # Training loop
    best_score = -1
    best_state = None
    best_probs = None
    no_improve = 0

    for epoch in range(args.epochs):
        avg_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, device, epoch,
            grad_accum_steps=grad_accum
        )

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
        'max_audio_len': args.max_audio_len,
        'args': vars(args),
    }
    ckpt_path = os.path.join(fold_dir, 'checkpoint-best.pth')
    torch.save(ckpt, ckpt_path)

    # Save val probs
    filenames_ordered = sorted(best_probs.keys())
    probs_arr = np.stack([best_probs[fn] for fn in filenames_ordered])
    probs_path = os.path.join(args.output_dir, f'audio_ft_val_probs_fold{fold}.npz')
    np.savez(probs_path, filenames=np.array(filenames_ordered), probs=probs_arr)

    print(f"\n  Fold {fold} BEST: epoch={best_epoch+1}, P={pres:.4f}, S={sal:.4f}, "
          f"Score={best_score:.4f}")
    print(f"  Saved: {ckpt_path}")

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
    parser = argparse.ArgumentParser('Finetune Wav2Vec2 on BlEmoRe')

    # Model
    parser.add_argument('--model_name', type=str,
                        default='facebook/wav2vec2-base',
                        help='HuggingFace model name')

    # Data
    parser.add_argument('--audio_dir', type=str, required=True,
                        help='Path to audio .wav files')
    parser.add_argument('--metadata_csv', type=str, required=True)
    parser.add_argument('--max_audio_len', type=float, default=10.0,
                        help='Max audio length in seconds (truncate/pad)')

    # Training
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--effective_batch_size', type=int, default=32,
                        help='Uses gradient accumulation if > batch_size')
    parser.add_argument('--lr_backbone', type=float, default=1e-5)
    parser.add_argument('--lr_head', type=float, default=1e-3)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)

    # Output
    parser.add_argument('--output_dir', type=str, default='results/wav2vec2_finetuned')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--cache_dir', type=str, default='hf_cache')

    # Fold selection
    parser.add_argument('--folds', type=str, default='0,1,2,3,4')

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    folds_to_run = [int(f) for f in args.folds.split(',')]

    print(f"\n{'='*60}")
    print(f"BlEmoRe Wav2Vec2 Finetuning")
    print(f"{'='*60}")
    print(f"  Model: {args.model_name}")
    print(f"  Max audio: {args.max_audio_len}s")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch: {args.batch_size} (effective: {args.effective_batch_size})")
    print(f"  LR backbone: {args.lr_backbone}")
    print(f"  LR head: {args.lr_head}")
    print(f"  Folds: {folds_to_run}")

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

    # Summary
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

    # Compare with frozen features
    print(f"\n  Compare with your frozen Wav2Vec2 + MLP:")
    print(f"  Frozen:     P≈0.294  S≈0.120  Avg≈0.207")
    print(f"  Finetuned:  P={np.mean(presences):.3f}  S={np.mean(saliences):.3f}  "
          f"Avg={np.mean(scores):.3f}")

    summary = {
        'model_name': args.model_name,
        'mean_presence': float(np.mean(presences)),
        'mean_salience': float(np.mean(saliences)),
        'mean_score': float(np.mean(scores)),
        'per_fold': all_results,
    }
    with open(os.path.join(args.output_dir, 'training_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n  Val probs at {args.output_dir}/audio_ft_val_probs_fold{{0..4}}.npz")
    print(f"\n  NEXT: Run 3-way fusion with finetuned audio:")
    print(f"  python step5c_three_way_fusion.py \\")
    print(f"    --s4d_probs_dir results/fusion_probs \\")
    print(f"    --body_probs_dir results/timesformer_body \\")
    print(f"    --audio_probs_dir {args.output_dir} \\")
    print(f"    --metadata_csv {args.metadata_csv}")
    print(f"  (Note: rename audio_ft_val_probs_fold*.npz to audio_val_probs_fold*.npz)")


if __name__ == '__main__':
    main()