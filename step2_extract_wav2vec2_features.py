# """
# step2_extract_wav2vec2_features.py
# ===================================
# Run facebook/wav2vec2-large-robust on every .wav file and save
# the last hidden state as a per-video (T, 1024) numpy array.

# Pretrained weights:
#     from_pretrained("facebook/wav2vec2-large-robust") downloads 1.2 GB of
#     weights from HuggingFace. These are the actual pretrained transformer
#     weights — NOT a randomly initialised model.
#     The model is then FROZEN (all gradients disabled) so inference is
#     reproducible and fast.

#     On HPC clusters without internet on compute nodes:
#     Pre-download on the login node first:
#         python -c "
#         from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor
#         Wav2Vec2FeatureExtractor.from_pretrained('facebook/wav2vec2-large-robust',
#             cache_dir='/your/shared/cache')
#         Wav2Vec2Model.from_pretrained('facebook/wav2vec2-large-robust',
#             cache_dir='/your/shared/cache')
#         print('Done')
#         "
#     Then pass --cache_dir /your/shared/cache to this script.

# Why we keep the time axis:
#     Emotions evolve over time. Keeping (T, 1024) lets step3_aggregate.py
#     compute mean, std, and percentiles across frames — exactly as the
#     official BlEmoRe pipeline does for HuBERT/WavLM features.
#     T ≈ 50 frames/second (Wav2Vec2 CNN downsamples 16kHz by 320×).

# Attention mask trimming (critical):
#     When batching variable-length audio, shorter files are zero-padded.
#     Padded positions still produce non-zero transformer outputs.
#     We compute the VALID frame count from the attention mask and trim
#     before saving — otherwise aggregation statistics are polluted by
#     padding artifacts.

# Usage:
#     python step2_extract_wav2vec2_features.py \
#         --wav_dir    /path/to/audio_wav \
#         --output_dir /path/to/wav2vec2_features \
#         --device     cuda:0 \
#         --batch_size 4 \
#         --resume
#         [--cache_dir  /your/shared/hf_cache]   # for HPC without internet

# Output:
#     wav2vec2_features/
#         A18_ang_int1_ver1.npy    # shape (T_valid, 1024) float16
#         ...  (2456 .npy files, one per training video)
# """

# import os
# import argparse
# import numpy as np
# import torch
# import soundfile as sf
# from scipy.signal import resample_poly
# from math import gcd
# from pathlib import Path
# from tqdm import tqdm
# from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor

# # torchaudio is intentionally NOT imported:
# # it requires libcudart.so which may be missing even when the rest of
# # the CUDA stack works fine (common on shared HPC clusters).
# # soundfile + scipy.signal.resample_poly are pure-CPU and always work.

# MODEL_NAME = "facebook/wav2vec2-large-robust"
# TARGET_SR  = 16000   # Wav2Vec2 hard requirement
# MAX_SEC    = 30      # Clip extremely long files (BlEmoRe videos are ~5-10s)


# def wav2vec2_output_length(input_length: int) -> int:
#     """
#     Exact formula used by Wav2Vec2's CNN feature extractor.
#     Downsamples by 320× total (product of all conv strides).
#     input_length is in raw audio samples (at 16kHz).
#     """
#     return (input_length - 1) // 320 + 1


# def load_and_resample(wav_path: str) -> np.ndarray:
#     """
#     Load .wav with soundfile, resample to 16kHz mono with scipy.
#     Returns 1-D float32 numpy array (num_samples,).

#     No torchaudio — no CUDA dependency for audio loading.
#     """
#     # soundfile returns (samples, channels) or (samples,) for mono
#     data, sr = sf.read(wav_path, dtype="float32", always_2d=True)  # (T, C)

#     # To mono
#     if data.shape[1] > 1:
#         data = data.mean(axis=1)   # (T,)
#     else:
#         data = data[:, 0]          # (T,)

#     # Resample to 16kHz if needed (high-quality poly-phase filter)
#     if sr != TARGET_SR:
#         g = gcd(TARGET_SR, sr)
#         up, down = TARGET_SR // g, sr // g
#         data = resample_poly(data, up, down).astype(np.float32)

#     # Clip to MAX_SEC
#     max_samples = MAX_SEC * TARGET_SR
#     if len(data) > max_samples:
#         data = data[:max_samples]

#     return data   # (T,) float32


# @torch.no_grad()
# def extract_batch(
#     model:     Wav2Vec2Model,
#     processor: Wav2Vec2FeatureExtractor,
#     waveforms: list,        # list of 1-D np.ndarray, variable lengths
#     device:    torch.device,
# ) -> list:
#     """
#     Run one batch through frozen Wav2Vec2.
#     Returns list of np.ndarray each shape (T_valid_i, 1024) float16.

#     CRITICAL: we trim each output to its valid (non-padded) frame count
#     using the formula:  valid_frames = (valid_samples - 1) // 320 + 1
#     where valid_samples = attention_mask[i].sum().
#     """
#     inputs = processor(
#         waveforms,
#         sampling_rate=TARGET_SR,
#         return_tensors="pt",
#         padding=True,           # zero-pad shorter sequences to batch length
#         return_attention_mask=True,
#     )
#     input_values   = inputs.input_values.to(device)      # (B, T_max_samples)
#     attention_mask = inputs.attention_mask.to(device)    # (B, T_max_samples)

#     with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
#         outputs = model(
#             input_values,
#             attention_mask=attention_mask,
#             output_hidden_states=False,
#         )

#     # (B, T_max_frames, 1024) — T_max_frames ≈ T_max_samples / 320
#     hidden = outputs.last_hidden_state.cpu().float().numpy()

#     results = []
#     for i in range(hidden.shape[0]):
#         # Compute valid frame count from the original (unpadded) sample count
#         valid_samples = int(attention_mask[i].sum().item())
#         valid_frames  = wav2vec2_output_length(valid_samples)
#         valid_frames  = min(valid_frames, hidden.shape[1])   # safety clamp
#         # Trim padding, save as float16 to halve disk usage
#         results.append(hidden[i, :valid_frames, :].astype(np.float16))

#     return results


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--wav_dir",    required=True,
#                     help="Folder of .wav files from step1")
#     ap.add_argument("--output_dir", required=True,
#                     help="Where to save per-video .npy features")
#     ap.add_argument("--model_name", default=MODEL_NAME,
#                     help="HuggingFace model id (default: facebook/wav2vec2-large-robust)")
#     ap.add_argument("--cache_dir",  default=None,
#                     help="HuggingFace cache dir — set to a shared path on HPC "
#                          "so the model is downloaded once on the login node")
#     ap.add_argument("--device",     default="cuda:0")
#     ap.add_argument("--batch_size", type=int, default=4,
#                     help="Reduce if OOM. 5-second clips use ~250 frames × 1024 each.")
#     ap.add_argument("--resume",     action="store_true",
#                     help="Skip .wav files whose .npy already exists")
#     args = ap.parse_args()

#     device = torch.device(args.device if torch.cuda.is_available() else "cpu")
#     print(f"Device : {device}")

#     out_dir = Path(args.output_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)

#     # ── Load pretrained model (frozen) ────────────────────────────────────────
#     print(f"\nLoading pretrained model: {args.model_name}")
#     if args.cache_dir:
#         print(f"  HuggingFace cache: {args.cache_dir}")

#     processor = Wav2Vec2FeatureExtractor.from_pretrained(
#         args.model_name, cache_dir=args.cache_dir
#     )
#     model = Wav2Vec2Model.from_pretrained(
#         args.model_name, cache_dir=args.cache_dir
#     )
#     model.eval()
#     model.to(device)

#     # Freeze all parameters — we extract features, not fine-tune
#     for param in model.parameters():
#         param.requires_grad_(False)

#     total_params = sum(p.numel() for p in model.parameters())
#     print(f"  Parameters : {total_params/1e6:.0f}M  (all frozen)")
#     print(f"  Input      : 16kHz mono waveform")
#     print(f"  Output     : last_hidden_state  (T, 1024)  @ ~50 frames/sec")

#     # ── Build task list ───────────────────────────────────────────────────────
#     wav_files = sorted(Path(args.wav_dir).glob("*.wav"))
#     print(f"\nFound {len(wav_files)} .wav files in {args.wav_dir}")

#     tasks, skipped = [], 0
#     for wf in wav_files:
#         npy_path = out_dir / (wf.stem + ".npy")
#         if args.resume and npy_path.exists() and npy_path.stat().st_size > 0:
#             skipped += 1
#         else:
#             tasks.append(wf)

#     print(f"To process : {len(tasks)}  |  Skipped (resume): {skipped}")
#     if not tasks:
#         print("Nothing to do."); return

#     # ── Batch extraction ──────────────────────────────────────────────────────
#     failed = []
#     bs = args.batch_size

#     with tqdm(total=len(tasks), desc="Extracting Wav2Vec2 features") as bar:
#         for i in range(0, len(tasks), bs):
#             batch_paths = tasks[i : i + bs]

#             waveforms, stems = [], []
#             for wf in batch_paths:
#                 try:
#                     wav_np = load_and_resample(str(wf))
#                     waveforms.append(wav_np)
#                     stems.append(wf.stem)
#                 except Exception as e:
#                     failed.append((wf.stem, f"load error: {e}"))
#                     bar.update(1)

#             if not waveforms:
#                 continue

#             try:
#                 feats = extract_batch(model, processor, waveforms, device)
#                 for stem, feat in zip(stems, feats):
#                     np.save(str(out_dir / f"{stem}.npy"), feat)
#             except Exception as e:
#                 for stem in stems:
#                     failed.append((stem, f"inference error: {e}"))

#             bar.update(len(stems))

#     # ── Summary ───────────────────────────────────────────────────────────────
#     total_npy = len(list(out_dir.glob("*.npy")))
#     print(f"\n✓ Feature files saved : {total_npy}")
#     if failed:
#         print(f"✗ Failed ({len(failed)}):")
#         for stem, err in failed:
#             print(f"  {stem}: {err}")

#     # Spot-check
#     samples = sorted(out_dir.glob("*.npy"))[:3]
#     if samples:
#         print("\nSpot-check (first 3 files):")
#         for sp in samples:
#             x = np.load(str(sp))
#             dur_sec = x.shape[0] / 50.0   # approximate: 50 frames/sec
#             print(f"  {sp.name:45s}  shape={x.shape}  "
#                   f"dtype={x.dtype}  ~{dur_sec:.1f}s of audio")

#     print("\nNext step: python step3_aggregate_features.py ...")


# if __name__ == "__main__":
#     main()
"""
step2_extract_wav2vec2_features_v2.py
=======================================
Extract INTERMEDIATE layer features from Wav2Vec2 instead of
just the last hidden state.

Why intermediate layers are better for emotion:
    Wav2Vec2 was pretrained for ASR (speech recognition).
    Its UPPER layers (20-24) have learned to encode phonemes and
    linguistic content — exactly what ASR needs, but NOT what
    emotion recognition needs.

    Research on speech emotion recognition consistently shows:
    - Layers 6-12 of Wav2Vec2-large encode prosody and paralinguistics
    - Layers 1-5 encode low-level acoustic features (pitch, energy)
    - Layers 18-24 encode linguistic/phonetic content (ASR-optimal)

    By extracting layers 6-12 and AVERAGING them, we get a
    prosody-focused representation that is far more emotion-relevant
    than last_hidden_state alone.

    Reference: "Exploring the Role of Self-Supervised Speech Representations
    in the Context of Emotional Speech Analysis" (interspeech 2022)

Output:
    Per-video .npy files, shape (T, 1024), same format as v1.
    These replace the v1 .npy files — then run step3_aggregate_features_v2.py.

Usage:
    python step2_extract_wav2vec2_features_v2.py \
        --wav_dir    BlEmoRe/audio_wav \
        --output_dir BlEmoRe/wav2vec2_features_v2 \
        --cache_dir  hf_cache \
        --layers     6 7 8 9 10 11 12 \
        --device cuda:0 --batch_size 4 --resume

    # Then aggregate with segments:
    python step3_aggregate_features_v2.py \
        --features_dir BlEmoRe/wav2vec2_features_v2 \
        --output_npz   BlEmoRe/audio_static/wav2vec2_v2_3seg.npz \
        --n_segments 3

Layer guide for facebook/wav2vec2-large-robust (24 transformer layers):
    --layers 1 2 3 4 5       : low-level acoustics (pitch, energy) — too basic
    --layers 6 7 8 9 10 11   : prosody, rhythm, emotion  ← best for emotion
    --layers 12 13 14 15     : phoneme boundaries, stress — mixed
    --layers 18 19 20 21 22  : phonetics/ASR content — worst for emotion
    --layers 6 7 8 9 10 11 12: all prosodic layers (default)
"""

import os
import argparse
import numpy as np
import torch
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
from pathlib import Path
from tqdm import tqdm
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor

MODEL_NAME  = 'facebook/wav2vec2-large-robust'
TARGET_SR   = 16000
MAX_SEC     = 30
FEATURE_DIM = 1024   # Wav2Vec2-large hidden dim


def wav2vec2_output_length(input_length: int) -> int:
    """CNN downsamples by 320×: formula matches Wav2Vec2 exactly."""
    return (input_length - 1) // 320 + 1


def load_and_resample(wav_path: str) -> np.ndarray:
    """Load .wav → 16kHz mono float32 array. No torchaudio dependency."""
    data, sr = sf.read(wav_path, dtype='float32', always_2d=True)
    if data.shape[1] > 1:
        data = data.mean(axis=1)
    else:
        data = data[:, 0]
    if sr != TARGET_SR:
        g = gcd(TARGET_SR, sr)
        data = resample_poly(data, TARGET_SR // g, sr // g).astype(np.float32)
    return data[:MAX_SEC * TARGET_SR]


@torch.no_grad()
def extract_batch(model, processor, waveforms, layers, device):
    """
    Extract specified hidden layers, average them, trim padding.
    Returns list of (T_valid, 1024) float16 arrays.

    layers: list of ints, 1-indexed (layer 1 = first transformer block).
    """
    inputs = processor(
        waveforms, sampling_rate=TARGET_SR,
        return_tensors='pt', padding=True, return_attention_mask=True
    )
    input_values   = inputs.input_values.to(device)
    attention_mask = inputs.attention_mask.to(device)

    with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
        outputs = model(
            input_values,
            attention_mask=attention_mask,
            output_hidden_states=True,   # ← critical: need all layers
        )

    # outputs.hidden_states: tuple of (B, T, 1024), length = n_layers + 1
    # index 0 = CNN output (before transformer), index i = transformer layer i
    # We use 1-indexed layers as in the literature
    hidden_states = outputs.hidden_states   # tuple, each (B, T, 1024)

    # Average the selected layers → (B, T, 1024)
    selected = torch.stack([hidden_states[i] for i in layers], dim=0)  # (n_sel, B, T, 1024)
    averaged = selected.mean(dim=0).cpu().float().numpy()               # (B, T, 1024)

    results = []
    for i in range(averaged.shape[0]):
        valid_samples = int(attention_mask[i].sum().item())
        valid_frames  = min(wav2vec2_output_length(valid_samples), averaged.shape[1])
        results.append(averaged[i, :valid_frames, :].astype(np.float16))

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wav_dir',    required=True)
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--model_name', default=MODEL_NAME)
    ap.add_argument('--cache_dir',  default=None,
                    help='HuggingFace cache (pre-download on login node for HPC)')
    ap.add_argument('--layers',     type=int, nargs='+',
                    default=[6, 7, 8, 9, 10, 11, 12],
                    help='Which transformer layers to average (1-indexed, 1-24 for large)')
    ap.add_argument('--device',     default='cuda:0')
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--resume',     action='store_true')
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Device       : {device}')
    print(f'Layers       : {args.layers}  (averaging {len(args.layers)} layers)')
    print(f'Output dim   : (T, {FEATURE_DIM})  — same format as v1')

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f'\nLoading {args.model_name} (with all hidden states) ...')
    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        args.model_name, cache_dir=args.cache_dir)
    model = Wav2Vec2Model.from_pretrained(
        args.model_name, cache_dir=args.cache_dir)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    n_transformer_layers = model.config.num_hidden_layers
    print(f'  Model has {n_transformer_layers} transformer layers (valid range: 1-{n_transformer_layers})')

    # Validate layer indices
    for layer in args.layers:
        assert 1 <= layer <= n_transformer_layers, \
            f'Layer {layer} out of range [1, {n_transformer_layers}]'
    print(f'  Using layers: {args.layers}')

    # Build task list
    wav_files = sorted(Path(args.wav_dir).glob('*.wav'))
    print(f'\nFound {len(wav_files)} .wav files')

    tasks, skipped = [], 0
    for wf in wav_files:
        npy = out_dir / (wf.stem + '.npy')
        if args.resume and npy.exists() and npy.stat().st_size > 0:
            skipped += 1
        else:
            tasks.append(wf)
    print(f'To process: {len(tasks)}  |  Skipped: {skipped}')

    if not tasks:
        print('Nothing to do.'); return

    # Extract
    failed = []
    bs = args.batch_size
    with tqdm(total=len(tasks), desc='Extracting (intermediate layers)') as bar:
        for i in range(0, len(tasks), bs):
            batch_paths = tasks[i: i + bs]
            waveforms, stems = [], []
            for wf in batch_paths:
                try:
                    waveforms.append(load_and_resample(str(wf)))
                    stems.append(wf.stem)
                except Exception as e:
                    failed.append((wf.stem, f'load: {e}'))
                    bar.update(1)
            if not waveforms:
                continue
            try:
                feats = extract_batch(model, processor, waveforms, args.layers, device)
                for stem, feat in zip(stems, feats):
                    np.save(str(out_dir / f'{stem}.npy'), feat)
            except Exception as e:
                for stem in stems:
                    failed.append((stem, f'inference: {e}'))
            bar.update(len(stems))

    total = len(list(out_dir.glob('*.npy')))
    print(f'\n✓ Saved: {total} feature files')
    if failed:
        print(f'✗ Failed: {len(failed)}')
        for s, e in failed: print(f'  {s}: {e}')

    # Spot-check
    samples = sorted(out_dir.glob('*.npy'))[:2]
    for sp in samples:
        x = np.load(str(sp))
        print(f'  {sp.name}: shape={x.shape}  ~{x.shape[0]/50:.1f}s of audio')

    print('\nNext: python step3_aggregate_features_v2.py '
          f'--features_dir {out_dir} --n_segments 3 ...')


if __name__ == '__main__':
    main()