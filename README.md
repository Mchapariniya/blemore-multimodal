# BLEMORE multimodal ensemble (FG 2026)

This repository contains the **research code** accompanying the paper *Foundation Model Embeddings Meet Blended Emotions: A Multimodal Fusion Approach for the BLEMORE Challenge* (FG 2026). It implements the main components described in the paper: **S4D-ViTMoE** (face, soft-label KL training), **layer-selective frozen Wav2Vec2** + MLP, **TimeSformer / VideoMAE** body encoders, **MLPs on organizer baselines** (HiCMAE, WavLM, ImageBind, CLIP, DINOv2, DINOv3, VideoSwin), **Gemini Embedding 2.0** extraction + MLP (via API), and **weighted late fusion** with **α / β** post-processing.

> **After you create the public GitHub repository**, replace the placeholder in the paper’s “Code” line with your actual URL, for example:  
> `https://github.com/<your-org>/blemore-multimodal`

---

## Repository layout

```text
published_version/
  README.md
  requirements.txt
  config.py
  blemore_dataset.py          # Video / face-frame datasets, soft labels
  blemore_accuracy.py         # ACC_presence, ACC_salience
  blemore_postprocessing.py    # α/β grid search, probs → submission dict
  engine_blemore.py            # S4D training loop, KL loss
  run_blemore_finetuning.py   # Main S4D script (set S4D_PATH)
  run_blemore_5fold.sh        # SLURM example
  aggregate_results.py
  preprocess_blemore_faces.py
  prepare_blemore_data.py
  step1_extract_audio.py
  step2_extract_wav2vec2_features.py
  step3_aggregate_features.py
  step4_train_audio_mlp_v2.py
  step5_summarize_results.py
  step6_finetune_video_transformer.py   # saves body_val_probs_fold*.npz — rename per model
  step7_finetune_wav2vec2.py           # optional E2E audio ablation
  step0_save_val_probs.py
  step0b_save_test_probs.py
  step1_late_fusion.py                 # two-modality S4D + audio
  step3_prepare_test_submission.py
  train_preextracted_models.py
  ensemble_fusion.py
  extract_gemini_embeddings.py
  pack_gemini_embeddings.py
  threshold_stability.py
  configs/paper_ensemble_weights.json
```

---

## What is included vs. excluded

| Included (this folder) | Not shipped here (omitted on purpose) |
|--------------------------|----------------------------------------|
| S4D finetuning on BLEMORE (`run_blemore_finetuning.py`, KL loss, 5-fold) | Full **S4D** upstream repo — clone separately (see below) |
| Face crops (`preprocess_blemore_faces.py`) | Internal cluster paths, one-off diagnostics, CREMA-D / AffectNet scripts |
| Audio: WAV → Wav2Vec2 layers 6–12 → aggregate → MLP | OpenSMILE and other exploratory audio experiments |
| Body: HuggingFace TimeSformer / VideoMAE finetuning | Older fusion prototypes (`ensemble_fusion2`, etc.) |
| Pre-extracted baseline MLPs (`train_preextracted_models.py`) | Competition server submission files / private test labels |
| Multi-model fusion + threshold search (`ensemble_fusion.py`) | Full training logs and checkpoints (too large for git) |
| Threshold instability analysis (`threshold_stability.py`) | |

Reproducing the **exact** competition test score (e.g. Score = 0.279) additionally requires the **official test set**, **API access for Gemini**, and **pre-extracted baseline feature files** from the challenge organizers; see **Data & models**.

---

## Data & models

### BLEMORE dataset

- **Paper / challenge**: [BLEMORE](https://arxiv.org/abs/2601.13225) — blended emotions with relative salience.
- **Training data**: 2,456 clips, **5-fold actor-disjoint CV** (`fold` column in `train_metadata.csv`).
- Obtain videos and metadata through the **official challenge / Zenodo** channel referenced in the competition materials (see the dataset paper for the persistent link).

Expected layout (example):

```text
BlEmoRe/
  train_metadata.csv
  train_videos/          # or part_XX/ trees — use prepare_blemore_data.py if needed
  pre_extracted_train_data/   # organizer baselines: HiCMAE, WavLM, …
  pre_extracted_test_data/    # for test-time MLPs (when available)
  audio_wav/             # produced by step1_extract_audio.py
```

### S4D pretrained checkpoint

1. Clone **S4D**: `git clone https://github.com/MSA-LMC/S4D.git`
2. Download **ViT-MoE** pretraining from [HuggingFace S4D](https://huggingface.co/cyinen/S4D), e.g.  
   `vit_base_voxceleb2+affectnet_100.pt`  
   Place it under your S4D tree (e.g. `finetune/checkpoints/pretrain/...`).

Set `PYTHONPATH` to include `S4D`, `S4D/finetune`, and `S4D/finetune/s4d`, plus this repo root (see `run_blemore_5fold.sh`).

### HuggingFace models (audio / body)

- **Wav2Vec2**: `facebook/wav2vec2-large-robust` (frozen, intermediate layers **6–12**).
- **TimeSformer** (example): `facebook/timesformer-base-finetuned-k600`.
- **VideoMAE** (example): `MCG-NJU/videomae-base-finetuned-kinetics`.

### Gemini Embedding 2.0

- Requires a **Gemini API key** (`GEMINI_API_KEY` or `GOOGLE_API_KEY`).
- Use `extract_gemini_embeddings.py` with model **`gemini-embedding-2-preview`** (see [Google AI Embeddings docs](https://ai.google.dev/gemini-api/docs/embeddings)).
- Pack embeddings for training: `pack_gemini_embeddings.py` → `.npz`, then train an MLP with **`step4_train_audio_mlp_v2.py`** (same soft-label KL setup as audio; adjust hidden sizes if needed).

---

## Environment

```bash
conda create -n blemore python=3.10 -y
conda activate blemore
pip install -r requirements.txt
# Install S4D dependencies from the S4D repository README in addition to the above.
export S4D_PATH=/path/to/S4D
export PYTHONPATH="${S4D_PATH}:${S4D_PATH}/finetune:${S4D_PATH}/finetune/s4d:$(pwd):${PYTHONPATH}"
```

You also need **ffmpeg** on `PATH` for audio extraction and Gemini clip trimming.

---

## End-to-end pipeline (overview)

### 1) Face pipeline — S4D-ViTMoE

1. Optional: `prepare_blemore_data.py` — unify videos under `train_videos/`.
2. `preprocess_blemore_faces.py` — MTCNN face crops, **160×160**, aligned (matches paper).
3. `run_blemore_finetuning.py` — 5-fold training, **KL loss** on soft labels, MoE adapters + head trained (see script defaults and paper: e.g. **16 frames**, **sampling_rate 4**, **test_num_segment 2**, **test_num_crop 2** for eval).
4. `aggregate_results.py` — aggregate CV metrics.

Paper hyperparameters (see paper Section IV): S4D **100 epochs**, batch **16**, lr **1e-4** cosine; adjust flags if you match the paper exactly (your local `run_blemore_5fold.sh` may differ — align flags with the paper when reproducing Table I).

### 2) Audio — frozen Wav2Vec2 (layers 6–12) + MLP

1. `step1_extract_audio.py` — **16 kHz** mono WAV from videos.
2. `step2_extract_wav2vec2_features.py` — frozen Wav2Vec2, **layers 6–12**, per-file `(T, 1024)` `.npy`.
3. `step3_aggregate_features.py` — temporal stats; use **`--n_segments 3`** for **21504-D** features (paper: 3 segments × 7 stats × 1024).
4. `step4_train_audio_mlp_v2.py` — MLP **1024 → 512 → 6** (`mlp_1024`), dropout **0.3**, long training + early stopping.
5. `step5_summarize_results.py` — CV summary.

Optional ablation: `step7_finetune_wav2vec2.py` — end-to-end Wav2Vec2 finetuning (paper: worse than frozen features on this task).

### 3) Body — TimeSformer / VideoMAE

`step6_finetune_video_transformer.py` — full-frame video, **KL** on soft labels, discriminative LRs (**1e-5** backbone, **1e-3** head), **30 epochs**, early stopping. Saves per-fold probabilities for fusion.

### 4) Organizer baselines (pre-extracted features)

`train_preextracted_models.py` — trains MLPs on each provided feature folder (`.npy` / `.pt` formats as distributed by organizers). Outputs `*_val_probs_fold*.npz` for fusion.

### 5) Save probabilities for fusion

- `step0_save_val_probs.py` — cache **val** probs per fold (S4D / audio modes).
- `step0b_save_test_probs.py` — **test** probs (e.g. fold ensembles or full-data models).

Naming convention expected by `ensemble_fusion.py` (examples):

- `{model}_val_probs_fold{0..4}.npz`
- `{model}_test_probs.npz`  
Special cases: `s4d_*.npz`, `audio_*.npz` (see script headers).

### 6) Late fusion

`ensemble_fusion.py`:

```bash
python ensemble_fusion.py validate \
  --probs_dir results/fusion_probs \
  --metadata_csv BlEmoRe/train_metadata.csv \
  --output_dir results/ensemble \
  --weight_mode grid

python ensemble_fusion.py submit \
  --probs_dir results/fusion_probs \
  --val_summary results/ensemble/val_summary.json \
  --output_path submission.json
```

Reference **average weights** from the paper (Table III) are in `configs/paper_ensemble_weights.json`. You must use the **same model name order** as your `.npz` files when applying fixed weights.

Two-way **S4D + audio** ablation: `step1_late_fusion.py`.

### 7) Post-processing & analysis

- **α (presence)** and **β (salience)** — grid search on validation predictions (`blemore_postprocessing.py`, used across trainers).
- `threshold_stability.py` — optional analysis of per-fold **β** variation (paper: ~0.05–0.43).

---

## Paper-reported results (summary)

| Setting | Test ACCP | Test ACCS | Test Score |
|---------|-----------|-----------|------------|
| 12-encoder + Gemini | **0.391** | **0.168** | **0.279** |

Individual encoder CV results and fusion ablations are in **Table I–III** of the paper.

---

## Citation

If you use this code, please cite the paper (FG 2026) and the BLEMORE dataset paper. Use the official bibliographic entry from the camera-ready PDF.

---

## License

Code is provided for research reproduction. **Third-party weights** (S4D, Wav2Vec2, TimeSformer, VideoMAE, Gemini, organizer features) remain under their respective licenses. **BLEMORE data** use is governed by the dataset / challenge terms.

---

## Contact

Authors: University of Zurich, Department of Computational Linguistics — emails on the paper title page.
