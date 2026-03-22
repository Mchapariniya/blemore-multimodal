<p align="center">
  <strong>Multimodal blended emotion recognition for the BLEMORE Challenge (FG&nbsp;2026)</strong><br/>
  <sub>Foundation-model embeddings · late fusion · salience-aware evaluation</sub>
</p>

<p align="center">
  <a href="https://github.com/Mchapariniya/blemore-multimodal"><img src="https://img.shields.io/badge/code-GitHub-181717?logo=github" alt="GitHub" /></a>
  <a href="https://arxiv.org/abs/2601.13225"><img src="https://img.shields.io/badge/arXiv-2601.13225-b31b1b?logo=arxiv&logoColor=white" alt="arXiv" /></a>
  <a href="https://blemore.tech/"><img src="https://img.shields.io/badge/challenge-BLEMORE%20FG%202026-0366d6" alt="Challenge" /></a>
  <img src="https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white" alt="Python" />
</p>

---

## Overview

Official implementation companion to **“Foundation Model Embeddings Meet Blended Emotions: A Multimodal Fusion Approach for the BLEMORE Challenge”** (FG&nbsp;2026).  
This codebase covers the full multimodal pipeline used in the paper:

| Modality | Approach |
|----------|----------|
| **Face** | [S4D](https://github.com/MSA-LMC/S4D) ViT-MoE, KL training on soft blend labels, MTCNN-aligned **160×160** crops |
| **Audio** | Frozen [Wav2Vec2-large](https://huggingface.co/facebook/wav2vec2-large-robust), layers **6–12**, temporal aggregation + MLP |
| **Body** | [TimeSformer](https://huggingface.co/facebook/timesformer-base-finetuned-k600) / [VideoMAE](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics), full-frame KL training |
| **LMM** | [Gemini Embedding 2](https://ai.google.dev/gemini-api/docs/embeddings) (`gemini-embedding-2-preview`), short-clip embeddings + MLP |
| **Baselines** | MLPs on organizer pre-extracted features (HiCMAE, WavLM, ImageBind, CLIP, DINOv2, DINOv3, VideoSwin) |
| **Fusion** | Weighted late fusion of softmax probabilities + **α** / **β** thresholding ([challenge protocol](https://blemore.tech/)) |

**Code:** [github.com/Mchapariniya/blemore-multimodal](https://github.com/Mchapariniya/blemore-multimodal)

---

## Table of contents

1. [Results (paper)](#results-paper)  
2. [System pipeline](#system-pipeline)  
3. [Repository structure](#repository-structure)  
4. [Dataset & checkpoints](#dataset--checkpoints)  
5. [Installation](#installation)  
6. [Reproduction workflow](#reproduction-workflow)  
7. [Citation](#citation)  
8. [License & contact](#license--contact)

---

## Results (paper)

Test-set performance on the BLEMORE benchmark (see paper Tables I–III for full tables):

| Configuration | ACCP | ACCS | Score |
|---------------|------|------|-------|
| **12-encoder + Gemini** | **0.391** | **0.168** | **0.279** |

`Score = 0.5 × ACCP + 0.5 × ACCS` (official metric).

---

## System pipeline

```mermaid
flowchart LR
  subgraph inputs [Inputs]
    V[Video]
    A[Audio WAV]
    B[Pre-extracted feats]
  end
  subgraph enc [Encoders]
    S4D[S4D-ViTMoE face]
    W2V[Wav2Vec2 6-12 + MLP]
    BODY[TimeSformer / VideoMAE]
    GEM[Gemini emb. + MLP]
    MLP[Baseline MLPs]
  end
  subgraph fuse [Fusion]
    LF[Weighted late fusion]
    PP["α / β post-processing"]
  end
  V --> S4D
  V --> BODY
  V --> GEM
  A --> W2V
  B --> MLP
  S4D --> LF
  W2V --> LF
  BODY --> LF
  GEM --> LF
  MLP --> LF
  LF --> PP
  PP --> OUT[Predictions]
```

---

## Repository structure

| Path | Role |
|------|------|
| `run_blemore_finetuning.py`, `engine_blemore.py`, `blemore_*.py` | S4D training, metrics, α/β search |
| `preprocess_blemore_faces.py`, `prepare_blemore_data.py` | Face crops & data layout |
| `step1_extract_audio.py` → `step5_summarize_results.py` | Audio feature extraction & MLP |
| `step6_finetune_video_transformer.py` | Body encoders (saves `body_val_probs_fold*.npz`; use separate runs/dirs per model) |
| `step7_finetune_wav2vec2.py` | Optional end-to-end Wav2Vec2 ablation |
| `train_preextracted_models.py` | MLPs on organizer features |
| `extract_gemini_embeddings.py`, `pack_gemini_embeddings.py` | Gemini API → `.npz` → MLP |
| `step0_save_val_probs.py`, `step0b_save_test_probs.py` | Export probabilities for fusion |
| `ensemble_fusion.py`, `step1_late_fusion.py` | Multi-model / two-model fusion |
| `threshold_stability.py` | Threshold analysis (e.g. β across folds) |
| `configs/paper_ensemble_weights.json` | Reference fusion weights (Table III) |

**External dependency:** the upstream **[S4D](https://github.com/MSA-LMC/S4D)** repository and its pretrained weights (not vendored here). Clone S4D separately and set `PYTHONPATH` as in `run_blemore_5fold.sh`.

---

## Dataset & checkpoints

### BLEMORE data & challenge

| Resource | Link |
|----------|------|
| Dataset paper (arXiv) | [arxiv.org/abs/2601.13225](https://arxiv.org/abs/2601.13225) |
| Challenge & evaluation | [blemore.tech](https://blemore.tech/) |
| Zenodo (competition package) | [zenodo.org/records/15096942](https://zenodo.org/records/15096942) |

Training follows **5-fold actor-disjoint CV** using the `fold` column in `train_metadata.csv` (2,456 train clips; paper setup).

Example local layout:

```text
BlEmoRe/
  train_metadata.csv
  train_videos/
  pre_extracted_train_data/    # organizer features: HiCMAE, WavLM, …
  pre_extracted_test_data/     # when available
  audio_wav/                   # from step1_extract_audio.py
```

### S4D pretrained weights

1. Clone: [github.com/MSA-LMC/S4D](https://github.com/MSA-LMC/S4D)  
2. Download ViT-MoE checkpoint, e.g. `vit_base_voxceleb2+affectnet_100.pt`, from  
   [Hugging Face — cyinen/S4D](https://huggingface.co/cyinen/S4D)

### Hugging Face models used in scripts

| Component | Model card |
|-----------|------------|
| Wav2Vec2 (frozen) | [facebook/wav2vec2-large-robust](https://huggingface.co/facebook/wav2vec2-large-robust) |
| TimeSformer (body) | [facebook/timesformer-base-finetuned-k600](https://huggingface.co/facebook/timesformer-base-finetuned-k600) |
| VideoMAE (body) | [MCG-NJU/videomae-base-finetuned-kinetics](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics) |

### Gemini embeddings

- API documentation: [ai.google.dev — Embeddings](https://ai.google.dev/gemini-api/docs/embeddings)  
- Model used in scripts: **`gemini-embedding-2-preview`** (multimodal; see docs for limits)  
- Environment: `GEMINI_API_KEY` or `GOOGLE_API_KEY`

---

## Installation

```bash
conda create -n blemore python=3.10 -y
conda activate blemore
pip install -r requirements.txt
# Also install dependencies listed in the S4D repository for training.

export S4D_PATH=/path/to/S4D
export PYTHONPATH="${S4D_PATH}:${S4D_PATH}/finetune:${S4D_PATH}/finetune/s4d:$(pwd):${PYTHONPATH}"
```

Install **[ffmpeg](https://ffmpeg.org/)** and ensure it is on `PATH` (audio extraction and short video clips for Gemini).

---

## Reproduction workflow

### 1. Face — S4D-ViTMoE

1. Optional: `prepare_blemore_data.py` — single `train_videos/` tree.  
2. `preprocess_blemore_faces.py` — MTCNN crops, **160×160**.  
3. `run_blemore_finetuning.py` — 5-fold KL training (see script flags; paper: e.g. **16 frames**, `sampling_rate` **4**, multi-clip eval).  
4. `aggregate_results.py` — CV summary.

### 2. Audio — Wav2Vec2 layers 6–12 + MLP

1. `step1_extract_audio.py` — 16 kHz mono WAV.  
2. `step2_extract_wav2vec2_features.py` — layer-averaged features.  
3. `step3_aggregate_features.py` — use `--n_segments 3` for segment-wise stats.  
4. `step4_train_audio_mlp_v2.py` — MLP (`mlp_1024`).  
5. `step5_summarize_results.py`.

### 3. Body — TimeSformer / VideoMAE

`step6_finetune_video_transformer.py` — KL loss, discriminative LRs, early stopping. Use **separate** `--output_dir` per backbone and rename outputs if you need distinct fusion keys (e.g. `timesformer` vs `videomae`).

### 4. Baselines & Gemini

- `train_preextracted_models.py` — MLPs on each organizer feature folder.  
- `extract_gemini_embeddings.py` → `pack_gemini_embeddings.py` → train with `step4_train_audio_mlp_v2.py` (adjust dimensions if needed).

### 5. Fusion

Cache probabilities with `step0_save_val_probs.py` / `step0b_save_test_probs.py`, then:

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

Reference weights from the paper: `configs/paper_ensemble_weights.json` (keep **model order** consistent with your `*_val_probs_fold*.npz` names).  
Two-modality baseline: `step1_late_fusion.py` (S4D + audio).

### 6. Post-processing

`blemore_postprocessing.py` implements **α** (presence) and **β** (salience) grid search.  
`threshold_stability.py` supports analysis of threshold behaviour across folds.

---

## Citation

If you use this code, please cite the **camera-ready FG&nbsp;2026 paper** and the **BLEMORE dataset** publication:

- Lachmann et al., *Not all blends are equal: The BLEMORE dataset of blended emotion expressions with relative salience annotations*, [arXiv:2601.13225](https://arxiv.org/abs/2601.13225).

Use the exact BibTeX from your PDF / publisher page when available.

---

## License & contact

This repository is shared for **research reproduction**. Third-party weights (S4D, Wav2Vec2, transformers, Gemini, challenge features) remain under their respective licenses. **BLEMORE data** use is subject to the [challenge / Zenodo](https://zenodo.org/records/15096942) terms.

**Authors:** Department of Computational Linguistics, University of Zurich — see author emails on the paper.
