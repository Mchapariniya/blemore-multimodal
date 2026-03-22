# """
# step5_summarize_results.py
# ===========================
# Collect best_results.json from all 5 folds and print a summary table
# comparable to Table 2 of the BlEmoRe paper.

# Usage:
#     python step5_summarize_results.py \
#         --output_dir results/wav2vec2_audio \
#         --model mlp_512

# Expected output:
#     ╔══════════════════════════════════════════════╗
#     ║ Wav2Vec2-large-robust + MLP-512 (5-fold CV)  ║
#     ╠══════════════════╦═══════════╦═══════════════╣
#     ║ Fold             ║ Presence  ║ Salience      ║
#     ╠══════════════════╬═══════════╬═══════════════╣
#     ║ 0                ║ 0.XXXX    ║ 0.XXXX        ║
#     ...
#     ╠══════════════════╬═══════════╬═══════════════╣
#     ║ Mean ± std       ║ 0.XX±0.XX ║ 0.XX±0.XX     ║
#     ╚══════════════════╩═══════════╩═══════════════╝

#     Paper Table 2 reference (validation set, mean±std):
#       VideoMAEv2 (vision only):         P=0.273±0.025  S=0.106±0.014
#       WavLM (audio only):               P=0.XXX        S=0.XXX
#       HuBERT (audio only):              P=0.XXX        S=0.XXX
#       ImageBind+WavLM (best multimodal):P=0.345±0.035  S=0.170±0.055
# """

# import json
# import argparse
# import numpy as np
# from pathlib import Path


# # Paper Table 2 baselines for comparison (validation, mean±std)
# PAPER_BASELINES = {
#     "VideoMAEv2 (visual)":         {"presence": (0.273, 0.025), "salience": (0.106, 0.014)},
#     "VideoSwinTransformer (vis.)":  {"presence": (0.254, 0.028), "salience": (0.097, 0.018)},
#     "ImageBind (visual)":           {"presence": (0.290, 0.024), "salience": (0.133, 0.031)},
#     "HiCMAE (av-multim.)":          {"presence": (0.298, 0.025), "salience": (0.180, 0.036)},
#     "ImageBind+WavLM (best)":       {"presence": (0.345, 0.035), "salience": (0.170, 0.055)},
# }


# def load_fold_results(output_dir: Path, model: str) -> list:
#     results = []
#     for fold in range(5):
#         p = output_dir / model / f"fold{fold}" / "best_results.json"
#         if not p.exists():
#             print(f"  WARNING: {p} not found — fold {fold} not done yet")
#             continue
#         with open(p) as f:
#             results.append(json.load(f))
#     return results


# def fmt(mean, std):
#     return f"{mean:.3f}±{std:.3f}"


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--output_dir", required=True)
#     ap.add_argument("--model",      default="mlp_512",
#                     choices=["linear", "mlp_256", "mlp_512"])
#     args = ap.parse_args()

#     out_dir = Path(args.output_dir)
#     results = load_fold_results(out_dir, args.model)

#     if not results:
#         print("No results found. Run step4_train_audio_mlp.py for each fold first.")
#         return

#     presences = [r["acc_presence"] for r in results]
#     saliences = [r["acc_salience"] for r in results]
#     scores    = [r["val_score"]    for r in results]

#     p_mean, p_std = np.mean(presences), np.std(presences)
#     s_mean, s_std = np.mean(saliences), np.std(saliences)
#     v_mean, v_std = np.mean(scores),    np.std(scores)

#     col1_w = 8
#     col2_w = 12
#     col3_w = 12
#     col4_w = 12
#     col5_w = 10

#     print(f"\n{'='*70}")
#     print(f"  Wav2Vec2-large-robust  |  MLP: {args.model}  |  5-fold CV")
#     print(f"{'='*70}")
#     print(f"  {'Fold':<{col1_w}} {'Presence':>{col2_w}} {'Salience':>{col3_w}} "
#           f"{'Val score':>{col4_w}} {'α/β':<{col5_w}}")
#     print(f"  {'-'*60}")
#     for r in sorted(results, key=lambda x: x["fold"]):
#         print(f"  {r['fold']:<{col1_w}} "
#               f"{r['acc_presence']:>{col2_w}.4f} "
#               f"{r['acc_salience']:>{col3_w}.4f} "
#               f"{r['val_score']:>{col4_w}.4f} "
#               f"α={r['alpha']:.2f} β={r['beta']:.2f}")
#     print(f"  {'-'*60}")
#     print(f"  {'Mean±std':<{col1_w}} "
#           f"{fmt(p_mean,p_std):>{col2_w}} "
#           f"{fmt(s_mean,s_std):>{col3_w}} "
#           f"{fmt(v_mean,v_std):>{col4_w}}")

#     print(f"\n{'='*70}")
#     print(f"  Paper Table 2 comparison (validation, mean±std)")
#     print(f"{'='*70}")
#     print(f"  {'Method':<35} {'Presence':>12} {'Salience':>12}")
#     print(f"  {'-'*60}")
#     for name, vals in PAPER_BASELINES.items():
#         p = fmt(*vals["presence"])
#         s = fmt(*vals["salience"])
#         print(f"  {name:<35} {p:>12} {s:>12}")
#     print(f"  {'-'*60}")
#     our_name = f"Wav2Vec2-robust+{args.model} (ours)"
#     print(f"  {our_name:<35} {fmt(p_mean,p_std):>12} {fmt(s_mean,s_std):>12}")
#     print(f"{'='*70}\n")

#     # Save summary CSV
#     summary_path = out_dir / args.model / "cv_summary.json"
#     summary = {
#         "model":        args.model,
#         "encoder":      "wav2vec2-large-robust",
#         "folds":        results,
#         "mean_presence": p_mean,
#         "std_presence":  p_std,
#         "mean_salience": s_mean,
#         "std_salience":  s_std,
#         "mean_val_score": v_mean,
#         "std_val_score":  v_std,
#     }
#     with open(summary_path, "w") as f:
#         json.dump(summary, f, indent=2)
#     print(f"Summary saved to: {summary_path}")


# if __name__ == "__main__":
#     main()
"""
step5_summarize_results.py
===========================
Collect best_results.json from all 5 folds and print a summary table
comparable to Table 2 of the BlEmoRe paper.

Usage:
    python step5_summarize_results.py \
        --output_dir results/wav2vec2_audio \
        --model mlp_512

Expected output:
    ╔══════════════════════════════════════════════╗
    ║ Wav2Vec2-large-robust + MLP-512 (5-fold CV)  ║
    ╠══════════════════╦═══════════╦═══════════════╣
    ║ Fold             ║ Presence  ║ Salience      ║
    ╠══════════════════╬═══════════╬═══════════════╣
    ║ 0                ║ 0.XXXX    ║ 0.XXXX        ║
    ...
    ╠══════════════════╬═══════════╬═══════════════╣
    ║ Mean ± std       ║ 0.XX±0.XX ║ 0.XX±0.XX     ║
    ╚══════════════════╩═══════════╩═══════════════╝

    Paper Table 2 reference (validation set, mean±std):
      VideoMAEv2 (vision only):         P=0.273±0.025  S=0.106±0.014
      WavLM (audio only):               P=0.XXX        S=0.XXX
      HuBERT (audio only):              P=0.XXX        S=0.XXX
      ImageBind+WavLM (best multimodal):P=0.345±0.035  S=0.170±0.055
"""

import json
import argparse
import numpy as np
from pathlib import Path


# Paper Table 2 baselines for comparison (validation, mean±std)
PAPER_BASELINES = {
    "VideoMAEv2 (visual)":         {"presence": (0.273, 0.025), "salience": (0.106, 0.014)},
    "VideoSwinTransformer (vis.)":  {"presence": (0.254, 0.028), "salience": (0.097, 0.018)},
    "ImageBind (visual)":           {"presence": (0.290, 0.024), "salience": (0.133, 0.031)},
    "HiCMAE (av-multim.)":          {"presence": (0.298, 0.025), "salience": (0.180, 0.036)},
    "ImageBind+WavLM (best)":       {"presence": (0.345, 0.035), "salience": (0.170, 0.055)},
}


def load_fold_results(output_dir: Path, model: str) -> list:
    results = []
    for fold in range(5):
        p = output_dir / model / f"fold{fold}" / "best_results.json"
        if not p.exists():
            print(f"  WARNING: {p} not found — fold {fold} not done yet")
            continue
        with open(p) as f:
            results.append(json.load(f))
    return results


def fmt(mean, std):
    return f"{mean:.3f}±{std:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--model",      default=None,
                    choices=["linear", "mlp_64", "mlp_128", "mlp_256", "mlp_512", "mlp_1024", "mlp_2048"])
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    results = load_fold_results(out_dir, args.model)

    if not results:
        print("No results found. Run step4_train_audio_mlp.py for each fold first.")
        return

    presences = [r["acc_presence"] for r in results]
    saliences = [r["acc_salience"] for r in results]
    scores    = [r["val_score"]    for r in results]

    p_mean, p_std = np.mean(presences), np.std(presences)
    s_mean, s_std = np.mean(saliences), np.std(saliences)
    v_mean, v_std = np.mean(scores),    np.std(scores)

    col1_w = 8
    col2_w = 12
    col3_w = 12
    col4_w = 12
    col5_w = 10

    print(f"\n{'='*70}")
    print(f"  Wav2Vec2-large-robust  |  MLP: {args.model}  |  5-fold CV")
    print(f"{'='*70}")
    print(f"  {'Fold':<{col1_w}} {'Presence':>{col2_w}} {'Salience':>{col3_w}} "
          f"{'Val score':>{col4_w}} {'α/β':<{col5_w}}")
    print(f"  {'-'*60}")
    for r in sorted(results, key=lambda x: x["fold"]):
        print(f"  {r['fold']:<{col1_w}} "
              f"{r['acc_presence']:>{col2_w}.4f} "
              f"{r['acc_salience']:>{col3_w}.4f} "
              f"{r['val_score']:>{col4_w}.4f} "
              f"α={r['alpha']:.2f} β={r['beta']:.2f}")
    print(f"  {'-'*60}")
    print(f"  {'Mean±std':<{col1_w}} "
          f"{fmt(p_mean,p_std):>{col2_w}} "
          f"{fmt(s_mean,s_std):>{col3_w}} "
          f"{fmt(v_mean,v_std):>{col4_w}}")

    print(f"\n{'='*70}")
    print(f"  Paper Table 2 comparison (validation, mean±std)")
    print(f"{'='*70}")
    print(f"  {'Method':<35} {'Presence':>12} {'Salience':>12}")
    print(f"  {'-'*60}")
    for name, vals in PAPER_BASELINES.items():
        p = fmt(*vals["presence"])
        s = fmt(*vals["salience"])
        print(f"  {name:<35} {p:>12} {s:>12}")
    print(f"  {'-'*60}")
    our_name = f"Wav2Vec2-robust+{args.model} (ours)"
    print(f"  {our_name:<35} {fmt(p_mean,p_std):>12} {fmt(s_mean,s_std):>12}")
    print(f"{'='*70}\n")

    # Save summary CSV
    summary_path = out_dir / args.model / "cv_summary.json"
    summary = {
        "model":        args.model,
        "encoder":      "wav2vec2-large-robust",
        "folds":        results,
        "mean_presence": p_mean,
        "std_presence":  p_std,
        "mean_salience": s_mean,
        "std_salience":  s_std,
        "mean_val_score": v_mean,
        "std_val_score":  v_std,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()