#!/bin/bash
#SBATCH --job-name=blemore_s4d
#SBATCH --output=logs/blemore_s4d_%j_%a.out
#SBATCH --error=logs/blemore_s4d_%j_%a.err
#SBATCH --time=24:00:00
#SBATCH --partition=standard
#SBATCH --gres=gpu:A100:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#SBATCH --array=0-4


# -------------------------
# Conda init
# -------------------------
eval "$(conda shell.bash hook)"
conda activate s4d

echo "Python:"
which python
python --version
echo "CUDA:"
nvidia-smi

# -------------------------
# Paths - ADJUST THESE
# -------------------------
S4D_ROOT="/home/mchapa/data/S4D"
BLEMORE_CODE_DIR="/home/mchapa/data/blemore_s4d"
BLEMORE_VIDEO_DIR="/home/mchapa/data/BlEmoRe/train_videos"
METADATA_PATH="/home/mchapa/data/BlEmoRe/train_metadata.csv"
PRETRAIN_CKPT="${S4D_ROOT}/finetune/checkpoints/pretrain/voxceleb2+AffectNet/vit_base_voxceleb2%2Baffectnet_100.pt"
OUTPUT_DIR="results/blemore_s4d_5fold_64f"

# Add to PYTHONPATH
export PYTHONPATH="${S4D_ROOT}:${S4D_ROOT}/finetune:${S4D_ROOT}/finetune/s4d:${BLEMORE_CODE_DIR}:${PYTHONPATH}"

# Get fold from SLURM array task ID
FOLD=${SLURM_ARRAY_TASK_ID}
echo "Running fold ${FOLD}"

mkdir -p logs

cd ${BLEMORE_CODE_DIR}

python run_blemore_finetuning.py \
    --data_path ${BLEMORE_VIDEO_DIR} \
    --metadata_path ${METADATA_PATH} \
    --fold ${FOLD} \
    --model vitmoe_base_patch16_160 \
    --finetune ${PRETRAIN_CKPT} \
    --nb_classes 6 \
    --moe_type moe_adapters \
    --num_experts 8 \
    --top_k 2 \
    --moe_layers 6 \
    --num_frames 64 \
    --sampling_rate 4 \
    --input_size 160 \
    --short_side_size 160 \
    --test_num_segment 2 \
    --test_num_crop 2 \
    --epochs 50 \
    --batch_size 16 \
    --lr 1e-5 \
    --weight_decay 0.05 \
    --opt_betas 0.9 0.999 \
    --warmup_epochs 5 \
    --min_lr 1e-7 \
    --num_workers 4 \
    --sfer_data_rate 0.0 \
    --dfer_data_rate 1.0 \
    --output_dir ${OUTPUT_DIR} \
    --save_ckpt_freq 10 \
    --eval_freq 1 \
    --seed 42

echo "Fold ${FOLD} complete!"
