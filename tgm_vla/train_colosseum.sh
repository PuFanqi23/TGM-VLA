# WANDB_API_KEY="" \
WANDB_MODE="offline" \
torchrun --nproc_per_node="2" --nnodes="1" \
  tools/train_colosseum.py \
  --exp_cfg_path configs/exp_colosseum_cfg.yaml \
  --mvt_cfg_path configs/mvt_cfg.yaml