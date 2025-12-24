# WANDB_API_KEY="a7e5255f86ba60c9b16f61bbce93d033a4ecd61a" \
WANDB_MODE="offline" \
torchrun --nproc_per_node="2" --nnodes="1" \
  tools/train_colosseum.py \
  --exp_cfg_path configs/exp_cfg.yaml \
  --mvt_cfg_path configs/mvt_cfg.yaml