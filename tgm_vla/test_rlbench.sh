python tools/test_rlbench.py \
    --model-folder runs/tgmvla_test \
    --eval-datafolder ../data/rlbench/test \
    --tasks all \
    --eval-episodes 25 \
    --episode-length 25 \
    --log-name rlbench_test/0 \
    --device 0 \
    --model-name model_last.pth \
    --headless \
    # --save-video
# put_groceries_in_cupboard stack_blocks stack_cups \
