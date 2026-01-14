#!/bin/bash

export SCRIPT_DIR=$(dirname $(readlink -f $0))
python -u $SCRIPT_DIR/exp_attn_weights.py \
    --test_csv_path $1 \
    --save_ckpt_path $2 \
    --eval_batch_size 512 \
    --config_path $SCRIPT_DIR/../../configs/infer_AGP.json
exit