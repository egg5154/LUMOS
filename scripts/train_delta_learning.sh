#!/bin/bash

export SCRIPT_DIR=$(dirname $(readlink -f $0))
export DATEHEAD=$(date "+%Y-%m-%d")

export CKPT_PATH=delta_learning_${DATEHEAD}_seed${1}
python -u $SCRIPT_DIR/../main_train_delta_learning.py \
    --seed $1 \
    --train_csv_path $2/train.csv --eval_csv_path $2/valid.csv \
    --test_csv_path $2/test.csv \
    --save_ckpt_path $SCRIPT_DIR/../checkpoints/${CKPT_PATH} \
    --n_total_steps 1100 --n_save_steps 1000 --n_callback_steps 100 \
    --lr_range 1e-4 1e-3 --batch_size 64 \
    --eval_batch_size 512 \
    --config_path $SCRIPT_DIR/../configs/train_hybrid.json