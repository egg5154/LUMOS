#!/bin/bash

export SCRIPT_DIR=$(dirname $(readlink -f $0))
export DATA_DIR=$SCRIPT_DIR/../data
export SEED=42
## AGP
python -u $SCRIPT_DIR/../main_train_unified_pred_model.py \
    --seed $SEED \
    --train_csv_path $DATA_DIR/train.csv --eval_csv_path $DATA_DIR/valid.csv --test_csv_path $DATA_DIR/test.csv \
    --save_ckpt_path $SCRIPT_DIR/../checkpoints/AGP_$(date "+%Y-%m-%d")_seed${SEED} \
    --n_total_steps 100000 --n_save_steps 1000 --n_callback_steps 100 \
    --lr_range 1e-4 1e-3 --batch_size 64 --eval_batch_size 512 \
    --config_path $SCRIPT_DIR/../configs/train_AGP.json
# exit

## LSP
python -u $SCRIPT_DIR/../main_train_unified_pred_model.py \
    --seed $SEED \
    --train_csv_path $DATA_DIR/train.csv --eval_csv_path $DATA_DIR/valid.csv --test_csv_path $DATA_DIR/test.csv \
    --save_ckpt_path $SCRIPT_DIR/../checkpoints/LSP_$(date "+%Y-%m-%d")_seed${SEED} \
    --n_total_steps 100000 --n_save_steps 1000 --n_callback_steps 100 \
    --lr_range 1e-4 1e-3 --batch_size 64 --eval_batch_size 512 --use_latent \
    --vae_config_path $SCRIPT_DIR/../checkpoints/auto_encoder/config.pkl \
    --vae_params_path $SCRIPT_DIR/../checkpoints/auto_encoder/params.pkl \
    --config_path $SCRIPT_DIR/../configs/train_LSP.json
exit