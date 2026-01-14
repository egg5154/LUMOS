#!/usr/bin/env bash

export SCRIPT_DIR=$(dirname $(readlink -f $0))
# NOTE: please set MOLEDIT_CKPT_ROOT to your desired checkpoint directory
export MOLEDIT_CKPT_ROOT=$SCRIPT_DIR/../checkpoints/autoencoder
mkdir $MOLEDIT_CKPT_ROOT
mkdir $MOLEDIT_CKPT_ROOT/params
mkdir $MOLEDIT_CKPT_ROOT/opt_states

# NOTE: please replace the --name_list_path, --config_path, and --params_path with your own paths
python -u $SCRIPT_DIR/../main_train_ae.py \
    --coordinator_address $1:8837 --num_processes $2 --rank $3 \
    --num_total_epochs 10 \
    --name_list_path /your/path/to/train_name_list.pkl \
    --logger_path $MOLEDIT_CKPT_ROOT/log.txt \
    --random_seed 8888 \
    --np_random_seed 8888 \
    --save_ckpt_path $MOLEDIT_CKPT_ROOT \
    --start_step 0 \
    --callback_steps 20 \
    --pre_load_steps 20 \
    --save_steps 5000 \
    --device_batch_size 32 \
    --config_path $SCRIPT_DIR/../checkpoints/config.pkl \
    --params_path $SCRIPT_DIR/../checkpoints/params.pkl
exit