#!/bin/bash
export SCRIPT_DIR=$(dirname $(readlink -f $0))
# NOTE: please set MOLEDIT_CKPT_ROOT to your desired checkpoint directory
export MOLEDIT_CKPT_ROOT=$SCRIPT_DIR/../checkpoints/autoencoder
mkdir -p $MOLEDIT_CKPT_ROOT/inference

# NOTE: please replace the --name_list_path, --config_path, and --params_path with your own paths
python -u $SCRIPT_DIR/../main_infer_ae.py \
    --coordinator_address $1:8848 --num_processes $2 --rank $3 \
    --logger_path $MOLEDIT_CKPT_ROOT/inference/log.txt \
    --name_list_path /your/path/to/infer_name_list.pkl \
    --alphabet_path $SCRIPT_DIR/../train/molsculptor/smiles_alphabet.pkl \
    --params_path $MOLEDIT_CKPT_ROOT/params.pkl \
    --config_path $MOLEDIT_CKPT_ROOT/config.pkl \
    --beam_size 4 \
    --sampling_method beam \
    --pre_load_steps 50 \
    --save_steps 100 \
    --device_batch_size 128 \
    --start_infer_index 0 \
    --save_ckpt_path $MOLEDIT_CKPT_ROOT/inference
exit