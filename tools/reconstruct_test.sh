#!/bin/bash

export SCRIPT_DIR=$(dirname $(readlink -f $0))
python -u $SCRIPT_DIR/reconstruct_test.py \
    --df_path $1 \
    --config_path $SCRIPT_DIR/../checkpoints/autoencoder/config.pkl \
    --params_path $SCRIPT_DIR/../checkpoints/autoencoder/params.pkl \
    --alphabet_path $SCRIPT_DIR/../molsculptor/train/smiles_alphabet.pkl \
    --save_path $2 \
    --device_batch_size 512
exit