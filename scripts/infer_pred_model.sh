#!/bin/bash

export SCRIPT_DIR=$(dirname $(readlink -f $0))
python -u $SCRIPT_DIR/../main_infer_unified.py \
    --config_path $1 --input_smiles_path $2 --output_path $3