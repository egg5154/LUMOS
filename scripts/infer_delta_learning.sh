#!/bin/bash

export SCRIPT_DIR=$(dirname $(readlink -f $0))
python -u $SCRIPT_DIR/../main_infer_abs_emi_from_ris.py \
    --config_path $SCRIPT_DIR/../configs/infer_hybrid.json --input_df_path $1 --output_path $2