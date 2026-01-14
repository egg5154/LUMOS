#!/bin/bash

export SCRIPT_DIR=$(dirname $(readlink -f $0))
python -u $SCRIPT_DIR/inferz.py --smiles_path $1 --save_path $2 --batch_size 256