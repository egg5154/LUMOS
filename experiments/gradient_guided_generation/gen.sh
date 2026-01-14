#!/bin/bash

export SCRIPT_DIR=$(dirname $(readlink -f $0))
python -u $SCRIPT_DIR/main.py --config_path $SCRIPT_DIR/config.json --save_path $SCRIPT_DIR --label $1