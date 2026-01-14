export SCRIPT_DIR=$(dirname $(readlink -f $0))
# NOTE: please set MOLEDIT_CKPT_ROOT to your desired checkpoint directory
export MOLEDIT_CKPT_ROOT=$SCRIPT_DIR/../checkpoints/diffusion_transformer
mkdir -p $MOLEDIT_CKPT_ROOT

# NOTE: please replace the --uncond_name_list_path and --cond_name_list_path with your own paths
python -u $SCRIPT_DIR/../main_train_dit.py \
    --coordinator_address $1:8837 --num_processes $2 --rank $3 \
    --num_total_steps 1000000 \
    --uncond_name_list_path /your/path/to/dit_train_name_list_uncond.pkl \
    --cond_name_list_path /your/path/to/dit_train_name_list_cond.pkl \
    --logger_path $MOLEDIT_CKPT_ROOT/log.txt \
    --random_seed 8888 \
    --np_random_seed 8888 \
    --save_ckpt_path $MOLEDIT_CKPT_ROOT \
    --callback_steps 500 \
    --save_steps 50000 \
    --device_batch_size 16
exit