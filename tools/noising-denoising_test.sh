# #!/bin/bash

export SCRIPT_DIR=$(dirname $(readlink -f $0))
python -u $SCRIPT_DIR/noising-denoising_test.py \
    --params_path $SCRIPT_DIR/../checkpoints/diffusion_transformer/params_step1000000.pkl \
    --config_path $SCRIPT_DIR/../checkpoints/diffusion_transformer/config.pkl \
    --vae_config_path $SCRIPT_DIR/../checkpoints/autoencoder/config.pkl \
    --vae_params_path $SCRIPT_DIR/../checkpoints/autoencoder/params.pkl \
    --alphabet_path $SCRIPT_DIR/../molsculptor/train/smiles_alphabet.pkl \
    --random_seed 8888 \
    --sampling_method beam \
    --beam_size 4 \
    --init_smiles $2 \
    --save_path $1/noising-denoising_test.pkl
exit