import jax
import numpy as np
import os
import sys
import pickle as pkl
import jax.numpy as jnp
import multiprocessing as mp
import pandas as pd
import json

from jax.tree_util import tree_map
from ml_collections import ConfigDict
from tqdm import tqdm

os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = ".95"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from molsculptor.train.inference import InferEncoder
from molsculptor.utils import load_infer_config
from molsculptor.train.inference import smi2graph_features

with open(os.path.join(os.path.dirname(__file__), '../../configs/experiment_config.json'), 'r') as f:
    config_json = json.load(f)
vae_config_path = config_json["vae_config_path"]
vae_params_path = config_json["vae_params_path"]
def main(args):

    os.makedirs(args.save_path, exist_ok=True)

    vae_config, _, _, vae_global_config = load_infer_config(vae_config_path)
    encoding_net = InferEncoder(vae_config, vae_global_config)
    with open(vae_params_path, 'rb') as f:
        vae_params = pkl.load(f)
        vae_params = tree_map(lambda x: jnp.asarray(x), vae_params)
    encoder_params = {
        'Encoder_0': vae_params['params']['generator']['Encoder_0'],
        'Dense_0': vae_params['params']['generator']['Dense_0'],
    }
    @jax.jit
    def _forward(params, mol_features):
        latents = encoding_net.apply(
            {'params': params}, mol_features['atom_features'], mol_features['bond_features'])
        return latents
    
    print("Loading data...")
    smiles_list = pd.read_csv(args.smiles_path)['smiles'].tolist()
    graph_features: list[dict] = [smi2graph_features(smi,) for smi in smiles_list]
    graph_features = {
        top_key: {sub_key:
            np.stack([this_graph[top_key][sub_key] for this_graph in graph_features]) \
                for sub_key in graph_features[0][top_key].keys()
        } for top_key in ['atom_features', 'bond_features']
    }

    n_steps = int(np.ceil(len(smiles_list) / args.batch_size))
    all_latents = []
    for step in tqdm(range(n_steps)):
        batched_graph_features = tree_map(lambda arr: arr[step * args.batch_size: (step + 1) * args.batch_size], graph_features)
        latents = np.asarray(_forward(encoder_params, batched_graph_features), dtype = np.float32)
        all_latents.append(latents)
    all_latents = np.concatenate(all_latents, axis=0)
    all_smiles = np.array(smiles_list, dtype=object)
    np.savez_compressed(
        os.path.join(args.save_path, 'latents.npz'),
        latents=all_latents,
        smiles=all_smiles,
    )

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--smiles_path', type=str, required=True,
                        help='Path to the SMILES file to be encoded.')
    parser.add_argument('--save_path', type=str, required=True,
                        help='Path to save the inferred latent vectors.')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for inference.')
    args = parser.parse_args()
    main(args)
    