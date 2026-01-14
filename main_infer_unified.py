"""
    Inference for prediction model
    Input: a name_list of xyz files, with smiles in the second line.
"""

import functools
import logging
import pickle as pkl
import numpy as np
import argparse
import os
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = ".95"

import jax
# jax.config.update("jax_default_matmul_precision", "float32")
import jax.numpy as jnp
import copy
import pandas as pd
import optax
import multiprocessing as mp
import datetime

from rdkit import Chem
from jax.tree_util import tree_map
from ml_collections import ConfigDict
from pred_model.net.predictor import Predictor, LatentConcatPredictor
from pred_model.train.utils import set_recoder, create_batched_list
from pred_model.train.inference import AllUnifiedLatentPredictor, AllUnifiedPredictor, AllLatentPredictor, AllPredictor, crop_pad_fn
from pred_model.utils import load_ckpt, set_scale_shift
from molsculptor.train.inference import smi2graph_features, InferEncoder
from molsculptor.utils import load_infer_config

SCALE_SHIFT = {
    'abs': (104, 457), 'emi': (93, 523), 'plqy': (1, 0), 'loge': (1.3, 10.4),
}

class EncodingZ:

    def __init__(self, encoder, encoder_params):
        self.encoder = encoder
        self.encoder_params = encoder_params
        self.jit_encode = jax.jit(self.encode)
    
    def encode(self, graph_features):
        atom_features = graph_features['atom_features']
        bond_features = graph_features['bond_features']
        ## (batch_size, num_query_tokens, dim_feat)
        return self.encoder.apply({'params': self.encoder_params}, atom_features, bond_features)
    
def main(config: dict, args: argparse.ArgumentParser):

    def _get_sol_smiles(lines: list[str]):
        try:
            return [line.strip().split()[1] for line in lines]
        except:
            return 

    print("INPUT ARGS:")
    for k, v in config.items():
        print(f"\t{k}: {v}")
    
    with open(args.input_smiles_path, 'r') as f:
        lines = f.readlines()
        input_smiles = [line.strip().split()[0] for line in lines]
        input_sol_smiles = _get_sol_smiles(lines)
        data_size = len(input_smiles)
    
    ## check err
    err_idx = []
    original_smiles = copy.deepcopy(input_smiles)
    for i, smi in enumerate(input_smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            input_smiles[i] = 'c1ccccc1'
            err_idx.append(i)
    
    if config['use_unified']:
        predictor_params = load_ckpt(config['predictor_params_path'])
    else:
        predictor_params = {
            'abs': load_ckpt(config['predictor_params_paths']['abs']),
            'loge': load_ckpt(config['predictor_params_paths']['loge']),
            'emi': load_ckpt(config['predictor_params_paths']['emi']),
            'plqy': load_ckpt(config['predictor_params_paths']['plqy']),
        }
    batch_size = config['batch_size']
    if config['use_latent']:
        if config['use_unified']:
            all_predictor = AllUnifiedLatentPredictor(
                SCALE_SHIFT, config['predictor_config_path'],
            )
        else:
            all_predictor = AllLatentPredictor(
                SCALE_SHIFT, config['predictor_config_paths'],
            )
        mol_features = all_predictor.load_mol_features(input_smiles)
        sol_features = all_predictor.load_solvent_features(input_sol_smiles)
        
        with open(config['vae_params_path'], 'rb') as f:
            vae_params = pkl.load(f)
            vae_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x), vae_params)
        encoder_params = {
            'Encoder_0': vae_params['params']['generator']['Encoder_0'],
            'Dense_0': vae_params['params']['generator']['Dense_0'],
        }
        vae_config, _, data_config, vae_global_config = load_infer_config(config['vae_config_path'])
        encoding_net = InferEncoder(vae_config, vae_global_config)
        encodingz = EncodingZ(encoding_net, encoder_params)
        encoder_f = encodingz.jit_encode
        if data_size < batch_size:
            latents: jax.Array
            latents = encoder_f(mol_features)
            latents = jnp.reshape(latents, (latents.shape[0], -1))
            pred_fn = functools.partial(all_predictor.predict, solvent_features=sol_features, params = predictor_params,)
            labels = pred_fn(latents,)
            labels = jax.tree_util.tree_map(np.asarray, labels)
        else:
            latents: jax.Array
            nsteps = int(np.ceil(data_size / batch_size))
            labels_list = []
            for i in range(nsteps):
                batch_mol_features = {
                    'atom_features': tree_map(lambda x: x[i*batch_size:(i+1)*batch_size], mol_features['atom_features']),
                    'bond_features': tree_map(lambda x: x[i*batch_size:(i+1)*batch_size], mol_features['bond_features']),
                }
                batch_sol_features = tree_map(lambda x: x[i*batch_size:(i+1)*batch_size], sol_features)
                latents = encoder_f(batch_mol_features)
                latents = jnp.reshape(latents, (latents.shape[0], -1))
                pred_fn = functools.partial(all_predictor.predict, params = predictor_params,)
                batch_labels = pred_fn(latents, batch_sol_features)
                batch_labels: dict = jax.tree_util.tree_map(np.asarray, batch_labels)
                labels_list.append(batch_labels)
            labels = {k: np.concatenate([batch[k] for batch in labels_list], axis=0) for k in labels_list[0].keys()}
    else:
        if config['use_unified']:
            all_predictor = AllUnifiedPredictor(
                SCALE_SHIFT, config['predictor_config_path'],
            )
            # mol_features, sol_features = all_predictor.load_data(input_smiles)
            # labels = all_predictor.predict(mol_features, sol_features, predictor_params)
        else:
            all_predictor = AllPredictor(
                SCALE_SHIFT, config['predictor_config_paths'],
            )
        mol_features, sol_features = all_predictor.load_data(input_smiles, input_sol_smiles)
        if data_size < batch_size:
            labels = all_predictor.predict(mol_features, sol_features, predictor_params)
        else:
            nsteps = int(np.ceil(data_size / batch_size))
            labels_list = []
            for i in range(nsteps):
                batch_mol_features = tree_map(lambda x: x[i*batch_size:(i+1)*batch_size], mol_features)
                batch_sol_features = tree_map(lambda x: x[i*batch_size:(i+1)*batch_size], sol_features)
                batch_labels = all_predictor.predict(batch_mol_features, batch_sol_features, predictor_params)
                batch_labels: dict = jax.tree_util.tree_map(np.asarray, batch_labels)
                labels_list.append(batch_labels)
            labels = {k: np.concatenate([batch[k] for batch in labels_list], axis=0) for k in labels_list[0].keys()}
            
    labels['smiles'] = original_smiles
    df = pd.DataFrame(labels)
    for i in err_idx:
        df.at[i, 'abs'] = np.nan
        df.at[i, 'emi'] = np.nan
        df.at[i, 'loge'] = np.nan
        df.at[i, 'plqy'] = np.nan
    df.to_csv(args.output_path, index=False)

if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--input_smiles_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    args = parser.parse_args()
    with open(args.config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    main(config, args)
