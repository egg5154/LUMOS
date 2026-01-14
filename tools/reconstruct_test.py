"""
Reconstruction test for small batched molecule smiles data organized with .csv
"""
import pickle as pkl
import numpy as np
import math
import jax
import jax.numpy as jnp
import jax.tree_util as jtu

from rdkit import Chem
from rdkit.rdBase import BlockLogs
from rdkit.Chem import Draw
import pandas as pd
from ml_collections import ConfigDict
from tqdm import tqdm

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from molsculptor.train.inference import smi2graph_features
from molsculptor.train.dataloader import make_graph_feature
from molsculptor.train.inference import Inferencer, InferDecoder, InferEncoder

def tokens2smiles(tokens, reverse_alphabet):
    ### tokens: (n_seq,)
    smiles = []
    for t in tokens[1:]: ## skip BOS
        if reverse_alphabet[t] == '[EOS]':
            break
        smiles.append(reverse_alphabet[t])
    return ''.join(smiles)

def hit(x, y, beam_size = 4,):
    ### x: shape of (4,), infer smiles; y: shape of (1,) true canonical smiles
    _h = []
    for i in range(beam_size):
        smi = x[i]
        try:
            with BlockLogs():
                g = Chem.MolFromSmiles(smi, sanitize = True)
                cs = Chem.MolToSmiles(g, canonical = True, isomericSmiles = True)
            if cs == y:
                _h.append(0)
            else:
                _h.append(1)
        except:
            _h.append(2)
    return np.asarray(_h)

def main(args):

    print('Loading data...')
    df = pd.read_csv(args.df_path)
    smiles = df['smiles'].to_numpy() ## smiles
    graph_features = make_graph_feature([smi2graph_features(s, n_padding_atom = 128) for s in smiles])
    data_size = smiles.shape[0]
    print(f"Data size: {data_size}")
    if data_size > 5e5: raise Warning(f'data size {data_size} is too large for this script!')

    print('Start loading...')
    #### set inferencing net
    with open(args.config_path, 'rb') as f:
        config_dicts = pkl.load(f)
        global_config = ConfigDict(config_dicts['global_config'])
        global_config['dropout_flag'] = False
        net_config = ConfigDict(config_dicts['net_config'])
        data_config = config_dicts['data_config']
        data_config['n_repeat_k'] = 2048
    
    encoding_net = InferEncoder(net_config, global_config)
    decoding_net = InferDecoder(net_config, global_config)
    # breakpoint()

    #### set sampler
    bms = 4
    dbs = args.device_batch_size
    sampler_config = {
        'sampling_method': 'beam',
        'device_batch_size': dbs,
        'n_seq_length': data_config['n_pad_token'],
        'beam_size': bms,
        'bos_token': data_config['bos_token_id'],
        'eos_token': data_config['eos_token_id'],
        'n_local_device': jax.local_device_count(),
        'num_prefix_tokens': data_config['n_query_tokens'],
        'step_limit': 256,
    }
    sampler_config = ConfigDict(sampler_config)
    with open(args.params_path, 'rb') as f:
        params = pkl.load(f)
        params = jtu.tree_map(jnp.asarray, params)
    encoder_params = {
        'Encoder_0': params['params']['generator']['Encoder_0'],
        'Dense_0': params['params']['generator']['Dense_0'],
    }
    decoder_params = {
        'Decoder_0': params['params']['generator']['Decoder_0'],
    }
    samp = Inferencer(
        encoding_net, decoding_net, encoder_params, decoder_params, sampler_config,
    )
    samp_function = samp.beam_search

    #### set alphabet
    with open(args.alphabet_path, 'rb') as f:
        alphabet: dict = pkl.load(f)
        alphabet = alphabet['symbol_to_idx']
    reverse_alphabet = {v: k for k, v in alphabet.items()}
    

    #### inferencing
    print('Start inferencing...')
    start_index = 0
    output_smiles_all = np.empty((0, bms), object)
    cond_all = np.empty(
        (0, data_config['n_query_tokens'], net_config['latent_dim']), np.float32)
    n_total_steps = math.ceil((data_size - start_index) / dbs)
    print(f'Start sampling, total steps {n_total_steps}...')
    for step in tqdm(range(n_total_steps)):

        batch_inputs = jtu.tree_map(lambda x: x[start_index + step * dbs: start_index + (step + 1) * dbs], graph_features)
        batch_latents = samp.jit_encoding_graphs(batch_inputs)

        output_tokens, cached_arr = samp_function(step = 0, cond = batch_latents) # (dbs*bms, n_pad_token)
        output_tokens = np.asarray(output_tokens)
        output_smiles = [
            tokens2smiles(tokens, reverse_alphabet) for tokens in output_tokens
        ]
        output_smiles = np.asarray(output_smiles, object).reshape(-1, bms)
        output_smiles_all = np.concatenate([output_smiles_all, output_smiles], axis = 0)

        cond = cached_arr['cond']
        cond = np.asarray(cond).reshape((-1, bms) + cond.shape[1:])[:, 0] # (dbs, n_pad_token, latent_dim)
        cond_all = np.concatenate([cond_all, cond], axis = 0)
    
    hit_array = np.zeros(shape = output_smiles_all.shape)
    for i in range(data_size):
        hit_array[i] = hit(output_smiles_all[i], smiles[i], beam_size=bms,)
    
    # print(hit_array.shape)
    hit_array_min = np.min(hit_array, axis = -1)
    print("valid and same molecule", np.sum(hit_array_min == 0) / np.size(hit_array_min)) ### valid and same molecule
    print("valid but not the same molecule", np.sum(hit_array_min == 1) / np.size(hit_array_min)) ### valid but not the same molecule
    print("invalid", np.sum(hit_array_min == 2) / np.size(hit_array_min)) ### not valid

    #### save
    # os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    with open(args.save_path, 'wb') as f:
        pkl.dump({'output_smiles': output_smiles_all, 'graph_feat': cond_all, 'original_smiles': smiles}, f)

if __name__ == '__main__':

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--df_path', type = str)
    parser.add_argument('--config_path', type = str)
    parser.add_argument('--params_path', type = str)
    parser.add_argument('--alphabet_path', type = str)
    parser.add_argument('--save_path', type = str)
    parser.add_argument('--device_batch_size', type = int)
    args = parser.parse_args()
    main(args)