"""
    Inference for prediction model
    Input: a txt file, with smiles in first column and solvent smiles in second column.
"""

import functools
import logging
import pickle as pkl
import numpy as np
import argparse
import os
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = ".95"

import jax
import jax.numpy as jnp
import copy
import pandas as pd
import optax
import multiprocessing as mp
import datetime

from jax.tree_util import tree_map
from ml_collections import ConfigDict
from pred_model.net.predictor import Predictor, LatentConcatPredictor
from pred_model.train.utils import set_recoder, create_batched_list
from pred_model.train.inference import DeltaAbsEmiPredictor
from pred_model.utils import load_ckpt, set_scale_shift
from molsculptor.train.inference import smi2graph_features, InferEncoder
from molsculptor.utils import load_infer_config

SCALE_SHIFT = {
    'abs': (104, 457), 'emi': (93, 523), 'plqy': (1, 0), 'loge': (1.3, 10.4),
}

def main(config: dict, args: argparse.ArgumentParser):

    print("INPUT ARGS:")
    for k, v in config.items():
        print(f"\t{k}: {v}")
    
    df = pd.read_csv(args.input_df_path)
    input_smiles = df['smiles'].tolist()
    input_sol_smiles = df['solvent'].tolist()
    calcs = {
        'abs': df['calc_abs'].values, 'emi': df['calc_emi'].values,
    }
    data_size = len(input_smiles)
    
    predictor_params = load_ckpt(config['predictor_params_path'])
    all_predictor = DeltaAbsEmiPredictor(SCALE_SHIFT, config['predictor_config_path'])
    mol_features, sol_features = all_predictor.load_data(input_smiles, input_sol_smiles,)
    batch_size = 1024
    if data_size < batch_size:
        labels = all_predictor.predict(mol_features, sol_features, predictor_params, calcs)
    else:
        nsteps = int(np.ceil(data_size / batch_size))
        labels_list = []
        for i in range(nsteps):
            batch_mol_features, batch_sol_features, batch_calcs = \
                tree_map(lambda x: x[i*batch_size: (i+1)*batch_size], (mol_features, sol_features, calcs))
            batch_labels = all_predictor.predict(batch_mol_features, batch_sol_features, predictor_params, batch_calcs)
            batch_labels: dict = jax.tree_util.tree_map(np.asarray, batch_labels)
            labels_list.append(batch_labels)
        labels = {k: np.concatenate([batch[k] for batch in labels_list], axis=0) for k in ['abs', 'emi']}
    
    labels['smiles'] = input_smiles
    df = pd.DataFrame(labels)
    df.to_csv(args.output_path, index=False)

if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--input_df_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    args = parser.parse_args()
    with open(args.config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    main(config, args)