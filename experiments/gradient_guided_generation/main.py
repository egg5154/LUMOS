
import os
# os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = ".90"
import jax
import json
import numpy as np
import jax.numpy as jnp
import jax.tree_util as jtu
import pickle as pkl
import flax.linen as nn
import argparse
import datetime
import functools
import math
import optax

from tqdm import tqdm
from logging import getLogger, Logger
from ml_collections import ConfigDict
from molsculptor.src.model.diffusion_transformer import DiffusionTransformer
from molsculptor.src.common.utils import safe_l2_normalize
from molsculptor.train.scheduler import GaussianDiffusion
from molsculptor.train.inference import InferEncoder, InferDecoder, Inferencer, smi2graph_features
from molsculptor.utils import NSGA_II, expand_batch_dim, encoder_function, decoder_function, \
    has_substructure, find_repeats, sim_function, set_recoder, load_infer_config, \
    load_infer_params, set_infer_config
from molsculptor.utils import DiffusionTFG
from pred_model.train.inference import AllUnifiedLatentPredictor
from pred_model.net.predictor import Predictor
from pred_model.utils import load_ckpt


SCALE_SHIFT = {
    'abs': (104, 457), 'emi': (93, 523), 'plqy': (1, 0), 'loge': (1.3, 10.4),
}
UNIQUE_SMILES = []
def infer(args: dict,):

    #################################################################################
    #               Setting constants, recoder and loading networks                 #
    #################################################################################

    #### set constants
    DEVICE_BATCH_SIZE = args['npops']
    N_TOKENS = args['num_latent_tokens']
    N_REPLICATE = args['noffs']
    DIM = args['dim_latent']
    os.makedirs(args['save_path'], exist_ok=True)

    rng_key = jax.random.PRNGKey(args['random_seed'])
    np.random.seed(args['random_seed'])

    recoder = set_recoder(args['logger_path'],)
    with open(os.path.join(os.path.dirname(__file__), '../../configs/experiment_config.json'), 'r') as f:
        model_config_json = json.load(f)
    dit_config_path = model_config_json["dit_config_path"]
    vae_config_path = model_config_json["vae_config_path"]
    dit_params_path = model_config_json["dit_params_path"]
    vae_params_path = model_config_json["vae_params_path"]
    with open(os.path.join(os.path.dirname(__file__), '../../configs/experiment_config.json'), 'r') as f:
        predictor_config_json = json.load(f)
    predictor_config_path = predictor_config_json["predictor_config_path"]
    predictor_params_path = predictor_config_json["predictor_params_path"]

    #### load net
    net_config, train_config, _, global_config = load_infer_config(dit_config_path)
    vae_config, _, data_config, vae_global_config = load_infer_config(vae_config_path)
    dit_net = DiffusionTransformer(net_config, global_config)
    scheduler = GaussianDiffusion(train_config,)
    encoding_net = InferEncoder(vae_config, vae_global_config)
    decoding_net = InferDecoder(vae_config, vae_global_config)

    all_predictor = AllUnifiedLatentPredictor(SCALE_SHIFT, predictor_config_path,)
    solvent_features = all_predictor.load_solvent_features([args["solvent"],] * DEVICE_BATCH_SIZE * N_REPLICATE)

    #### load params
    params, encoder_params, decoder_params = load_infer_params(dit_params_path, vae_params_path,)
    predictor_params = load_ckpt(predictor_params_path)
    pred_fn = functools.partial(all_predictor.predict, params = predictor_params, solvent_features = solvent_features)
    
    #### set inferencer
    beam_size = args['beam_size']
    infer_config = set_infer_config(args, data_config,)
    inferencer = Inferencer(
        encoding_net, decoding_net, encoder_params, decoder_params, infer_config)

    #### define encoder & decoder functions
    with open(os.path.join(os.path.dirname(__file__), '../../molsculptor/train/smiles_alphabet.pkl'), 'rb') as f: # load alphabet
        alphabet: dict = pkl.load(f)
        alphabet = alphabet['symbol_to_idx']
    reverse_alphabet = {v: k for k, v in alphabet.items()}
    encoder_f = functools.partial(
        encoder_function, inferencer = inferencer)
    decoder_f = functools.partial(
        decoder_function, inferencer = inferencer, reverse_alphabet = reverse_alphabet, beam_size = beam_size)
    
    #### define reward functions & constraint functions
    max_val = {'abs': 900, 'emi': 1000, 'loge': 7, 'plqy': 1}
    def reward_function(latents: jax.Array, pred_fn = pred_fn,):
        # latents: (N, npt, d), (not scaled, norm=1)
        latents = safe_l2_normalize(latents, axis = -1) ## double check
        latents = latents.reshape(latents.shape[0], -1) # (N, npt * d)
        pred_labels = pred_fn(latents,)
        # stokes_shift = pred_labels['emi'] - pred_labels['abs']

        if args['label'] in ['abs', 'emi', 'plqy']:
            return jnp.mean((pred_labels[args['label']] - max_val[args['label']]) ** 2), pred_labels
        else:
            return jnp.mean(pred_labels[args['label']]) * (-1), pred_labels
    jit_reward_function = jax.jit(reward_function)
    
    diffusion = DiffusionTFG(
        config = ConfigDict(args['diffusion_config']),
        dit_net = dit_net, dit_params = params,
        scheduler = scheduler, loss_fn = reward_function,
    )

    def replicate_func(x):
        # (npop, ...) -> (npop, r, ...) -> (npop * r, ...)
        repeat_x = np.repeat(x[:, None], N_REPLICATE, axis = 1)
        return repeat_x.reshape(-1, *repeat_x.shape[2:])

    def generation(rng_key,):
        ### init_molecules: dict {'graphs', 'smiles',}, has batch dim.

        """Create initial scores, similarity & constraints.
        Note that we add repeat constraints here to avoid duplicates.
        """
        init_key, rng_key = jax.random.split(rng_key)
        # padding molecules
        # NOTE: we use benzene as the padding molecule, since in our experiment settings, 
        # benzene will not be generated. For validity/uniqueness/novelty calculation,
        # benzene will be treated as 'None'.
        init_molecules: dict = {
            'smiles': np.asarray('c1ccccc1', object),
            'graphs': smi2graph_features('c1ccccc1'),
        }
        init_molecules = expand_batch_dim(DEVICE_BATCH_SIZE, init_molecules)
        init_molecules['latents'] = np.array(encoder_f(init_molecules['graphs']), np.float32)
        
        x = jax.random.normal(init_key, (DEVICE_BATCH_SIZE, N_TOKENS, DIM))
        x = replicate_func(x)
        init_t = 500
        
        mask = jnp.ones((DEVICE_BATCH_SIZE * N_REPLICATE, N_TOKENS), jnp.int32)
        rope_index = \
            jnp.array(
                [np.arange(N_TOKENS),] * (DEVICE_BATCH_SIZE * N_REPLICATE), 
                dtype = jnp.int32).reshape(DEVICE_BATCH_SIZE * N_REPLICATE, N_TOKENS)
        
        """Generate first offsprings"""
        recoder.info(f'Generating init offsprings...')
        prompt_labels, force_drop_ids = diffusion.generate_input_labels(DEVICE_BATCH_SIZE, N_REPLICATE, args['prop_ranges'])
        # x, rng_key = diffusion.jit_noise(x, init_t, init_key)
        x_vanilla, rng_key = diffusion.vanilla_denoise(
            x, init_t, mask, rope_index, rng_key, prompt_labels, force_drop_ids)
        x_tfg, rng_key = diffusion.tfg_denoise(
            x, init_t, mask, rope_index, rng_key, prompt_labels, force_drop_ids)

        decode_molecules_vanilla = decoder_f(
            x_vanilla, replicate_func(init_molecules['smiles']), replicate_func(init_molecules['latents']),
            )
        decode_molecules_tfg = decoder_f(
            x_tfg, replicate_func(init_molecules['smiles']), replicate_func(init_molecules['latents']),
            )
        
        ### scoring: (npop * r,)
        _, pred_labels_vanilla = jit_reward_function(decode_molecules_vanilla['latents'],) # (npop * r, m)
        _, pred_labels_tfg = jit_reward_function(decode_molecules_tfg['latents'],) # (npop * r, m)
        pred_labels_vanilla, pred_labels_tfg = \
            jtu.tree_map(lambda x: np.asarray(x, np.float32), (pred_labels_vanilla, pred_labels_tfg))

        return {
            'tfg': {'molecules': decode_molecules_tfg, 'labels': pred_labels_tfg,},
            'vanilla': {'molecules': decode_molecules_vanilla, 'labels': pred_labels_vanilla,},
        }
    
    #################################################################################
    #                             Running generation                                #
    #################################################################################

    #### recoding info
    recoder.info(f'=====================INPUT ARGS=====================')
    recoder.info("INPUT ARGS:")
    for k, v in args.items():
        recoder.info(f"\t{k}: {v}")
    
    infer_start_time = datetime.datetime.now()
    recoder.info(f'=====================START INFERENCE=====================')
    cached = generation(rng_key,)
    save_path = os.path.join(args['save_path'], f'gradient_guidance_{args['label']}.pkl')
    with open(save_path, 'wb') as f:
        pkl.dump(cached, f)
    
    ## inference done
    recoder.info(f'=====================END INFERENCE=====================')
    tot_time = datetime.datetime.now() - infer_start_time
    recoder.info(f'Inference done, time {tot_time}, results saved to {args['save_path']}')

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--config_path', type = str,)
    parser.add_argument('--save_path', type = str,)
    parser.add_argument('--label', type = str,)
    ags = parser.parse_args()
    with open(ags.config_path, "r", encoding="utf-8") as f:
        args = json.load(f)
        args['save_path'] = ags.save_path
        args['label'] = ags.label
        assert args['label'] in ['abs', 'emi', 'loge', 'plqy']
        args['logger_path'] = os.path.join(ags.save_path, 'log.txt')
    infer(args)