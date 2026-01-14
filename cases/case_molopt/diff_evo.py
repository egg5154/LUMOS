"""
    Main script for diffusion-evolution.
    From MolSculptor: https://github.com/egg5154/MolSculptor
"""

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
from pred_model.train.inference import AllLatentPredictor, AllUnifiedLatentPredictor
from pred_model.net.predictor import Predictor
from pred_model.utils import load_ckpt

from pymoo.algorithms.moo.unsga3 import UNSGA3
from pymoo.core.survival import Survival
from pymoo.core.problem import Problem
from pymoo.core.population import Population
from pymoo.util.ref_dirs import get_reference_directions

class ConstrProblem(Problem):
    def __init__(self, n_obj:int, n_ieq:int=0, n_eq:int=0):
        super().__init__(n_var=1, n_obj=n_obj, n_ieq_constr=n_ieq, n_eq_constr=n_eq, xl=0.0, xu=1.0)
    def _evaluate(self, X, out, *args, **kwargs):
        pass

def nsga3_constrained_selection(F: np.ndarray, npop: int, G: np.ndarray = None, n_partitions: int = None):
    n, m = F.shape
    assert npop <= n
    # breakpoint()
    if n_partitions is None:
        for p in range(1, 100):
            hp = math.comb(p + m - 1, m - 1)
            if hp > npop: 
                n_partitions = p - 1
                break

    ref_dirs = get_reference_directions("das-dennis", m, n_partitions=n_partitions)
    algorithm = UNSGA3(ref_dirs=ref_dirs, pop_size=npop)
    X = np.arange(n).reshape(-1, 1)
    fields = {"X": X, "F": F}
    if G is not None: 
        fields["G"] = G
        n_ieq = G.shape[1]
    else:
        n_ieq = 0
    pop = Population.new(**fields)
    problem = ConstrProblem(n_obj=m, n_ieq=n_ieq, n_eq=0)
    selector: Survival = algorithm.survival
    survivors = selector.do(problem=problem, pop=pop, n_survive=npop, algorithm=algorithm)
    return np.array([ind.X.item() for ind in survivors])


SCALE_SHIFT = {
    'abs': (104, 457), 'emi': (93, 523), 'plqy': (1, 0), 'loge': (1.3, 10.4),
}
UNIQUE_SMILES = []
def infer(args: dict,):

    #################################################################################
    #               Setting constants, recoder and loading networks                 #
    #################################################################################

    #### set constants
    TOTAL_STEP = args['total_step']
    DEVICE_BATCH_SIZE = args['npops']
    N_TOKENS = args['num_latent_tokens']
    N_EQ_STEPS = args['eq_steps']
    N_REPLICATE = args['noffs']
    DIM = args['dim_latent']
    os.makedirs(args['save_path'], exist_ok=True)

    rng_key = jax.random.PRNGKey(args['random_seed'])
    np.random.seed(args['random_seed'])

    recoder = set_recoder(args['logger_path'],)

    #### load net
    net_config, train_config, _, global_config = load_infer_config(args['dit_config_path'])
    vae_config, _, data_config, vae_global_config = load_infer_config(args['vae_config_path'])
    dit_net = DiffusionTransformer(net_config, global_config)
    scheduler = GaussianDiffusion(train_config,)
    encoding_net = InferEncoder(vae_config, vae_global_config)
    decoding_net = InferDecoder(vae_config, vae_global_config)

    all_predictor = AllUnifiedLatentPredictor(SCALE_SHIFT, args['predictor_config_path'])

    #### load params
    params, encoder_params, decoder_params = load_infer_params(
        args['dit_params_path'], args['vae_params_path'],)
    predictor_params = load_ckpt(args['predictor_params_path'])
    solvent_features = all_predictor.load_solvent_features([args["solvent"],] * DEVICE_BATCH_SIZE * N_REPLICATE)
    pred_fn = functools.partial(all_predictor.predict, params = predictor_params, solvent_features = solvent_features)
    
    #### set inferencer
    beam_size = args['beam_size']
    infer_config = set_infer_config(args, data_config,)
    inferencer = Inferencer(
        encoding_net, decoding_net, encoder_params, decoder_params, infer_config)

    #################################################################################
    #                    Defining functions for searching steps                     #
    #################################################################################

    #### define encoder & decoder functions
    with open(args['alphabet_path'], 'rb') as f: # load alphabet
        alphabet: dict = pkl.load(f)
        alphabet = alphabet['symbol_to_idx']
    reverse_alphabet = {v: k for k, v in alphabet.items()}
    encoder_f = functools.partial(
        encoder_function, inferencer = inferencer)
    decoder_f = functools.partial(
        decoder_function, inferencer = inferencer, reverse_alphabet = reverse_alphabet, beam_size = beam_size)
    
    #### define reward functions & constraint functions
    n_scores = 4
    def reward_function(latents: jax.Array, weights = jnp.asarray(args['reward_weights'], jnp.float32), pred_fn = pred_fn):
        # latents: (N, npt, d), (not scaled, norm=1)
        latents = safe_l2_normalize(latents, axis = -1) ## double check
        latents = latents.reshape(latents.shape[0], -1) # (N, npt * d)
        pred_labels = pred_fn(latents,)
        stokes_shift = pred_labels['emi'] - pred_labels['abs']

        r1 = (pred_labels['emi'] - 300) / (900 - 300)
        # penalize too large/small r1
        pen_const = 10
        r1 = jnp.where(r1 < 2, r1, (r1 - 2) * (-pen_const) + 2)
        r1 = jnp.where(r1 > -0.25, r1, pen_const * (r1 + 0.25) - 0.25)
        r2 = stokes_shift / 200
        r3 = (pred_labels['loge'] - 2) / (7 - 2)
        r4 = pred_labels['plqy']
        r5 = (pred_labels['abs'] - 300) / (900 - 300)
        # penalize too large/small r5
        r5 = jnp.where(r5 < 2, r5, (r5 - 2) * (-pen_const) + 2)
        r5 = jnp.where(r5 > -0.25, r5, pen_const * (r5 + 0.25) - 0.25)
        scores = jnp.stack([r1, r3, r4, r5], axis = 1) * (-1) ## (N, 4)
        nsga_scores = jnp.stack([r1, r2, r3, r4], axis = 1) * (-1) ## (N, 4)
        assert nsga_scores.shape[1] == n_scores
        return jnp.sum(scores * weights[None, :],), (nsga_scores, pred_labels)
    jit_reward_function = jax.jit(reward_function)
    
    diffusion = DiffusionTFG(
        config = ConfigDict(args['diffusion_config']),
        dit_net = dit_net, dit_params = params,
        scheduler = scheduler, loss_fn = reward_function,
    )
    
    def constraint_function(molecule_dict,):
        smiles = molecule_dict['smiles']
        constraints, constraint_scores = [], []
        global UNIQUE_SMILES
        is_repeat, UNIQUE_SMILES = find_repeats(smiles, UNIQUE_SMILES)
        constraint_scores.append(is_repeat)
        constraints.append(is_repeat * (-1) + 0.5)

        tanimoto_sim = sim_function(smiles, np.array([args['init_smiles'],] * len(smiles), object),)
        constraint_scores.append(tanimoto_sim)
        constraints.append((tanimoto_sim > args['tanimoto_threshold']) * (-1) + 0.5)

        return np.stack(constraints, axis=1), np.stack(constraint_scores, axis=1)

    def replicate_func(x):
        # (npop, ...) -> (npop, r, ...) -> (npop * r, ...)
        repeat_x = np.repeat(x[:, None], N_REPLICATE, axis = 1)
        return repeat_x.reshape(-1, *repeat_x.shape[2:])
    
    #################################################################################
    #                                 Search step                                   #
    #################################################################################

    def diffusion_evo_step(
            step_it: int, x: jax.Array, rng_key: jax.Array, config: ConfigDict, cached: dict):

        diffusion_time_it = config.time[step_it]
        """Decoding to molecules: {'graphs', 'smiles', 'latents',} 
        Shape of (npop * r, ...)
        """
        decode_molecules = decoder_f(
            x, replicate_func(cached['molecules'][-1]['smiles']), replicate_func(cached['molecules'][-1]['latents']),
            )
        
        ### scoring: (npop * r,)
        _, (scores, labels) = jit_reward_function(decode_molecules['latents'],) # (npop * r, m)
        # print(jtu.tree_map(lambda arr: (arr.max(), arr.min()), labels))
        # breakpoint()
        scores, labels = jtu.tree_map(lambda arr: np.round(np.asarray(arr), 2), (scores, labels))
        constraints, constraint_scores = constraint_function(decode_molecules,) # (npop * r, c)
        
        """Evolution Algorithm step.
        We combined the parent population and offsprings.
        """
        scores = np.concatenate([cached['scores'][-1], scores], axis = 0) # (npop * r + npop, m)
        labels = jtu.tree_map(
            lambda x, y: np.concatenate([x, y], axis = 0), cached['labels'][-1], labels)
        constraints = np.concatenate([cached['constraints'][-1], constraints], axis = 0) # (npop * r + npop, c)
        constraint_scores = np.concatenate([cached['constraint_scores'][-1], constraint_scores], axis = 0) # (npop * r + npop, c)
        decode_molecules = jtu.tree_map(
            lambda x, y: np.concatenate([x, y], axis = 0), cached['molecules'][-1], decode_molecules)
        choiced_idx = nsga3_constrained_selection(scores, DEVICE_BATCH_SIZE, constraints,)
        choiced_molecules = jtu.tree_map(lambda x: x[choiced_idx], decode_molecules) ## (npop, ...)
        choiced_scores = scores[choiced_idx] ## (npop, m)
        choiced_labels = jtu.tree_map(lambda x: x[choiced_idx], labels) ## (npop, ...)
        choiced_constraints = constraints[choiced_idx] ## (npop, c)
        choiced_constraint_scores = constraint_scores[choiced_idx] ## (npop, c)
        for _i in range(choiced_scores.shape[-1]):
            recoder.info(f'Top scores {_i}: {np.sort(choiced_scores[:, _i])[:4]}')
        
        """Updating cached info.
        """
        cached['molecules'].append(choiced_molecules)
        cached['scores'].append(choiced_scores)
        cached['constraint_scores'].append(choiced_constraint_scores)
        cached['constraints'].append(choiced_constraints)
        cached['labels'].append(choiced_labels)

        if step_it == config.search_steps - 1:
            return x, cached, rng_key

        """Get latents for next generation.
        Renoise and denoise with TFG.
        """
        ### encoding: (npop, npt, d) -> (npop * r, npt, d)
        choiced_x = encoder_f(choiced_molecules['graphs'])
        choiced_x = replicate_func(choiced_x)
        choiced_x *= jnp.sqrt(choiced_x.shape[-1]) # scale here

        ### renoise & denoise
        x_out, rng_key = diffusion.jit_noise(choiced_x, diffusion_time_it, rng_key)
        # x_out, rng_key = diffusion.vanilla_denoise(
        #     x_out, diffusion_time_it, cached['mask'], cached['rope_index'], rng_key, cached['prompt_labels'], cached['force_drop_ids'])
        x_out, rng_key = diffusion.tfg_denoise(
            x_out, diffusion_time_it, cached['mask'], cached['rope_index'], rng_key, cached['prompt_labels'], cached['force_drop_ids'])
        return x_out, cached, rng_key
    
    #################################################################################
    #                            Defining main function                             #
    #################################################################################

    def diffusion_evo_optimization(config, rng_key, init_smiles = None,):
        ### init_molecules: dict {'graphs', 'smiles',}, has batch dim.

        """Create initial scores, similarity & constraints.
        Note that we add repeat constraints here to avoid duplicates.
        """
        init_key, rng_key = jax.random.split(rng_key)
        if init_smiles is None:
            # denovo    
            init_molecules: dict = {
                'scores': np.asarray([1e2,] * n_scores, np.float32),
                'smiles': np.asarray('c1ccccc1', object),
                'graphs': smi2graph_features('c1ccccc1'),
            }
            init_molecules = expand_batch_dim(DEVICE_BATCH_SIZE, init_molecules)
            init_scores = init_molecules.pop('scores')
            init_molecules['latents'] = np.array(encoder_f(init_molecules['graphs']), np.float32)
            init_constraints, init_constraint_scores = constraint_function(init_molecules)
            init_labels = {
                'abs': np.asarray([1e2,] * DEVICE_BATCH_SIZE * N_REPLICATE, np.float32),
                'loge': np.asarray([1e2,] * DEVICE_BATCH_SIZE * N_REPLICATE, np.float32),
                'emi': np.asarray([1e2,] * DEVICE_BATCH_SIZE * N_REPLICATE, np.float32),
                'plqy': np.asarray([1e2,] * DEVICE_BATCH_SIZE * N_REPLICATE, np.float32),
            }
            
            x = jax.random.normal(init_key, (DEVICE_BATCH_SIZE, N_TOKENS, DIM))
            x = replicate_func(x)
            init_t = 500
        else:
            ## TODO: add input scores
            init_molecules = {
                'smiles': np.asarray(init_smiles, object),
                'graphs': smi2graph_features(init_smiles),
            }
            init_molecules = expand_batch_dim(DEVICE_BATCH_SIZE, init_molecules)
            x = encoder_f(init_molecules['graphs']) ## (npop, npt, dim)
            init_molecules['latents'] = np.array(x, np.float32)
            init_scores, init_labels = jax.tree_util.tree_map(
                lambda x: np.asarray(x)[:DEVICE_BATCH_SIZE], jit_reward_function(replicate_func(x),)[1]) # (npop, ...)
            init_constraints, init_constraint_scores = constraint_function(init_molecules)
            
            x = x * jnp.sqrt(x.shape[-1]) # scale here
            x = replicate_func(x) ## (npop * r, npt, dim)
            init_t = (args['t_min'] + args['t_max']) // 2
        mask = jnp.ones((DEVICE_BATCH_SIZE * N_REPLICATE, N_TOKENS), jnp.int32)
        rope_index = \
            jnp.array(
                [np.arange(N_TOKENS),] * (DEVICE_BATCH_SIZE * N_REPLICATE), 
                dtype = jnp.int32).reshape(DEVICE_BATCH_SIZE * N_REPLICATE, N_TOKENS)
        
        """Generate first offsprings"""
        recoder.info(f'Generating init offsprings...')
        prompt_labels, force_drop_ids = diffusion.generate_input_labels(DEVICE_BATCH_SIZE, N_REPLICATE, args['prop_ranges'])
        # x, rng_key = diffusion.jit_noise(x, init_t, init_key)
        # x, rng_key = diffusion.vanilla_denoise(
        #     x, init_t, mask, rope_index, rng_key, prompt_labels, force_drop_ids)
        x, rng_key = diffusion.tfg_denoise(
            x, init_t, mask, rope_index, rng_key, prompt_labels, force_drop_ids)
        cached = {
            'mask': mask, 
            'rope_index': rope_index,
            'prompt_labels': prompt_labels,
            'force_drop_ids': force_drop_ids,
            'molecules': [init_molecules,],
            'scores': [init_scores],
            'labels': [init_labels],
            'constraints': [init_constraints],
            'constraint_scores': [init_constraint_scores],
        }

        """Evolution loop"""
        recoder.info(f'Starting search, total steps = {config.search_steps}')
        for step in range(config.search_steps):
            recoder.info(f'----------------------------------------------------------------')
            recoder.info(f'Searching step {step + 1}, noise mutation steps {config.time[step]}')
            x, cached, rng_key = diffusion_evo_step(step, x, rng_key, config, cached)
        recoder.info(f'----------------------------------------------------------------')

        return cached
    
    #################################################################################
    #                               Running search                                  #
    #################################################################################

    #### recoding info
    # args_dict = vars(args)
    recoder.info(f'=====================INPUT ARGS=====================')
    recoder.info("INPUT ARGS:")
    for k, v in args.items():
        recoder.info(f"\t{k}: {v}")
    
    time_schedule = np.random.randint(args['t_min'], args['t_max'], size = (TOTAL_STEP,))
    # time_schedule = np.linspace(args['t_max'], args['t_min'], TOTAL_STEP,).astype(np.int32)
    search_config = ConfigDict({
        'time': time_schedule, 'eq_steps': N_EQ_STEPS, 'search_steps': TOTAL_STEP,
        'constraint_weights': None,})
    infer_start_time = datetime.datetime.now()
    recoder.info(f'=====================START INFERENCE=====================')
    cached = diffusion_evo_optimization(search_config, rng_key, args['init_smiles'],)
    save_file = {
        'smiles': [mol['smiles'] for mol in cached['molecules']],
        'scores': cached['scores'],
        'labels': cached['labels'],
        'constraints': cached['constraints'],
        'constraint_scores': cached['constraint_scores'],
    }
    save_path = os.path.join(args['save_path'], f'diffusion_evo_opt.pkl')
    with open(save_path, 'wb') as f:
        pkl.dump(save_file, f)
    
    ## inference done
    recoder.info(f'=====================END INFERENCE=====================')
    tot_time = datetime.datetime.now() - infer_start_time
    recoder.info(f'Inference done, time {tot_time}, results saved to {args['save_path']}')

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--config_path', type = str,)
    parser.add_argument('--save_path', type = str,)
    ags = parser.parse_args()
    with open(ags.config_path, "r", encoding="utf-8") as f:
        args = json.load(f)
        args['save_path'] = ags.save_path
        args['logger_path'] = os.path.join(ags.save_path, 'log.txt')
    infer(args)