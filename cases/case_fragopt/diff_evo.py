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
from rdkit import Chem
from rdkit.Chem import AllChem
from logging import getLogger, Logger
from ml_collections import ConfigDict
from molsculptor.src.model.diffusion_transformer import DiffusionTransformer
from molsculptor.src.common.utils import safe_l2_normalize
from molsculptor.train.scheduler import GaussianDiffusion
from molsculptor.train.inference import InferEncoder, InferDecoder, Inferencer, smi2graph_features
from molsculptor.utils import SA_reward, expand_batch_dim, encoder_function, decoder_function, \
    has_substructure, find_repeats, sim_function, set_recoder, load_infer_config, \
    load_infer_params, set_infer_config, find_coupling_sites, link_molecules
from molsculptor.utils import DiffusionTFG
from pred_model.train.inference import AllPredictor, AllUnifiedPredictor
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

    # all_predictor = AllPredictor(SCALE_SHIFT, args['predictor_config_paths'], solvent=args["solvent"])
    all_unified_predictor = AllUnifiedPredictor(SCALE_SHIFT, args['predictor_config_path'],)

    #### load params
    params, encoder_params, decoder_params = load_infer_params(
        args['dit_params_path'], args['vae_params_path'],)
    # predictor_params = {
    #     'abs': load_ckpt(args['predictor_params_paths']['abs']),
    #     'loge': load_ckpt(args['predictor_params_paths']['loge']),
    #     'emi': load_ckpt(args['predictor_params_paths']['emi']),
    #     'plqy': load_ckpt(args['predictor_params_paths']['plqy']),
    # }
    predictor_params = load_ckpt(args['predictor_params_path'])
    
    #### set inferencer
    beam_size = args['beam_size']
    infer_config = set_infer_config(args, data_config,)
    inferencer = Inferencer(
        encoding_net, decoding_net, encoder_params, decoder_params, infer_config)
    
    diffusion = DiffusionTFG(
        config = ConfigDict(args['diffusion_config']),
        dit_net = dit_net, dit_params = params,
        scheduler = scheduler, loss_fn = None,
    )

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
        decoder_function, inferencer = inferencer, reverse_alphabet = reverse_alphabet, 
        beam_size = beam_size, n_minus_atms = Chem.MolFromSmiles(args['init_core_smiles']).GetNumAtoms(),)
    
    #### define reward functions & constraint functions
    N_SCORES = 4
    def reward_function(new_smiles,):
        solvent_smiles = None if args["solvent"] is None else [args["solvent"],] * len(new_smiles)
        mol_features, sol_features = all_unified_predictor.load_data(new_smiles, solvent_smiles)
        pred_labels = all_unified_predictor.predict(mol_features, sol_features, predictor_params,)
        stokes_shift = pred_labels['emi'] - pred_labels['abs']

        r1 = (pred_labels['emi'] - 300) / (900 - 300)
        r2 = (stokes_shift - 0) / 200
        r3 = (pred_labels['loge'] - 2) / (7 - 2)
        r4 = (pred_labels['plqy'] - 0) / (1 - 0)
        scores = np.stack([r1, r2, r3, r4], axis = 1) ## (N, 4)
        assert scores.shape[1] == N_SCORES
        return np.round(scores * (-1), 3), pred_labels
    
    def constraint_function(new_smiles,):
        constraints, constraint_scores = [], []
        global UNIQUE_SMILES
        is_repeat, UNIQUE_SMILES = find_repeats(new_smiles, UNIQUE_SMILES)
        constraint_scores.append(is_repeat)
        constraints.append(is_repeat * (-1) + 0.5)
        
        sa_scores = np.asarray(SA_reward(new_smiles), np.float32)
        constraint_scores.append(sa_scores)
        constraints.append(sa_scores - args['sa_threshold'])

        return np.stack(constraints, axis=1), np.stack(constraint_scores, axis=1)
    
    def find_links(frag_smiles, core_smiles, core_anchor_idx):
        frag_mols: list[Chem.Mol] = [Chem.MolFromSmiles(smi) for smi in frag_smiles]
        output_frag_smiles, output_full_smiles, map_idxes = [], [], []
        core_mol = Chem.MolFromSmiles(core_smiles)
        for i, frag_mol in enumerate(frag_mols):
            _coupling_sites = find_coupling_sites(frag_mol)
            for _anchor in _coupling_sites:
                product_mol = link_molecules(frag_mol, core_mol, _anchor, core_anchor_idx)
                if product_mol:
                    _full_smiles = Chem.MolToSmiles(product_mol)
                    if _full_smiles not in output_full_smiles:
                        output_frag_smiles.append(frag_smiles[i])
                        output_full_smiles.append(_full_smiles)
                        map_idxes.append(i)
        return output_frag_smiles, output_full_smiles, np.array(map_idxes, dtype=np.int32)

    def evo_fn(decode_molecules, cached_dict,):
        ## link
        frag_smiles, full_smiles, map_idxes = find_links(
            decode_molecules['smiles'], args['init_core_smiles'], args['core_anchor_idx'])
        molecules = {
            'frag_smiles': frag_smiles,
            'full_smiles': full_smiles,
            'graphs': jtu.tree_map(lambda x: x[map_idxes], decode_molecules['graphs']),
            'latents': decode_molecules['latents'][map_idxes],
        }
        scores, labels = reward_function(full_smiles,)
        constraints, constraint_scores = constraint_function(full_smiles,)
        metrics = {
            'scores': scores,
            'labels': labels,
            'constraints': constraints,
            'constraint_scores': constraint_scores,
        }
        metrics = jtu.tree_map(
            lambda x, y: np.concatenate([x, y], axis = 0), cached_dict['metrics'][-1], metrics)
        choiced_idx = nsga3_constrained_selection(metrics['scores'], DEVICE_BATCH_SIZE, metrics['constraints'],)
        molecules = jtu.tree_map(
            lambda x, y: np.concatenate([x, y], axis = 0)[choiced_idx], cached_dict['molecules'][-1], molecules)
        metrics = jtu.tree_map(lambda x: x[choiced_idx], metrics)
        return molecules, metrics
    
    def replicate_func(x):
        # (npop, ...) -> (npop, r, ...) -> (npop * r, ...)
        repeat_x = np.repeat(x[:, None], N_REPLICATE, axis = 1)
        return repeat_x.reshape(-1, *repeat_x.shape[2:])
    
    #################################################################################
    #                                 Search step                                   #
    #################################################################################

    def diffusion_evo_step(
            step_it: int, x: jax.Array, rng_key: jax.Array, config: ConfigDict, cached: dict):

        diffusion_time_it = config.time[step_it] # pyright: ignore[reportOptionalSubscript]
        """Decoding to molecules: {'graphs', 'frag_smiles', 'full_smiles', 'latents',} 
        Shape of (npop * r, ...)
        """
        decode_molecules = decoder_f(
            x, 
            replicate_func(cached['molecules'][-1]['frag_smiles']), 
            replicate_func(cached['molecules'][-1]['latents']),
            )
        """Evolution Algorithm step.
        We combined the parent population and offsprings.
        """
        molecules, metrics = evo_fn(decode_molecules, cached)
        # for _i in range(metrics['scores'].shape[-1]):
        #     recoder.info(f'Top scores {_i}: {np.sort(metrics['scores'][:, _i])[:4]}')
        for k, v in metrics['labels'].items():
            recoder.info(f'Top predicted {k}: {np.round(np.sort(v)[-4:], 3)}')

        """Updating cached info.
        """
        cached['molecules'].append(molecules)
        cached['metrics'].append(metrics)

        if (step_it + 1) == config.search_steps:
            return x, cached, rng_key

        """Get latents for next generation.
        Renoise and denoise with TFG.
        """
        ### encoding: (npop, npt, d) -> (npop * r, npt, d)
        choiced_x = encoder_f(molecules['graphs'])
        choiced_x = replicate_func(choiced_x)
        choiced_x *= jnp.sqrt(choiced_x.shape[-1]) # scale here

        ### renoise & denoise
        x_out, rng_key = diffusion.jit_noise(choiced_x, diffusion_time_it, rng_key)
        x_out, rng_key = diffusion.vanilla_denoise(
            x_out, diffusion_time_it, cached['mask'], cached['rope_index'], rng_key, cached['prompt_labels'], cached['force_drop_ids'])
        return x_out, cached, rng_key
    
    def diffusion_evo_optimization(config, rng_key, init_core_smiles, init_frag_smiles = None,):
        init_key, rng_key = jax.random.split(rng_key)
        if init_frag_smiles is None:
            init_molecules = {
                'frag_smiles': np.asarray('C', object), # pad frag
                'full_smiles': np.asarray(init_core_smiles, object),
                'graphs': smi2graph_features('C'), 
            }
            init_molecules = expand_batch_dim(DEVICE_BATCH_SIZE, init_molecules)
            init_molecules['latents'] = np.array(encoder_f(init_molecules['graphs']), np.float32)
            init_metrics = {}
            init_metrics['scores'], init_metrics['labels'] = reward_function(init_molecules['full_smiles'],)
            init_metrics['constraints'], init_metrics['constraint_scores'] = constraint_function(init_molecules['full_smiles'],)
            x = jax.random.normal(init_key, (DEVICE_BATCH_SIZE, N_TOKENS, DIM))
            x = replicate_func(x)
            init_t = 500
        else:
            init_full_smiles = Chem.MolToSmiles(link_molecules(
                Chem.MolFromSmiles(init_frag_smiles), 
                Chem.MolFromSmiles(init_core_smiles), 
                args['frag_anchor_idx'], args['core_anchor_idx'],
            ))
            init_molecules = {
                'frag_smiles': np.asarray(init_frag_smiles, object),
                'full_smiles': np.asarray(init_full_smiles, object),
                'graphs': smi2graph_features(init_frag_smiles),
            }
            init_molecules = expand_batch_dim(DEVICE_BATCH_SIZE, init_molecules)
            init_molecules['latents'] = np.array(encoder_f(init_molecules['graphs']), np.float32)
            scores, labels = reward_function(init_molecules['full_smiles'],)
            constraints, constraint_scores = constraint_function(init_molecules['full_smiles'],)
            init_metrics = {
                'scores': scores,
                'labels': labels,
                'constraints': constraints,
                'constraint_scores': constraint_scores,
            }
            x = init_molecules['latents']
            x *= jnp.sqrt(x.shape[-1]) # scale here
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
        x, rng_key = diffusion.jit_noise(x, init_t, init_key)
        x, rng_key = diffusion.vanilla_denoise(
            x, init_t, mask, rope_index, rng_key, prompt_labels, force_drop_ids)
        cached = {
            'mask': mask, 'rope_index': rope_index,
            'prompt_labels': prompt_labels, 'force_drop_ids': force_drop_ids,
            'molecules': [init_molecules,], 'metrics': [init_metrics,],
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
    recoder.info(f'=====================INPUT ARGS=====================')
    recoder.info("INPUT ARGS:")
    for k, v in args.items():
        recoder.info(f"\t{k}: {v}")
    time_schedule = np.random.randint(args['t_min'], args['t_max'], size = (TOTAL_STEP,))
    search_config = ConfigDict({
        'time': time_schedule, 'eq_steps': N_EQ_STEPS, 'search_steps': TOTAL_STEP,
        'constraint_weights': None,})
    infer_start_time = datetime.datetime.now()
    recoder.info(f'=====================START INFERENCE=====================')
    cached = diffusion_evo_optimization(search_config, rng_key, args['init_core_smiles'], args['init_frag_smiles'])
    save_file = {
        'frag_smiles': [mols['frag_smiles'] for mols in cached['molecules']],
        'full_smiles': [mols['full_smiles'] for mols in cached['molecules']],
        'scores': [mets['scores'] for mets in cached['metrics']],
        'labels': [mets['labels'] for mets in cached['metrics']],
        'constraints': [mets['constraints'] for mets in cached['metrics']],
        'constraint_scores': [mets['constraint_scores'] for mets in cached['metrics']],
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