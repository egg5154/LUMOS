import pandas as pd
import pickle as pkl
import numpy as np
import argparse
import os

os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = ".95"

import jax
import json
print("Default JAX backend:", jax.default_backend())
print("Available JAX devices:", jax.devices())
import jax.numpy as jnp
import copy
import optax
import multiprocessing as mp
import datetime

import argparse
def arg_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--train_csv_path", type=str, required=True, help="Path to the training data CSV file.")
    parser.add_argument("--eval_csv_path", type=str, required=True, help="Path to the evaluation data CSV file.")
    parser.add_argument("--test_csv_path", type=str, required=True, help="Path to the test data CSV file.")
    parser.add_argument("--save_ckpt_path", type=str, required=True, help="Path to save checkpoints.")
    parser.add_argument("--n_total_steps", type=int, required=True, help="Total number of training steps.")
    parser.add_argument("--lr_range", type=float, nargs=2, required=True, help="Learning rate range (min max).")
    parser.add_argument("--batch_size", type=int, required=True, help="Training batch size.")
    parser.add_argument("--eval_batch_size", type=int, required=True, help="Evaluation batch size.")
    parser.add_argument("--n_save_steps", type=int, default=1000, help="Number of steps between saving checkpoints.")
    parser.add_argument("--n_callback_steps", type=int, default=100, help="Number of steps between callbacks.")
    parser.add_argument("--config_path", type=str, default=None, help="Path to the configuration file.")
    parser.add_argument("--load_params_path", type=str, default=None, help="Path to load model parameters from.")
    parser.add_argument("--load_opt_state_path", type=str, default=None, help="Path to load optimizer state from.")
    parser.add_argument("--use_ema", action='store_true', default=False, help="Use exponential moving average of parameters.")
    parser.add_argument("--vae_config_path", type=str, default=None, help="Path to autoencoder configuration file.")
    parser.add_argument("--vae_params_path", type=str, default=None, help="Path to autoencoder parameters file.")
    parser.add_argument("--use_latent", action='store_true', default=False, help="Training LSP or AGP model. If set, train LSP model.")
    args = parser.parse_args()
    return args

args = arg_parse()

from jax.tree_util import tree_map, tree_map_with_path, DictKey
from ml_collections import ConfigDict
from pred_model.train.utils import set_recoder, print_net_params_count, create_batched_list
from pred_model.train.dataloader import TrainDataLoader
from pred_model.utils import load_ckpt, save_ckpt, set_scale_shift
from molsculptor.train.inference import InferEncoder
from molsculptor.utils import load_infer_config
if args.use_latent:
    from pred_model.net.predictor import UnifiedLatentConcatPredictor as UnifiedPredictor
else:
    from pred_model.net.predictor import UnifiedPredictor

def save_config(global_config, train_config, net_config, save_path):
    # with open(os.path.join(save_path, 'config.pkl'), 'wb') as f:
    #     pkl.dump({
    #         'global_config': global_config,
    #         'train_config': train_config,
    #         'net_config': net_config,
    #     }, f)
    ## save json
    with open(os.path.join(save_path, 'config.json'), 'w') as f:
        json.dump({
            'global_config': global_config,
            'train_config': train_config,
            'net_config': net_config,
        }, f, indent=4)

def set_train_config(n_total_steps, min_lr, max_lr):
    return {
        'learning_rate': {
            'min': min_lr,
            'max': max_lr,
            'warmup_steps': min(1000, n_total_steps // 10),
            'decay_steps': n_total_steps,
        },
        'weight_decay': 1e-2,
    }

def mse_loss(target, pred,):
    return jnp.mean((target - pred) ** 2)

def main(args):

    os.makedirs(args.save_ckpt_path, exist_ok=True)
    np.random.seed(args.seed)
    recoder = set_recoder(os.path.join(args.save_ckpt_path, 'train.log'))

    """
        Print info
    """
    args_dict = vars(args)
    recoder.info("INPUT ARGS:")
    for k, v in args_dict.items():
        recoder.info(f"\t{k}: {v}")

    """
        Load config
    """
    # json config
    with open(args.config_path, 'r') as f:
        config_dicts = json.load(f)
    global_config = config_dicts['global_config']
    net_config = config_dicts['net_config']
    train_config = set_train_config(args.n_total_steps, *args.lr_range)
    ## save config
    save_config(global_config, train_config, net_config, args.save_ckpt_path)
    global_config, train_config, net_config = ConfigDict(global_config), ConfigDict(train_config), ConfigDict(net_config)
    data_config = {
        'seed': args.seed,
        'nworker': mp.cpu_count() // 4,
        'label_col_name': ['abs', 'emi', 'e', 'plqy'],
        'sparse_flag': not args.use_latent,
        'n_max_neighbor': 5,
        'n_pad_mol': 128, 'n_pad_sol': 16,
    }
    data_config = set_scale_shift(data_config)
    data_config = ConfigDict(data_config)
    recoder.info(f"Data scale and shift: {data_config.scale}, {data_config.shift}")
    # loss_fn = mse_loss
    # eval_loss_fn = mse_loss

    data_loader = TrainDataLoader(
        df_path=args.train_csv_path,
        config=data_config,
        logger=recoder,
    )
    eval_data_loader = TrainDataLoader(
        df_path=args.eval_csv_path,
        config=data_config,
        logger=recoder,
    )
    test_data_loader = TrainDataLoader(
        df_path=args.test_csv_path,
        config=data_config,
        logger=recoder,
    )

    """
        Set network & optimizer
    """
    if args.use_latent:
        vae_config, _, _, vae_global_config = load_infer_config(args.vae_config_path)
        encoding_net = InferEncoder(vae_config, vae_global_config)
    net = UnifiedPredictor(net_config, global_config)
    ### for adamw mask
    def weight_decay_kernel_mask(param_dict: dict[jax.Array]):
        def _fn(path, arr):
            if DictKey('kernel') in path:
                return True
            return False
        return tree_map_with_path(_fn, param_dict)

    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(
            learning_rate = optax.warmup_cosine_decay_schedule(
                init_value = train_config.learning_rate.min, # pyright: ignore[reportOptionalMemberAccess]
                peak_value = train_config.learning_rate.max, # pyright: ignore[reportOptionalMemberAccess]
                warmup_steps = train_config.learning_rate.warmup_steps, # pyright: ignore[reportOptionalMemberAccess]
                decay_steps = train_config.learning_rate.decay_steps, # pyright: ignore[reportOptionalMemberAccess]
                end_value = train_config.learning_rate.min, # pyright: ignore[reportOptionalMemberAccess]
            ),
            weight_decay = train_config.weight_decay,
            mask = weight_decay_kernel_mask,
        ),
    )
    rng_key = jax.random.PRNGKey(args.seed)

    """
        Init net / optimizer / data
    """
    if args.load_params_path:
        net_params = load_ckpt(args.load_params_path)
    else:
        init_features, _ = data_loader.get_data(0)
        if args.use_latent:
            net_params = net.init(rng_key, jnp.ones((1, 512), jnp.float32), init_features[1],)
        else:
            net_params = net.init(rng_key, *init_features,)
        save_path = os.path.join(
            args.save_ckpt_path, f"params_step0.pkl"
        )
        save_ckpt(save_path, net_params)
    if args.use_latent:
        with open(args.vae_params_path, 'rb') as f:
            vae_params = pkl.load(f)
            vae_params = tree_map(lambda x: jnp.asarray(x), vae_params)
        encoder_params = {
            'Encoder_0': vae_params['params']['generator']['Encoder_0'],
            'Dense_0': vae_params['params']['generator']['Dense_0'],
        }
    recoder.info(f"Total number of parameters: {print_net_params_count(net_params)}.")
    if args.load_opt_state_path:
        opt_state = load_ckpt(args.load_opt_state_path)
    else:
        opt_state = optimizer.init(net_params,)
        save_path = os.path.join(
            args.save_ckpt_path, f"opt_state_step0.pkl"
        )
        save_ckpt(save_path, opt_state)
    def _forward(params: dict, batch_data: tuple, batch_label: jax.Array, rng_key,):
        y = jnp.stack([batch_label[label] for label in data_config.label_col_name], axis=-1) # (B, n_props)
        y_mask = ~jnp.isnan(y)
        drop_key, rng_key = jax.random.split(rng_key)
        if args.use_latent:
            mol_features, sol_features, _ = batch_data
            latents = encoding_net.apply(
                {'params': encoder_params}, mol_features['atom_features'], mol_features['bond_features'])
            latents = latents.reshape((latents.shape[0], -1))
            pred_dict = net.apply(params, latents, sol_features, rngs={'dropout': drop_key})
        else:
            pred_dict = net.apply(params, *batch_data, rngs={'dropout': drop_key})
        y_hat = jnp.stack([pred_dict[label] for label in data_config.label_col_name], axis=-1) # (B, n_props)
        assert y.ndim == y_hat.ndim
        loss = jnp.sum(jnp.square((y - y_hat) * y_mask)) / jnp.sum(y_mask) # mse
        return loss, (y_hat, rng_key)
    _forward_and_backward = jax.value_and_grad(_forward, has_aux=True)
    
    # @functools.partial(jax.jit, donate_argnames=('params', 'opt_state'))
    @jax.jit
    def _train_one_step(batch_data: tuple, batch_label: jax.Array, params: dict, opt_state: dict, rng_key):
        loss, grad = _forward_and_backward(params, batch_data, batch_label, rng_key)
        loss, (pred, rng_key) = loss
        params_update, opt_state = optimizer.update(grad, opt_state, params)
        params = optax.apply_updates(params, params_update)
        return loss, params, opt_state, rng_key
    
    eval_net = copy.deepcopy(net)
    eval_net.global_config.dropout_flag = False
    @jax.jit
    def _eval_one_step(batch_data: dict, batch_label: jax.Array, params: dict,):
        y = jnp.stack([batch_label[label] for label in data_config.label_col_name], axis=-1) # (B, n_props)
        y_mask = ~jnp.isnan(y)
        if args.use_latent:
            mol_features, sol_features, _ = batch_data
            latents = encoding_net.apply(
                {'params': encoder_params}, mol_features['atom_features'], mol_features['bond_features'])
            latents = latents.reshape((latents.shape[0], -1))
            pred_dict = eval_net.apply(params, latents, sol_features)
        else:
            pred_dict = eval_net.apply(params, *batch_data)
        y_hat = jnp.stack([pred_dict[label] for label in data_config.label_col_name], axis=-1) # (B, n_props)
        assert y.ndim == y_hat.ndim
        loss = None
        return loss, (y, y_hat)
    
    pre_load_eval_data = eval_data_loader.get_batched_data(
        0, int(np.ceil(eval_data_loader.data_size / args.eval_batch_size)), args.eval_batch_size,)
    
    def eval(params, eval_data, eval_data_size,):
        
        def _restore_loge(label):
            label = np.expm1(label)
            label = np.where(label < 0, np.zeros_like(label), label)
            label = np.log10(label + 1e-12)
            return label

        bs = args.eval_batch_size
        n_steps = int(np.ceil(eval_data_size / bs))
        pred_labels, true_labels = [], []
        for step in range(n_steps):

            start_it = step * bs
            stop_it = start_it + bs
            batch_data = jax.tree_util.tree_map(lambda x: jnp.asarray(x[start_it: stop_it]), eval_data)
            _loss, (true, pred) = _eval_one_step(*batch_data, params)
            pred_labels.append(np.asarray(pred))
            true_labels.append(np.asarray(true))
        # breakpoint()
        pred_labels = np.concatenate(pred_labels, axis=0)[:eval_data_size] # (n_data, out)
        true_labels = np.concatenate(true_labels, axis=0)[:eval_data_size] # (n_data, out)
        labels_mask = ~np.isnan(true_labels)
        true_labels = np.nan_to_num(true_labels, nan=0)
        eval_loss = np.sum(np.square(true_labels - pred_labels) * labels_mask) / \
            np.sum(labels_mask)
        pred_labels_restore = {
            k: pred_labels[:, i] * data_config.scale[0, i] + data_config.shift[0, i]
            for i, k in enumerate(data_config.label_col_name)
        }
        pred_labels_restore['e'] = _restore_loge(pred_labels_restore['e'])
        true_labels_restore = {
            k: true_labels[:, i] * data_config.scale[0, i] + data_config.shift[0, i]
            for i, k in enumerate(data_config.label_col_name)
        }
        true_labels_restore['e'] = _restore_loge(true_labels_restore['e'])
        # breakpoint()
        restore_eval_loss = {}
        for i, k in enumerate(data_config.label_col_name):
            # mask = ~np.isnan(true_labels_restore[k])
            mask = labels_mask[:, i]
            true_labels_restore[k + '_mask'] = mask
            restore_eval_loss[k] = np.sum(
                (true_labels_restore[k] - pred_labels_restore[k]) ** 2 * mask
            ) / np.sum(mask)
        return eval_loss, restore_eval_loss, (pred_labels_restore, true_labels_restore)

    os.makedirs(os.path.join(args.save_ckpt_path, 'params'), exist_ok=True)
    os.makedirs(os.path.join(args.save_ckpt_path, 'opt_states'), exist_ok=True)
    
    ## train loop
    n_total_steps = args.n_total_steps
    n_save_steps = args.n_save_steps
    n_callback_steps = args.n_callback_steps
    best_eval_loss, best_restore_eval_loss, _ = \
        eval(net_params, pre_load_eval_data, eval_data_loader.data_size)
    best_step = 0
    best_params, best_opt_state = net_params, opt_state
    if args.use_ema:
        averaged_params = copy.deepcopy(net_params)

    recoder.info(f'Start training, total steps = {n_total_steps}.')
    recoder.info(f'Current eval loss = {best_eval_loss:.3f}')
    for k, v in best_restore_eval_loss.items():
        recoder.info(f'\t{k} restore eval loss: {v:.3f}')
    start_time = datetime.datetime.now()
    t_0 = datetime.datetime.now()

    steps_per_epoch = int(np.ceil(data_loader.data_size / args.batch_size))
    pre_load_train_data = data_loader.get_batched_data(0, steps_per_epoch, args.batch_size,)
    all_batches = create_batched_list(pre_load_train_data, args.batch_size)
    for step in range(0, n_total_steps):

        if (step % steps_per_epoch == 0) and (step > 0):
            np.random.shuffle(all_batches)
            
        batch_tree = all_batches[step % steps_per_epoch]
        batch_data, batch_label = jax.tree_util.tree_map(jnp.asarray, batch_tree)

        ### train
        loss, net_params, opt_state, rng_key = _train_one_step(batch_data, batch_label, net_params, opt_state, rng_key)
        if args.use_ema:
            averaged_params = jax.jit(optax.incremental_update)(net_params, averaged_params, 0.01)
        if (step + 1) % n_callback_steps == 0:
            eval_params = averaged_params if args.use_ema else net_params
            eval_loss, restore_eval_loss, _ = eval(eval_params, pre_load_eval_data, eval_data_loader.data_size)
            recoder.info(f"Step {step + 1:<5d} | train loss: {loss:.6f} | eval loss: {eval_loss:.6f} | time: {datetime.datetime.now() - t_0}")
            for k, v in restore_eval_loss.items():
                recoder.info(f'\t{k} restore eval loss: {v:.6f}')
            t_0 = datetime.datetime.now()
            if eval_loss < best_eval_loss:
                best_eval_loss, best_params, best_step = eval_loss, copy.deepcopy(eval_params), (step + 1)
        
        if (step + 1) % n_save_steps == 0:
            save_ckpt(os.path.join(args.save_ckpt_path, 'params', f'params_step{step + 1}.pkl'), net_params)
            save_ckpt(os.path.join(args.save_ckpt_path, 'opt_states', f'opt_state_step{step + 1}.pkl'), opt_state)
    
    end_time = datetime.datetime.now()
    recoder.info(f"Training completed | time: {end_time - start_time}")
    recoder.info(f"Best eval loss: {best_eval_loss:.6f} at step {best_step}")
    save_ckpt(os.path.join(args.save_ckpt_path, f'best_params.pkl'), best_params)

    ### test set evaluation
    pre_load_test_data = test_data_loader.get_batched_data(
        0, int(np.ceil(test_data_loader.data_size / args.eval_batch_size)), args.eval_batch_size,)
    test_loss, test_restore_loss, (test_pred, test_true) = eval(
        best_params, eval_data = pre_load_test_data, eval_data_size = test_data_loader.data_size)
    recoder.info(f"Test MSE: {test_loss:.3f}")
    for k, v in test_restore_loss.items():
        recoder.info(f'\t{k} restore test MSE: {v:.3f}')
    df = {
        'pred_' + k: v for k, v in test_pred.items()
    }
    df.update({
        'true_' + k: v for k, v in test_true.items()
    })
    df = pd.DataFrame(df)
    # breakpoint()
    df.to_csv(os.path.join(args.save_ckpt_path, 'test_pred.csv'), index=False)

if __name__ == "__main__":
    main(args)