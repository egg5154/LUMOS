import functools
import pandas as pd
import pickle as pkl
import numpy as np
import argparse
import os
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = ".95"

import jax
print("Default JAX backend:", jax.default_backend())
print("Available JAX devices:", jax.devices())
import jax.numpy as jnp
import copy
import optax
import multiprocessing as mp
import datetime
import sys
import json
import argparse

def arg_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--train_csv_path", type=str, required=True, help="Path to training dataset csv file.")
    parser.add_argument("--eval_csv_path", type=str, required=True, help="Path to evaluation dataset csv file.")
    parser.add_argument("--test_csv_path", type=str, required=True, help="Path to test dataset csv file.")
    parser.add_argument("--save_ckpt_path", type=str, required=True, help="Path to save checkpoint files.")
    parser.add_argument("--n_total_steps", type=int, required=True, help="Total number of training steps.")
    parser.add_argument("--lr_range", type=float, nargs=2, required=True, help="Learning rate range.")
    parser.add_argument("--batch_size", type=int, required=True, help="Training batch size.")
    parser.add_argument("--eval_batch_size", type=int, required=True, help="Evaluation batch size.")
    parser.add_argument("--n_save_steps", type=int, default=1000, help="Number of steps between saving checkpoints.")
    parser.add_argument("--n_callback_steps", type=int, default=100, help="Number of steps between callback executions.")
    parser.add_argument("--config_path", type=str, default=None, help="Path to configuration file.")
    parser.add_argument("--load_params_path", type=str, default=None, help="Path to load model parameters from.")
    parser.add_argument("--load_opt_state_path", type=str, default=None, help="Path to load optimizer state from.")
    args = parser.parse_args()
    return args

args = arg_parse()

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from jax.tree_util import tree_map, tree_map_with_path, DictKey
from ml_collections import ConfigDict
from pred_model.net.predictor import DeltaPredictor
from pred_model.train.utils import set_recoder, print_net_params_count, create_batched_list
from pred_model.train.dataloader import TrainDataLoader
from pred_model.utils import load_ckpt, save_ckpt, set_scale_shift, save_config, set_train_config, mse_loss, weight_decay_kernel_mask

def mse_with_mask(true: jnp.ndarray, pred: jnp.ndarray, mask: jnp.ndarray):
    true = jnp.nan_to_num(true, nan = 0)
    mse = jnp.sum(((true - pred) ** 2) * mask) / (jnp.sum(mask) + 1e-12)
    return mse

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
    with open(args.config_path, 'r') as f:
        config_dicts = json.load(f)
    global_config = config_dicts['global_config']
    net_config = config_dicts['net_config']
    train_config = set_train_config(args.n_total_steps, *args.lr_range)
    ## save config
    save_config(global_config, train_config, net_config, args.save_ckpt_path)
    global_config, train_config, net_config = \
        ConfigDict(global_config), ConfigDict(train_config), ConfigDict(net_config)
    data_config = {
        'seed': args.seed, 'nworker': mp.cpu_count() // 4, 'n_max_neighbor': 5,
        'label_col_name': ['abs', 'emi', 'calc_abs', 'calc_emi'],
        'sparse_flag': True,
        'n_pad_mol': 128, 'n_pad_sol': 16,
    }
    data_config: ConfigDict = ConfigDict(data_config)

    train_data_loader = TrainDataLoader(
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
    net = DeltaPredictor(net_config, global_config)
    eval_net = copy.deepcopy(net)
    eval_net.global_config.dropout_flag = False

    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(
            learning_rate = optax.warmup_cosine_decay_schedule(
                init_value = train_config.learning_rate.min,
                peak_value = train_config.learning_rate.max,
                warmup_steps = train_config.learning_rate.warmup_steps,
                decay_steps = train_config.learning_rate.decay_steps,
                end_value = train_config.learning_rate.min,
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
        init_features, _ = train_data_loader.get_data(0)
        net_params = net.init(rng_key, *init_features,)
        save_path = os.path.join(
            args.save_ckpt_path, f"params_step0.pkl"
        )
        save_ckpt(save_path, net_params)
    recoder.info(f"Total number of parameters: {print_net_params_count(net_params)}.")
    if args.load_opt_state_path:
        opt_state = load_ckpt(args.load_opt_state_path)
    else:
        opt_state = optimizer.init(net_params,)
        save_path = os.path.join(
            args.save_ckpt_path, f"opt_state_step0.pkl"
        )
        save_ckpt(save_path, opt_state)
    
    def _forward(params: dict, batch_data: tuple, batch_label: dict, rng_key,):
        
        drop_key, rng_key = jax.random.split(rng_key)
        pred_dict = net.apply(params, *batch_data, rngs={'dropout': drop_key})
        pred_abs = pred_dict['abs_scale_shift'][:, 0] * batch_label['calc_abs'] + pred_dict['abs_scale_shift'][:, 1]
        pred_emi = pred_dict['emi_scale_shift'][:, 0] * batch_label['calc_emi'] + pred_dict['emi_scale_shift'][:, 1]
        # loss = mse_loss(batch_label['abs'], pred_abs) + mse_loss(batch_label['emi'], pred_emi)
        abs_loss = mse_with_mask(batch_label['abs'], pred_abs, ~jnp.isnan(batch_label['abs']))
        emi_loss = mse_with_mask(batch_label['emi'], pred_emi, ~jnp.isnan(batch_label['emi']))
        loss = abs_loss + emi_loss
        return loss, ({'abs': pred_abs, 'emi': pred_emi}, rng_key)
    _forward_and_backward = jax.value_and_grad(_forward, has_aux=True)

    @jax.jit
    def _train_one_step(batch_data: tuple, batch_label: dict, params: dict, opt_state: dict, rng_key):
        loss, grad = _forward_and_backward(params, batch_data, batch_label, rng_key)
        loss, (pred, rng_key) = loss
        params_update, opt_state = optimizer.update(grad, opt_state, params)
        params = optax.apply_updates(params, params_update)
        return loss, params, opt_state, rng_key
    
    @jax.jit
    def _eval_one_step(batch_data: dict, batch_label: dict, params: dict,):

        pred_dict = eval_net.apply(params, *batch_data)
        pred_abs = pred_dict['abs_scale_shift'][:, 0] * batch_label.pop('calc_abs') + pred_dict['abs_scale_shift'][:, 1]
        pred_emi = pred_dict['emi_scale_shift'][:, 0] * batch_label.pop('calc_emi') + pred_dict['emi_scale_shift'][:, 1]
        
        return None, (batch_label, {'abs': pred_abs, 'emi': pred_emi})
    
    recoder.info("Loading evaluation data...")
    eval_data_size = eval_data_loader.data_size
    n_eval_steps = int(np.ceil(eval_data_size / args.eval_batch_size))
    pre_load_eval_data = eval_data_loader.get_batched_data(0, n_eval_steps, args.eval_batch_size,)

    def eval(params, data, data_size, data_loader: TrainDataLoader):

        bs = args.eval_batch_size
        n_steps = int(np.ceil(data_size / bs))
        pred_labels, true_labels = [], []
        for step in range(n_steps):

            start_it = step * bs
            stop_it = start_it + bs
            batch_data = jax.tree_util.tree_map(lambda x: jnp.asarray(x[start_it: stop_it]), data)
            _, (true, pred) = _eval_one_step(*batch_data, params)
            pred_labels.append(pred)
            true_labels.append(true)
        
        label_keys = ['abs', 'emi']
        pred_labels = {
            k: np.concatenate(
                [np.asarray(pred[k]) for pred in pred_labels], axis=0)[:data_size] for k in label_keys}
        true_labels = {
            k: np.concatenate(
                [np.asarray(true[k]) for true in true_labels], axis=0)[:data_size] for k in label_keys}
        
        # eval_loss = mse_loss(true_labels['abs'], pred_labels['abs']) + mse_loss(true_labels['emi'], pred_labels['emi'])
        abs_loss = mse_with_mask(true_labels['abs'], pred_labels['abs'], ~np.isnan(true_labels['abs']))
        emi_loss = mse_with_mask(true_labels['emi'], pred_labels['emi'], ~np.isnan(true_labels['emi']))
        eval_loss = abs_loss + emi_loss
        pred_labels_restore = {
            k: data_loader.restore_label(pred_labels[k], k) for k in label_keys
        }
        true_labels_restore = {
            k: data_loader.restore_label(true_labels[k], k) for k in label_keys
        }

        restore_eval_loss = {
            # 'abs': mse_loss(true_labels_restore['abs'], pred_labels_restore['abs']),
            # 'emi': mse_loss(true_labels_restore['emi'], pred_labels_restore['emi']),
            'abs': mse_with_mask(true_labels_restore['abs'], pred_labels_restore['abs'], ~np.isnan(true_labels_restore['abs'])),
            'emi': mse_with_mask(true_labels_restore['emi'], pred_labels_restore['emi'], ~np.isnan(true_labels_restore['emi'])),
        }
        return eval_loss, restore_eval_loss, (pred_labels_restore, true_labels_restore)
    
    os.makedirs(os.path.join(args.save_ckpt_path, 'params'), exist_ok=True)
    os.makedirs(os.path.join(args.save_ckpt_path, 'opt_states'), exist_ok=True)

    n_total_steps = args.n_total_steps
    n_save_steps = args.n_save_steps
    n_callback_steps = args.n_callback_steps
    best_eval_loss, best_restore_eval_loss, _ = eval(net_params, pre_load_eval_data, eval_data_size, eval_data_loader)
    best_step = 0
    best_params, best_opt_state = net_params, opt_state
    recoder.info(f'Start training, total steps = {n_total_steps}.')
    recoder.info(f'Current eval loss = {best_eval_loss:.3f}')
    for k, v in best_restore_eval_loss.items():
        recoder.info(f'\t{k} restore eval loss: {v:.3f}')
    start_time = datetime.datetime.now()
    t_0 = datetime.datetime.now()

    recoder.info("Loading training data...")
    steps_per_epoch = int(np.ceil(train_data_loader.data_size / args.batch_size))
    pre_load_train_data = train_data_loader.get_batched_data(0, steps_per_epoch, args.batch_size,)
    all_batches = create_batched_list(pre_load_train_data, args.batch_size)

    for step in range(0, n_total_steps):

        if (step % steps_per_epoch == 0) and (step > 0):
            np.random.shuffle(all_batches)

        batch_tree = all_batches[step % steps_per_epoch]
        batch_data, batch_label = jax.tree_util.tree_map(jnp.asarray, batch_tree)

        ### train
        loss, net_params, opt_state, rng_key = _train_one_step(batch_data, batch_label, net_params, opt_state, rng_key)
        if (step + 1) % n_callback_steps == 0:
            eval_params = net_params
            eval_loss, restore_eval_loss, _ = eval(eval_params, pre_load_eval_data, eval_data_size, eval_data_loader)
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

    ### test set estimation
    recoder.info("Loading test data...")
    test_data_size = test_data_loader.data_size
    n_test_steps = int(np.ceil(test_data_size / args.eval_batch_size))
    pre_load_test_data = test_data_loader.get_batched_data(0, n_test_steps, args.eval_batch_size,)
    test_loss, test_restore_loss, (test_pred, test_true) = eval(
        best_params, pre_load_test_data, test_data_size, test_data_loader)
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
    df.to_csv(os.path.join(args.save_ckpt_path, 'test_pred.csv'), index=False)

if __name__ == "__main__":
    main(args)
