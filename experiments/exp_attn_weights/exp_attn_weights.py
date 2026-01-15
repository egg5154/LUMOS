import functools
import pandas as pd
import pickle as pkl
import numpy as np
import argparse
import os
import sys
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = ".95"

import jax
print("Default JAX backend:", jax.default_backend())
print("Available JAX devices:", jax.devices())
import jax.numpy as jnp
import copy
import optax
import multiprocessing as mp
import json

import argparse
def arg_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_csv_path", type=str, required=True)
    parser.add_argument("--save_ckpt_path", type=str, required=True)
    parser.add_argument("--eval_batch_size", type=int, required=True)
    parser.add_argument("--config_path", type=str, required=True)
    args = parser.parse_args()
    return args

args = arg_parse()

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jax.tree_util import tree_map, tree_map_with_path, DictKey
from ml_collections import ConfigDict
from pred_model.net.predictor import UnifiedPredictor
from pred_model.train.utils import set_recoder, print_net_params_count, create_batched_list
from pred_model.train.dataloader import TrainDataLoader
from pred_model.default_config_unified import global_config as default_global_config
from pred_model.default_config_unified import net_config as default_net_config
from pred_model.utils import load_ckpt, save_ckpt, set_scale_shift

def save_config(global_config, train_config, net_config, save_path):
    with open(os.path.join(save_path, 'config.pkl'), 'wb') as f:
        pkl.dump({
            'global_config': global_config,
            'train_config': train_config,
            'net_config': net_config,
        }, f)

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

    recoder = set_recoder(os.path.join(args.save_ckpt_path, 'eval.log'))
    with open(args.config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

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
    with open(config['predictor_config_path'], 'rb') as f:
        predictor_config_dicts = pkl.load(f)
    predictor_global_config = predictor_config_dicts['global_config']
    predictor_net_config = predictor_config_dicts['net_config']
    predictor_global_config, predictor_net_config = \
        ConfigDict(predictor_global_config), ConfigDict(predictor_net_config)
    data_config = {
        'seed': 42,
        'nworker': mp.cpu_count() // 4,
        'path_col_name': 'save_path',
        'label_col_name': ['abs', 'emi', 'e', 'plqy'],
        'sparse_flag': True,
        'n_max_neighbor': 5,
        'n_pad_mol': 128, 'n_pad_sol': 16,
    }
    data_config = set_scale_shift(data_config)
    data_config = ConfigDict(data_config)
    recoder.info(f"Data scale and shift: {data_config.scale}, {data_config.shift}")
    
    test_data_loader = TrainDataLoader(
        df_path=args.test_csv_path,
        config=data_config,
        logger=recoder,
    )

    """
        Set network & optimizer
    """
    net = UnifiedPredictor(predictor_net_config, predictor_global_config)
    
    net_params = load_ckpt(config['predictor_params_path'])
    
    eval_net = copy.deepcopy(net)
    eval_net.global_config.dropout_flag = False
    # @jax.jit
    def _eval_one_step(batch_data: dict, batch_label: jax.Array, params: dict,):
        y = jnp.stack([batch_label[label] for label in data_config.label_col_name], axis=-1) # (B, n_props)
        y_mask = ~jnp.isnan(y)
        pred_dict = eval_net.apply(params, *batch_data)
        y_hat = jnp.stack([pred_dict[label] for label in data_config.label_col_name], axis=-1) # (B, n_props)
        attn_weights = pred_dict['attn_weights']
        assert y.ndim == y_hat.ndim
        loss = None
        return attn_weights, (y, y_hat)

    def eval(params, eval_data, eval_data_size,):

        def _restore_loge(label):
            label = np.expm1(label)
            label = np.where(label < 0, np.zeros_like(label), label)
            label = np.log10(label + 1e-12)
            return label

        bs = args.eval_batch_size
        n_steps = int(np.ceil(eval_data_size / bs))
        pred_labels, true_labels = [], []
        attn_weights_list = []
        for step in range(n_steps):

            start_it = step * bs
            stop_it = start_it + bs
            batch_data = jax.tree_util.tree_map(lambda x: jnp.asarray(x[start_it: stop_it]), eval_data)
            attn_weights, (true, pred) = _eval_one_step(*batch_data, params)
            pred_labels.append(np.asarray(pred))
            true_labels.append(np.asarray(true))
            attn_weights_list.append(np.asarray(attn_weights, dtype=np.float32))

        pred_labels = np.concatenate(pred_labels, axis=0)[:eval_data_size] # (n_data, out)
        true_labels = np.concatenate(true_labels, axis=0)[:eval_data_size] # (n_data, out)
        attn_weights = np.concatenate(attn_weights_list, axis=0)[:eval_data_size]
        labels_mask = ~np.isnan(true_labels)
        true_labels = np.nan_to_num(true_labels, nan=0)
        eval_loss = np.sum(np.square(true_labels - pred_labels) * labels_mask) / \
            np.sum(labels_mask)
        pred_labels_restore = {
            k: pred_labels[:, i] * data_config.scale[0, i] + data_config.shift[0, i]
            for i, k in enumerate(data_config.label_col_name)
        }
        pred_labels_restore['e'] = _restore_loge(pred_labels_restore['e'])
        pred_labels_restore['plqy'] = np.clip(pred_labels_restore['plqy'], 0, 1)
        true_labels_restore = {
            k: true_labels[:, i] * data_config.scale[0, i] + data_config.shift[0, i]
            for i, k in enumerate(data_config.label_col_name)
        }
        true_labels_restore['e'] = _restore_loge(true_labels_restore['e'])
        true_labels_restore['plqy'] = np.clip(true_labels_restore['plqy'], 0, 1)
        # breakpoint()
        restore_eval_loss = {}
        for i, k in enumerate(data_config.label_col_name):
            # mask = ~np.isnan(true_labels_restore[k])
            mask = labels_mask[:, i]
            true_labels_restore['mask_' + k] = mask
            restore_eval_loss[k] = np.sum(
                (true_labels_restore[k] - pred_labels_restore[k]) ** 2 * mask
            ) / np.sum(mask)
        return attn_weights, restore_eval_loss, (pred_labels_restore, true_labels_restore)

    ### test set evaluation
    pre_load_test_data = test_data_loader.get_batched_data(
        0, int(np.ceil(test_data_loader.data_size / args.eval_batch_size)), args.eval_batch_size,)
    attn_weights, test_restore_loss, (test_pred, test_true) = eval(
        net_params, eval_data = pre_load_test_data, eval_data_size = test_data_loader.data_size)
    np.save(os.path.join(args.save_ckpt_path, 'attention_weights.npy'), attn_weights)
    # for k, v in test_restore_loss.items():
    #     recoder.info(f'\t{k} restore test MSE: {v:.3f}')
    df = {
        'pred_' + k: v for k, v in test_pred.items()
    }
    df.update({
        'true_' + k: v for k, v in test_true.items()
    })
    # breakpoint()
    df = pd.DataFrame(df)
    df.to_csv(os.path.join(args.save_ckpt_path, 'predictions.csv'), index=False)
    
if __name__ == "__main__":
    main(args)