import pickle as pkl
import jax.numpy as jnp
from jax.tree_util import tree_map, tree_map_with_path, DictKey
import numpy as np
import os
import jax

def load_ckpt(path):
    with open(path, 'rb') as f:
        params = pkl.load(f)
        params = tree_map(jnp.asarray, params)
    return params

def save_ckpt(path, params):
    ## save as numpy array
    with open(path, 'wb') as f:
        pkl.dump(tree_map(np.array, params), f)

_col_name2scale_shift = {
    'abs': (104, 457), 'emi': (93, 523), 'plqy': (1, 0), 'e': (1.3, 10.4),
}
def set_scale_shift(data_config):
    if type(data_config['label_col_name']) is list:
        data_config['scale'] = np.asarray(
            [_col_name2scale_shift[cn][0] for cn in data_config['label_col_name']])[None, :] # (1, n_props)
        data_config['shift'] = np.asarray(
            [_col_name2scale_shift[cn][1] for cn in data_config['label_col_name']])[None, :] # (1, n_props)
    elif type(data_config['label_col_name']) is str:
        col_name = 'd_' + data_config['label_col_name'] if data_config['delta_learning'] else data_config['label_col_name']
        data_config['scale'], data_config['shift'] = \
            _col_name2scale_shift[col_name]
    else:
        raise ValueError("Unsupported label_col_name type.")
    return data_config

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

def weight_decay_kernel_mask(param_dict: dict[jax.Array]):
        def _fn(path, arr):
            if DictKey('kernel') in path:
                return True
            return False
        return tree_map_with_path(_fn, param_dict)
