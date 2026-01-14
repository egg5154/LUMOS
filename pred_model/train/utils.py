import jax 
import jax.numpy as jnp
import numpy as np
import pickle as pkl
import concurrent.futures

def print_net_params_count(params: dict, exclude_paths = []):
    count = 0
    param_arrays = jax.tree_util.tree_leaves_with_path(params)
    for p in param_arrays:
        path, arr = p
        _size = arr.size
        for exclude_path in exclude_paths:
            if jax.tree_util.DictKey(exclude_path) in path:
                _size = 0
        count += _size
    # print(f"Total number of parameters: {count}, with excluded paths: {exclude_paths}.")
    return count

import logging
from logging import Logger
def set_recoder(logger_path: str) -> Logger:

    #### set recoder
    recoder = logging.getLogger("inferencing dit")
    recoder.setLevel(level = logging.DEBUG)
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level = logging.DEBUG)
    recoder.addHandler(stream_handler)
    file_handler = logging.FileHandler(logger_path)
    file_handler.setLevel(level = logging.DEBUG)
    recoder.addHandler(file_handler)
    recoder.propagate = False

    return recoder

def create_batched_list(pytree_data, batch_size):
    num_samples = jax.tree_util.tree_leaves(pytree_data)[0].shape[0]
    num_batches = num_samples // batch_size
    all_batches = []
    for i in range(num_batches):
        start_idx = i * batch_size
        end_idx = start_idx + batch_size
        batch = jax.tree_util.tree_map(lambda x: x[start_idx: end_idx], pytree_data)
        all_batches.append(batch)
    return all_batches