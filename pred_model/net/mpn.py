import jax
import math
import flax.linen as nn
import jax.numpy as jnp

from ml_collections import ConfigDict
from typing import Optional, Union
from flax.linen.initializers import glorot_uniform, lecun_normal, zeros_init, normal
from jax import Array

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from molsculptor.src.common.utils import get_activation

class MPNEncoder(nn.Module):

    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, f_atoms: jax.Array, f_bonds: jax.Array, 
                 neighbor_list: jax.Array, rev_bond_list: jax.Array):
        # f_atoms: (B, A, F_atom); f_bonds: (B, A, N, f_bond)
        # neighbor_list: (B, A, N), -1 for padding
        # rev_bond_list: (B, A, N), 0 for padding
        
        neighbor_mask = jnp.int32(neighbor_list > -1)
        dt = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32
        dropout_flag = self.global_config.dropout_flag
        hd = self.config.hidden_dim
        bs, atm, _, fb = f_bonds.shape
        fa = f_atoms.shape[-1]
        bs_idx = jnp.arange(bs, dtype=jnp.int32)[:, None, None,]
        f_bonds = jnp.concatenate([f_atoms[:, :, None, :].repeat(5, axis=-2), f_bonds], axis=-1)
        
        # bond message: (B, A, N, f_bond) -> (B, A, N, hidden_dim)
        input = nn.Dense(features=hd, use_bias=False, dtype=dt, name='W_i')(f_bonds)
        message: jnp.Array
        message = get_activation(self.config.activation)(input)

        W_h = nn.Dense(features=hd, use_bias=False, dtype=dt, name='W_h')
        for _ in range(self.config.depth - 1):
            # rev_message_bij: j -> i; message_bij: i -> j
            # (B, A, N, hidden_dim)
            rev_message = message[bs_idx, neighbor_list, rev_bond_list]
            # (B, A, N, hidden_dim) -> (B, A, hidden_dim)
            atom_message = jnp.sum(rev_message * neighbor_mask[..., None], -2) # message.sum(-2)
            # (B, A, N, hidden_dim) - (B, A, N, hidden_dim) -> (B, A, N, hidden_dim)
            message = atom_message[:, :, None, :] - rev_message
            message = W_h(message)
            message = get_activation(self.config.activation)(input + message)
            message = nn.Dropout(rate = self.config.dropout_rate, deterministic=(not dropout_flag))(message)
        # (B, A, N, hidden_dim) -> (B, A, hidden_dim)
        rev_message = message[bs_idx, neighbor_list, rev_bond_list]
        atom_message = jnp.sum(rev_message * neighbor_mask[..., None], -2) # message.sum(-2)
        # (B, A, f_atom) | (B, A, hidden_dim) -> (B, A, f_atom + hidden_dim)
        atom_input = jnp.concatenate([f_atoms, atom_message], -1) ## TODO: numeric issue
        # (B, A, f_atom + hidden_dim) -> (B, A, hidden_dim)
        atom_hiddens = get_activation(self.config.activation)(
            nn.Dense(features=hd, use_bias=True, dtype=dt, name='W_o')(atom_input)
            )
        atom_hiddens = nn.Dropout(
            rate = self.config.dropout_rate, deterministic=(not dropout_flag))(atom_hiddens)
        
        return atom_hiddens # (B, A, hidden_dim)

class AttnMPNEncoder(nn.Module):

    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, f_atoms: jax.Array, f_bonds: jax.Array, 
                 neighbor_list: jax.Array, rev_bond_list: jax.Array):
        # f_atoms: (B, A, F_atom); f_bonds: (B, A, N, f_bond)
        # neighbor_list: (B, A, N), -1 for padding
        # rev_bond_list: (B, A, N), 0 for padding
        
        neighbor_mask = jnp.int32(neighbor_list > -1)
        dt = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32
        dropout_flag = self.global_config.dropout_flag
        hd = self.config.hidden_dim
        h = self.config.nhead
        d = hd // h
        bs, atm, nei, fb = f_bonds.shape
        fa = f_atoms.shape[-1]
        bs_idx = jnp.arange(bs, dtype=jnp.int32)[:, None, None,]
        f_bonds = jnp.concatenate([f_atoms[:, :, None, :].repeat(5, axis=-2), f_bonds], axis=-1)
        
        # bond message: (B, A, N, f_bond) -> (B, A, N, hidden_dim)
        # atom act: (B, A, f_atom) -> (B, A, hidden_dim)
        input = nn.Dense(features=hd, use_bias=False, dtype=dt, name='W_i')(f_bonds)
        message: jnp.Array
        message = get_activation(self.config.activation)(input)
        atom_act = nn.Dense(features=hd, use_bias=True, dtype=dt, name='W_a')(f_atoms)
        atom_act = get_activation(self.config.activation)(atom_act)

        W_h = nn.Dense(features=hd, use_bias=False, dtype=dt, name='W_h')
        W_q = nn.Dense(features=hd, use_bias=False, dtype=dt, name='W_q')
        W_k = nn.Dense(features=hd, use_bias=False, dtype=dt, name='W_k')
        W_v = nn.Dense(features=hd, use_bias=False, dtype=dt, name='W_v')
        post_norm = nn.LayerNorm(dtype=dt, name='post_norm')
        for _ in range(self.config.depth - 1):
            # rev_message_bij: j -> i; message_bij: i -> j
            # (B, A, N, hidden_dim)
            rev_message = message[bs_idx, neighbor_list, rev_bond_list]
            # (B, A, hidden_dim) -> (B, A, head, d)
            q_i = W_q(atom_act).reshape(bs, atm, h, d)
            # (B, A, N, hidden_dim) -> (B, A, N, head, d)
            k_ij = W_k(rev_message).reshape(bs, atm, nei, h, d)
            v_ij = W_v(rev_message).reshape(bs, atm, nei, h, d)
            # (B, A, 1, h, d) @ (B, A, N, h, d) -> (B, A, N, h)
            attn_ij = jnp.sum(q_i[:, :, None] * k_ij, axis=-1) / math.sqrt(d)
            attn_ij = jnp.where(neighbor_mask[..., None], attn_ij, -5e4)
            attn_ij = nn.softmax(attn_ij, axis=-2)
            # (B, A, N, h) * (B, A, N, h, d) -> (B, A, h, d)
            atom_message = jnp.sum(attn_ij[..., None] * v_ij, axis=-3).reshape(bs, atm, hd)
            atom_act = post_norm(atom_act + atom_message)
            # (B, A, N, hidden_dim) - (B, A, N, hidden_dim) -> (B, A, N, hidden_dim)
            message = atom_message[:, :, None, :] - rev_message
            message = W_h(message)
            message = get_activation(self.config.activation)(input + message)
            message = nn.Dropout(rate = self.config.dropout_rate, deterministic=(not dropout_flag))(message)
        # (B, A, N, hidden_dim) -> (B, A, hidden_dim)
        rev_message = message[bs_idx, neighbor_list, rev_bond_list]
        q_i = W_q(atom_act).reshape(bs, atm, h, d)
        k_ij = W_k(rev_message).reshape(bs, atm, nei, h, d)
        v_ij = W_v(rev_message).reshape(bs, atm, nei, h, d)
        attn_ij = jnp.sum(q_i[:, :, None, :, :] * k_ij, axis=-1) / math.sqrt(d)
        attn_ij = jnp.where(neighbor_mask[..., None], attn_ij, -5e4)
        attn_ij = nn.softmax(attn_ij, axis=-2)
        atom_message = jnp.sum(attn_ij[..., None] * v_ij, axis=-3).reshape(bs, atm, hd)
        atom_act = post_norm(atom_act + atom_message)
        # (B, A, f_atom) | (B, A, hidden_dim) -> (B, A, f_atom + hidden_dim)
        atom_input = jnp.concatenate([f_atoms, atom_act], -1)
        # (B, A, f_atom + hidden_dim) -> (B, A, hidden_dim)
        atom_hiddens = get_activation(self.config.activation)(
            nn.Dense(features=hd, use_bias=True, dtype=dt, name='W_o')(atom_input)
            )
        atom_hiddens = nn.Dropout(
            rate = self.config.dropout_rate, deterministic=(not dropout_flag))(atom_hiddens)
        
        return atom_hiddens # (B, A, hidden_dim)