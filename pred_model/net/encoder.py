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
import functools

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from molsculptor.src.module.transformer import NormBlock, Transition, OuterProduct
from molsculptor.src.common.utils import get_activation
from molsculptor.src.module.attention import AttentionEmbedding, AttentionKernel, PostAttention

from .embedding import PositionalEmbedding

class FeatureTransformer(nn.Module):
    r"""Perform Raw Feature Embedding."""

    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, atom_raw_feat, pair_raw_feat):
        r"""
        Inputs:
            atom_raw_feat: one-hot encoding for atom, shape of (B, A, C)
            pair_raw_feat: one-hot encoding for bond, shape of (B, A, A, C')
        """

        ### configs
        _dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32
        atom_act_dim = self.config.atom_act_dim
        pair_act_dim = self.config.pair_act_dim

        # (..., A, C) -> (..., A, F):
        atom_act = nn.Dense(
            features = atom_act_dim, dtype = _dtype,
            param_dtype = jnp.float32, kernel_init = lecun_normal(),
            name = 'preprocess_1d',
        )(atom_raw_feat)        
        # (..., A, A, C') -> (..., A, A, F'):
        pair_act = nn.Dense(
            features = pair_act_dim, dtype = _dtype, param_dtype = jnp.float32,
            kernel_init = lecun_normal(), name = 'pair_activations',
        )(pair_raw_feat)
        # (..., A, C) -> (..., A, F'):
        left_act = nn.Dense(
            features = pair_act_dim, dtype = _dtype, param_dtype = jnp.float32,
            kernel_init = lecun_normal(), name = 'left_single',
        )(atom_raw_feat)
        right_act = nn.Dense(
            features = pair_act_dim, dtype = _dtype, param_dtype = jnp.float32,
            kernel_init = lecun_normal(), name = 'right_single',
        )(atom_raw_feat)

        # (..., A, 1, F) + (..., 1, A, F) -> (..., A, A, F)
        pair_act += jnp.expand_dims(left_act, -2) + jnp.expand_dims(right_act, -3)

        return atom_act, pair_act

class PairFeatureUpdate(nn.Module):

    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, s_i, s_j, m_i, m_j, z_ij, acc_z_ij, m_ij):

        #### set global config
        norm_method = self.global_config.norm_method
        norm_small = self.global_config.norm_small
        dropout_flag = self.global_config.dropout_flag

        #### 1. Outer Product
        acc_act = acc_z_ij
        act, d_act = z_ij, jnp.zeros_like(z_ij)
        d_act = OuterProduct(
            self.config.outer_product, self.global_config,
            )(s_i, s_j, m_i, m_j)
        d_act = nn.Dropout(
            rate=self.config.dropout_rate, deterministic=(not dropout_flag)
            )(d_act)
        act += d_act
        acc_act += d_act
        act = NormBlock(norm_method, norm_small)(act)

        #### 2. Transition
        act, d_act = act, act
        d_act = Transition(
            self.config.transition, self.global_config
            )(d_act)
        d_act = nn.Dropout(
            rate=self.config.dropout_rate, deterministic=(not dropout_flag)
            )(d_act)
        act += d_act
        acc_act += d_act
        act = NormBlock(norm_method, norm_small)(act)

        #### 3. Mask
        act = act * m_ij[..., None]
        acc_act = acc_act * m_ij[..., None]

        return act, acc_act

class GeoAttention(nn.Module):
    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, q_i, k_ij, v_ij, c_ij):
        q_i, k_ij, v_ij, c_ij = jax.tree_util.tree_map(
            jnp.float32, (q_i, k_ij, v_ij, c_ij)
        ) # safe dtype
        # q_i: (B, A, 1, F), k_ij & v_ij: (B, A, A, F)
        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32
        h, d = self.config.n_heads, q_i.shape[-1] // self.config.n_heads
        # (B, A, 1, F) -> (B, A, 1, h, d) -> (B, A, h, 1, d)
        q_i = jnp.reshape(q_i, q_i.shape[:-1] + (h, d)).swapaxes(-2, -3)
        # (B, A, A, F) -> (B, A, A, h, d) -> (B, A, h, A, d)
        k_ij = jnp.reshape(k_ij, k_ij.shape[:-1] + (h, d)).swapaxes(-2, -3)
        v_ij = jnp.reshape(v_ij, v_ij.shape[:-1] + (h, d)).swapaxes(-2, -3)
        # (B, A, A) -> (B, A, 1, 1, A)
        c_ij = jnp.expand_dims(jnp.expand_dims(c_ij, axis=-2), axis=-2)
        # c_ij = jnp.where(c_ij > 0, c_ij, )
        # (..., 1, d) @ (..., A, d) -> (..., 1, A)
        m_ij = jnp.int32(c_ij > 0)
        qk_ij = jnp.einsum("bmhid,bmhnd->bmhin", q_i, k_ij) / math.sqrt(d) + jnp.log(m_ij + 1e-12) 
        qk_ij = jax.nn.softmax(qk_ij, axis=-1)
        qk_ij = qk_ij * c_ij
        # (..., 1, A) * (..., A, d) -> (..., 1, d) -> (..., d)
        out_ij = jnp.einsum("bmhin,bmhnd->bmhid", qk_ij, v_ij).squeeze(-2)
        # (B, A, h, d) -> (B, A, F)
        out_ij = jnp.reshape(out_ij, out_ij.shape[:-2] + (h * d,))
        ## proj
        return nn.Dense(features=out_ij.shape[-1], use_bias=False, dtype=arr_dtype,
                        kernel_init=glorot_uniform(), name='output',)(out_ij)

class GeoFeatureUpdate(nn.Module):
    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, s_i, acc_s_i, m_i, g_ij, c_ij):
        # breakpoint()
        q_i, k_ij, v_ij = PositionalEmbedding(
            self.config.positional_embedding,
            self.global_config,
        )(s_i, g_ij,)
        d_s_i = GeoAttention(
            self.config.geo_attention, self.global_config,
        )(q_i, k_ij, v_ij, c_ij)
        d_s_i = nn.Dropout(
            rate=self.config.dropout_rate, deterministic=(not self.global_config.dropout_flag)
        )(d_s_i)
        s_i += d_s_i
        acc_s_i += d_s_i
        s_i = NormBlock(
            self.global_config.norm_method, self.global_config.norm_small)(s_i)
        return s_i, acc_s_i

class Encoder(nn.Module):
    config: ConfigDict
    global_config: ConfigDict
    feat_transformer: nn.Module

    @nn.compact
    def __call__(self,
                 atom_feat: Array,
                 raw_atom_feat: Array,
                 acc_atom_feat: Array,
                 atom_mask: Array,
                 bond_feat: Array,
                 raw_bond_feat: Array,
                 acc_bond_feat: Array,
                 bond_mask: Array,
                 dist_feat: Array,
                 dist_cutoff: Array):
        
        ## re-initialize features
        d_atom_feat, d_bond_feat = self.feat_transformer(raw_atom_feat, raw_bond_feat)
        atom_feat += d_atom_feat
        bond_feat += d_bond_feat

        ## atom update
        if self.config.atom_update_flag:
            atom_feat, acc_atom_feat = ResTransformerBlock(
                self.config.atom_update, self.global_config
            )(atom_feat, acc_atom_feat, atom_mask, bond_feat, bond_mask,)

        if self.config.bond_update_flag:
            ## bond update
            # (B, A, ...) -> (B, 1, A, ...) -> (B, A, A, ...)
            neighbor_atom_feat = jnp.expand_dims(atom_feat, axis=-3).repeat(atom_feat.shape[-2], axis=-3)
            # (B, A) -> (B, 1, A)
            neighbor_mask = jnp.expand_dims(atom_mask, axis=-2)
            bond_feat, acc_bond_feat = PairFeatureUpdate(
                self.config.bond_update, self.global_config,
            )(atom_feat, neighbor_atom_feat, atom_mask, neighbor_mask, bond_feat, acc_bond_feat, bond_mask,)

        if self.config.geo_update_flag:
            ## conf update
            atom_feat, acc_atom_feat = GeoFeatureUpdate(
                self.config.geo_update, self.global_config,
            )(atom_feat, acc_atom_feat, atom_mask, dist_feat, dist_cutoff,)

        return atom_feat, acc_atom_feat, bond_feat, acc_bond_feat

class ConfEncoder(nn.Module):

    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, f_i, g_ij, c_ij):
        
        dt = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32
        hd = self.config.dim_feature
        pos_emb = PositionalEmbedding(
            self.config.positional_embedding, self.global_config,)
        geo_attention = GeoAttention(
            self.config.geo_attention, self.global_config,)
        transition = Transition(
            self.config.transition, self.global_config,)
        post_norm = NormBlock(
            self.global_config.norm_method, self.global_config.norm_small)
        s_i = f_i
        # s_i = nn.Dense(features=hd, use_bias=False, dtype=dt)(f_i)
        # s_i = get_activation(self.config.activation)(s_i)
        # s_i = nn.Dense(features=hd, use_bias=False, dtype=dt)(s_i)
        for _ in range(self.config.n_iter):
            # print(_)
            q_i, k_ij, v_ij = pos_emb(s_i, g_ij,)
            ds_i = geo_attention(q_i, k_ij, v_ij, c_ij)
            ds_i = nn.Dropout(
                rate=self.config.dropout_rate, deterministic=(not self.global_config.dropout_flag)
            )(ds_i)
            s_i += ds_i
            # s_i = post_norm(s_i)
            s_i = transition(s_i)
            # print(jnp.max(s_i[1] - s_i[0]), jnp.min(s_i[1] - s_i[0]))
        
        return s_i

class MolEncoder(nn.Module):
    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self,
                 f_raw_atom: Array, m_atom: Array,
                 f_raw_bond: Array, m_bond: Array,
                 f_3d: Array = None, c_3d: Array = None,):
        norm_method = self.global_config.norm_method
        norm_small = self.global_config.norm_small
        feat_transformer = FeatureTransformer(self.config.feature_transformer, self.global_config)
        enc = Encoder(self.config, self.global_config, feat_transformer)
        f_atom, f_bond = 0, 0
        f_acc_atom, f_acc_bond = feat_transformer(f_raw_atom, f_raw_bond)

        for _ in range(self.config.n_iter):
            f_atom, f_acc_atom, f_bond, f_acc_bond = enc(
                f_atom, f_raw_atom, f_acc_atom, m_atom, f_bond, f_raw_bond, f_acc_bond, m_bond, f_3d, c_3d)
        f_atom += NormBlock(norm_method, norm_small)(f_acc_atom)
        return f_atom

from jax.experimental.pallas.ops.attention import segment_mask
class CrossAttentionModule(nn.Module):

    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, q_act, kv_act, q_mask, kv_mask):

        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32

        #### 1. Attention Embedding
        q = nn.Dense(features=self.config.hidden_size, 
                     dtype=arr_dtype, use_bias=False,)(q_act)
        k = nn.Dense(features=self.config.hidden_size, 
                     dtype=arr_dtype, use_bias=False,)(kv_act)
        v = nn.Dense(features=self.config.hidden_size, 
                     dtype=arr_dtype, use_bias=False,)(kv_act)

        #### 2. Attention Kernel
        logits = jnp.einsum('bqf,bkf->bqk', q, k).astype(jnp.float32)
        mask = segment_mask(q_mask, kv_mask) # (B, Q, K)
        logits = jnp.where(mask, logits, float("-inf"))
        weights = jax.nn.softmax(logits / math.sqrt(self.config.hidden_size)).astype(q.dtype)
        out_act = jnp.einsum('bqk,bkf->bqf', weights, v)

        #### 3. Post Attention
        out_act = nn.Dense(features=self.config.hidden_size, dtype=arr_dtype,)(out_act)

        #### 4. dropout
        dropout_flag = self.global_config.dropout_flag
        out_act = nn.Dropout(
            rate=self.config.dropout_rate, deterministic=(not dropout_flag)
            )(out_act)

        return out_act, weights

#### for solvent encoder
class AttentionBlock(nn.Module):

    config: ConfigDict
    global_config: ConfigDict
    hyper_lora_config: Optional[ConfigDict]

    @nn.compact
    def __call__(self, single_act, single_mask, pair_act, pair_mask, hyper_var = None):

        #### TODO: pair mask working?
        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32
        #### 1. Attention Embedding
        embedding_config = self.config.attention_embedding
        q, k, v, b = AttentionEmbedding(
            embedding_config, self.global_config, self.hyper_lora_config
        )(single_act, pair_act, hyper_var = hyper_var)
        if self.config.attention_kernel.has_bias:
            # breakpoint()
            # (B, A, A, H, D) -> (B, A, A, H)
            b = nn.Dense(features=1, dtype=arr_dtype, param_dtype=jnp.float32,)(b).squeeze(-1)
            # (B, A, A, H) * (B, A, A, 1) -> (B, A, A, H) -> (B, H, A, A)
            b = jnp.where(pair_mask[..., None], b, -5e5) ## inf here cause nan
            b = jnp.transpose(b, (0, 3, 1, 2))
        
        #### 2. Attention Kernel
        kernel_config = self.config.attention_kernel
        out_act = AttentionKernel(kernel_config, self.global_config)(q, k, v, b, single_mask)

        #### 3. Post Attention
        post_attention_config = self.config.post_attention
        out_act = PostAttention(
            post_attention_config, self.global_config, self.hyper_lora_config,
        )(out_act, q, hyper_var = hyper_var)

        #### 4. dropout
        dropout_flag = self.global_config.dropout_flag
        out_act = nn.Dropout(
            rate=self.config.dropout_rate, deterministic=(not dropout_flag)
            )(out_act)

        return out_act

class TransitionBlock(nn.Module):

    config: ConfigDict
    global_config: ConfigDict
    hyper_lora_config: Optional[ConfigDict]

    @nn.compact
    def __call__(self, act, hyper_var = None) -> Array:
        
        #### 1. Transition (GLU or FFN)
        act = Transition(
            self.config.transition, self.global_config, self.hyper_lora_config,
        )(act, hyper_var = hyper_var)

        #### 2. Dropout
        dropout_flag = self.global_config.dropout_flag
        act = nn.Dropout(
            rate=self.config.dropout_rate, deterministic=(not dropout_flag)
            )(act)

        return act

#### residual adaLN
class adaLNRes(nn.Module):

    config: ConfigDict
    # hidden_size: int
    global_config: ConfigDict
    module: nn.Module
    # activation: str = 'silu'

    @nn.compact
    def __call__(self, x, acc_x, cond, other_inputs = ()):
        #### Input: x: (B, ..., F) [CURRENTLY: (B, T, F)], cond: (B, F)

        #### 1. generate alpha, gamma, beta
        hidden_size = self.config.hidden_size
        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32
        cond = get_activation(self.config.activation)(cond)
        cond = nn.Dense(
            features = 3 * hidden_size,
            kernel_init = zeros_init(),
            dtype = arr_dtype,
            param_dtype = jnp.float32,
        )(cond) # (B, 3 * F)
        alpha, beta, gamma = jnp.split(cond, 3, -1) # (B, F)

        #### 2. main function
        norm_eps = self.global_config.norm_small
        norm_method = self.global_config.norm_method
        x, d_x = x, x
        d_x = d_x * (1 + gamma[:, None]) + beta[:, None]
        d_x = self.module(d_x, *other_inputs)
        d_x = d_x * alpha[:, None]
        x += d_x
        acc_x += d_x
        x = NormBlock(eps = norm_eps, norm_method = norm_method)(x)

        return x, acc_x

class adaLNResTransformerBlock(nn.Module):

    config: ConfigDict
    global_config: ConfigDict
    hyper_lora_config: Optional[ConfigDict] = None

    @nn.compact
    def __call__(self, tokens, acc_tokens, tokens_mask, pairs, pairs_mask, cond):
        ### Inputs: tokens: (B, T, F), cond: (B, F)
        ### Returns: act: (B, T, F)

        # hyper_var = cond if self.hyper_lora_config else None
        #### 1. Attention
        attention_block = AttentionBlock(self.config.attention, self.global_config, self.hyper_lora_config)
        add_info = (tokens_mask, pairs, pairs_mask,) ### should be in order
        tokens, acc_tokens = adaLNRes(
            self.config.adaLN, global_config=self.global_config, module=attention_block
            )(tokens, acc_tokens, cond, add_info)

        #### 2. Transition
        transition_block = TransitionBlock(self.config.transition, self.global_config, self.hyper_lora_config)
        # add_info = (hyper_var,)
        add_info = ()
        tokens, acc_tokens = adaLNRes(
            self.config.adaLN, global_config=self.global_config, module=transition_block
            )(tokens, acc_tokens, cond, add_info)
        
        return tokens, acc_tokens

class ResTransformerBlock(nn.Module):

    config: ConfigDict
    global_config: ConfigDict
    hyper_lora_config: Optional[ConfigDict] = None

    @nn.compact
    def __call__(self, tokens, acc_tokens, tokens_mask, pairs, pairs_mask,):
        ### Inputs: tokens: (B, T, F), pairs: (B, T, T, F)
        ### Returns: act: (B, T, F)
        norm_eps = self.global_config.norm_small
        norm_method = self.global_config.norm_method

        #### 1. Attention
        attention_block = AttentionBlock(self.config.attention, self.global_config, self.hyper_lora_config)
        tokens, d_tokens = tokens, tokens
        d_tokens = attention_block(d_tokens, tokens_mask, pairs, pairs_mask)
        tokens += d_tokens
        acc_tokens += d_tokens
        tokens = NormBlock(norm_method, norm_eps,)(tokens)

        #### 2. Transition
        if self.config.transition_flag:
            transition_block = TransitionBlock(self.config.transition, self.global_config, self.hyper_lora_config)
            tokens, d_tokens = tokens, tokens
            d_tokens = transition_block(d_tokens,)
            tokens += d_tokens
            acc_tokens += d_tokens
            tokens = NormBlock(norm_method, norm_eps,)(tokens)
        
        return tokens, acc_tokens

class CondEmbedding(nn.Module):
    """
    Embeds scalar dielectric constants into vector representations.
    """
    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, eps):

        hidden_size = self.config.hidden_size
        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32
        x = self.timestep_embedding(eps)
        x = nn.Dense(hidden_size, kernel_init=normal(0.02), dtype=arr_dtype)(x)
        x = nn.silu(x)
        x = nn.Dense(hidden_size, kernel_init=normal(0.02), dtype=arr_dtype)(x)
        return x

    # t is between [0, max_period]. It's the INTEGER timestep, not the fractional (0,1).
    #### TODO: check max period here
    def timestep_embedding(self, eps, max_period = 10000):
        """
        Sinusoidal embeddings (originally used for timestep).
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py

        eps = jax.lax.convert_element_type(eps, jnp.float32)
        dim = self.config.frequency_embedding_size
        half = dim // 2
        freqs = jnp.exp(-math.log(max_period) * jnp.arange(start=0, stop=half, dtype=jnp.float32) / half)
        args = eps[:, None] * freqs[None]
        embedding = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1) ### TODO: pi here?
        return embedding

class SolEncoder(nn.Module):
    config: ConfigDict
    global_config: ConfigDict
    feat_transformer: nn.Module

    @nn.compact
    def __call__(self,
                 atom_feat: Array,
                 raw_atom_feat: Array,
                 acc_atom_feat: Array,
                 atom_mask: Array,
                 bond_feat: Array,
                 raw_bond_feat: Array,
                 acc_bond_feat: Array,
                 bond_mask: Array,
                 cond: Array,):
        
        ## re-initialize features
        d_atom_feat, d_bond_feat = self.feat_transformer(raw_atom_feat, raw_bond_feat)
        atom_feat += d_atom_feat
        bond_feat += d_bond_feat
        # breakpoint()
        ## bond update
        # (B, A, ...) -> (B, 1, A, ...) -> (B, A, A, ...)
        neighbor_atom_feat = jnp.expand_dims(atom_feat, axis=-3).repeat(atom_feat.shape[-2], axis=-3)
        # (B, A) -> (B, 1, A)
        neighbor_mask = jnp.expand_dims(atom_mask, axis=-2)
        bond_feat, acc_bond_feat = PairFeatureUpdate(
            self.config.bond_update, self.global_config,
        )(atom_feat, neighbor_atom_feat, atom_mask, neighbor_mask, bond_feat, acc_bond_feat, bond_mask,)

        ## atom update
        cond = CondEmbedding(
            self.config.cond_embedding, self.global_config,)(cond) # (B,) -> (B, F)
        atom_feat, acc_atom_feat = adaLNResTransformerBlock(
            self.config.atom_update, self.global_config
        )(atom_feat, acc_atom_feat, atom_mask, bond_feat, bond_mask, cond)

        return atom_feat, acc_atom_feat, bond_feat, acc_bond_feat

# class ElecEncoder(nn.Module):
#     config: ConfigDict
#     global_config: ConfigDict
#     feat_transformer: nn.Module

#     @nn.compact
#     def __call__(self,
#                  atom_feat: Array,
#                  raw_atom_feat: Array,
#                  acc_atom_feat: Array,
#                  atom_mask: Array,
#                  bond_feat: Array,
#                  raw_bond_feat: Array,
#                  acc_bond_feat: Array,
#                  bond_mask: Array,):
        
#         ## re-initialize features
#         d_atom_feat, d_bond_feat = self.feat_transformer(raw_atom_feat, raw_bond_feat)
#         atom_feat += d_atom_feat
#         bond_feat += d_bond_feat

#         ## bond update
#         # (B, A, ...) -> (B, 1, A, ...) -> (B, A, A, ...)
#         neighbor_atom_feat = jnp.expand_dims(atom_feat, axis=-3).repeat(atom_feat.shape[-2], axis=-3)
#         # (B, A) -> (B, 1, A)
#         neighbor_mask = jnp.expand_dims(atom_mask, axis=-2)
#         bond_feat, acc_bond_feat = PairFeatureUpdate(
#             self.config.bond_update, self.global_config,
#         )(atom_feat, neighbor_atom_feat, atom_mask, neighbor_mask, bond_feat, acc_bond_feat, bond_mask,)

#         ## atom update
#         atom_feat, acc_atom_feat = ResTransformerBlock(
#             self.config.atom_update, self.global_config
#         )(atom_feat, acc_atom_feat, atom_mask, bond_feat, bond_mask,)

#         return atom_feat, acc_atom_feat, bond_feat, acc_bond_feat

class ElecEncoder(nn.Module):
    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, s_i, z_ij, m_ij):
        ## s_i: (B, A, F) 
        ## z_ij: (B, A, A, F)
        dt = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32
        hd = self.config.dim_feature
        m_ij = jnp.int32(m_ij)
        pos_emb = PositionalEmbedding(
            self.config.positional_embedding, self.global_config,)
        geo_attention = GeoAttention(
            self.config.geo_attention, self.global_config,)
        transition = Transition(
            self.config.transition, self.global_config,)
        post_norm = NormBlock(
            self.global_config.norm_method, self.global_config.norm_small)
        s_i = nn.Dense(features=hd, use_bias=False, dtype=dt)(s_i)
        s_i = get_activation(self.config.activation)(s_i)
        s_i = nn.Dense(features=hd, use_bias=False, dtype=dt)(s_i)
        z_ij = nn.Dense(features=hd, use_bias=False, dtype=dt)(z_ij)
        for _ in range(self.config.n_iter):
            q_i, k_ij, v_ij = pos_emb(s_i, z_ij,)
            # breakpoint()
            ds_i = geo_attention(q_i, k_ij, v_ij, m_ij)
            ds_i = nn.Dropout(
                rate=self.config.dropout_rate, deterministic=(not self.global_config.dropout_flag)
            )(ds_i)
            s_i += ds_i
            # s_i = post_norm(s_i)
            s_i = transition(s_i)
        
        return s_i