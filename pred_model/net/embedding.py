import jax
import jax.numpy as jnp
import flax.linen as nn
import functools

from jax import Array
from flax.linen.initializers import lecun_normal, truncated_normal, normal, glorot_uniform, zeros_init, ones_init
from typing import Optional
from ml_collections.config_dict import ConfigDict
from jax.experimental.pallas.ops.attention import segment_mask

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from molsculptor.src.common.rbf.gaussian import GaussianBasis
from molsculptor.src.common.rbf.loggaussian import LogGaussianBasis
from molsculptor.src.module.transformer import NormBlock

class PositionalEmbedding(nn.Module):

    config: ConfigDict
    global_config: ConfigDict

    @nn.compact        
    def __call__(self, 
                 x_i: Array,
                 g_ij: Array,
                 time: float = 0.0,
                 ):
        ## x_i: (B, A, F), g_ij: (B, A, A, F), 3d raw feat
        
        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32
        # Initializing params
        if self.config.use_public_layer_norm:
            norm_fn = NormBlock(
                self.global_config.norm_method, self.global_config.norm_small, name="norm",)
            x_norm_fn = norm_fn
            g_norm_fn = norm_fn 
        else:
            x_norm_fn = NormBlock(
                self.global_config.norm_method, self.global_config.norm_small, name="x_norm",)
            g_norm_fn = NormBlock(
                self.global_config.norm_method, self.global_config.norm_small, name="g_norm",)
        
        q_gen = nn.Dense(features=self.config.dim_feature, use_bias=False, name="q_gen",
                         param_dtype=jnp.float32, dtype=arr_dtype)
        k_gen = nn.Dense(features=self.config.dim_feature, use_bias=False, name="k_gen",
                         param_dtype=jnp.float32, dtype=arr_dtype)
        v_gen = nn.Dense(features=self.config.dim_feature, use_bias=False, name="v_gen",
                         param_dtype=jnp.float32, dtype=arr_dtype)

        # (B, A, A, F) -> (B, A, F)
        g_ii = jnp.diagonal(g_ij, axis1=1, axis2=2).swapaxes(1, 2)
        # (B, A, F) * (B, A, F) -> (B, A, F)
        xg_i = x_i * g_ii
        # (B, A, F) -> (B, A, 1, F)
        xg_ii = jnp.expand_dims(xg_i, axis=-2)

        # (B, A, A, F) * (B, 1, A, F) -> (B, A, A, F)
        xg_ij = jnp.expand_dims(x_i, axis=1) * g_ij

        # (B, A, 1, F)
        xg_ii = x_norm_fn(xg_ii + time)
        # (B, A, A, F)
        xg_ij = g_norm_fn(xg_ij + time)
        
        # (B, A, 1, F) -> (B, A, 1, F)
        q = q_gen(xg_ii)
        # (B, A, A, F) -> (B, A, A, F)
        k = k_gen(xg_ij)
        # (B, A, A, F) -> (B, A, A, F)
        v = v_gen(xg_ij)

        return q, k, v

class GraphEmbedding(nn.Module):
    """Vectorize atom and bond features for 2D graph."""

    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self,
                 atom_features: Array,
                 bond_features: Array,):
        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32

        #### atom feature embedding
        nunk = 1
        atom_emb_config = self.config.atom_embedding
        atom_type = jax.nn.one_hot(
            atom_features['atom_type'], num_classes = atom_emb_config.n_atom_type + nunk,
            dtype = arr_dtype,)
        formal_charge = jax.nn.one_hot(
            atom_features['formal_charge'] + 1, num_classes = atom_emb_config.n_formal_charge + nunk,
            dtype = arr_dtype,) ## add 1 for -1
        num_H = jax.nn.one_hot(
            atom_features['num_H'], num_classes = atom_emb_config.n_num_H + nunk,
            dtype = arr_dtype,)
        aromaticity = jax.nn.one_hot(
            atom_features['aromaticity'], num_classes = atom_emb_config.n_aromaticity + nunk,
            dtype = arr_dtype,)
        hybridization = jax.nn.one_hot(
            atom_features['hybridization'], num_classes = atom_emb_config.n_hybridization + nunk,
            dtype = arr_dtype,)
        chirality = jax.nn.one_hot(
            atom_features['chiral'], num_classes = atom_emb_config.n_chiral + nunk,
            dtype = arr_dtype,)
        ## (B, A, C_1) | ... | (B, A, C_n) -> (B, A, C)
        atom_raw_feat = jnp.concatenate(
            [atom_type, formal_charge, num_H, aromaticity, hybridization, chirality],
            axis = -1,)
        
        ##### bond feature embedding
        bond_emb_config = self.config.bond_embedding
        bond_type = jax.nn.one_hot(
            bond_features['bond_type'], num_classes = bond_emb_config.n_bond_type + nunk,
            dtype = arr_dtype,)
        stereo = jax.nn.one_hot(
            bond_features['stereo'], num_classes = bond_emb_config.n_stereo + nunk,
            dtype = arr_dtype,)
        conjugated = jax.nn.one_hot(
            bond_features['conjugated'], num_classes = bond_emb_config.n_conjugated + nunk,
            dtype = arr_dtype,)
        in_ring = jax.nn.one_hot(
            bond_features['in_ring'], num_classes = bond_emb_config.n_in_ring + nunk,
            dtype = arr_dtype,)
        # graph_distance = jax.nn.one_hot(
        #     bond_features['graph_distance'], num_classes = bond_emb_config.n_graph_distance,
        #     dtype = arr_dtype,)
        ## (B, A, A/N, C'_1) | ... | (B, A, A/N, C'_n) -> (B, A, A/N, C')
        bond_raw_feat = jnp.concatenate(
            [bond_type, stereo, conjugated, in_ring],
            axis = -1,)
        
        return atom_raw_feat, bond_raw_feat

def cosine_cutoff(distance, mask, cutoff):
    decay = 0.5 * (1 + jnp.cos(jnp.pi * distance / cutoff))
    mask = jnp.logical_and(mask, distance < cutoff)
    decay = jnp.where(mask, decay, 0)
    return decay, mask

def smooth_cutoff(distance, mask, cutoff):
    dis = distance / cutoff
    decay = 1.0 - 6.0 * jnp.power(dis, 5) + 15.0 * jnp.power(dis, 4) - 10.0 * jnp.power(dis, 3)
    mask_lower = distance < cutoff
    mask_lower = jnp.logical_and(mask_lower, mask)
    decay = jnp.where(mask_lower, decay, 0)
    return decay, mask_lower

class ConformationEmbedding(nn.Module):
    """Vectorize 3D features."""

    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, d_ij: Array, m_i: Array):
        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32
        cutoff_fn = functools.partial(cosine_cutoff, cutoff=self.config.cutoff)
        rbf_fn = LogGaussianBasis(self.config.rbf, self.global_config)
        
        bs_, a_, a_ = d_ij.shape
        m_ii = jnp.eye(a_, dtype=arr_dtype)
        d_ij = jnp.where(m_ii, self.config.d_self, d_ij)
        # (B, A, A,) -> (B, A, A, F)
        g_ij = rbf_fn(d_ij + 1e-6)
        if self.config.proj_flag:
            # (B, A, A, F) -> (B, A, A, D)
            g_ij = nn.Dense(
                features=self.config.proj_dim,
                use_bias=False,
                name="g_proj",
                param_dtype=jnp.float32,
                dtype=arr_dtype,
            )(g_ij)
        # (B, A, A,)
        m_ij = segment_mask(m_i, m_i)
        c_ij, _ = cutoff_fn(d_ij, m_ij)
        
        return g_ij, c_ij

class ElecEmbedding(nn.Module):

    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, features, atom_mask):
        # features: ceig, tdms, energies, os
        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32

        # ceig: (B, A, 108): atom raw features
        # tdms: (B, 5, A, A) -> (B, 5, A, A, C) -> (B, A, A, C)
        rbf_fn = GaussianBasis(self.config.rbf, self.global_config)
        mask = atom_mask[:, None] * atom_mask[..., None]
        edge_features = jnp.log10(jnp.sqrt(features['tdms']))
        # edge_features = jnp.where(edge_features > -3, edge_features, -5e4)
        # edge_mask = jnp.int32(edge_features > -3).any(axis=1) # ()
        edge_cutoff, edge_mask = cosine_cutoff(edge_features*(-1), mask[:, None], 3.) # < 1e-4
        b, ns, a, _ = edge_features.shape
        edge_features = jnp.where(mask[:, None], edge_features, -5e4)
        edge_features = jnp.reshape(edge_features, (b * ns, a, a))
        edge_features = rbf_fn(edge_features) # (b*ns, a, a, nbf)
        edge_features = jnp.reshape(edge_features, (b, ns, a, a, -1)) # (B, 5, A, A, C)
        choice = jnp.argmax(features['os'], axis=-1, keepdims=True) # (B, 1)
        edge_features = edge_features[jnp.arange(b)[:, None], choice].squeeze(1) # (B, A, A, C)
        edge_cutoff = edge_cutoff[jnp.arange(b)[:, None], choice].squeeze(1) # (B, A, A)
        # weights = self.param('tdms_weights', nn.initializers.truncated_normal(stddev=0.2), (ns,), jnp.float32)
        # edge_features = jnp.einsum('bnijk,n->bijk', edge_features, weights)

        return features['ceig'], edge_features, edge_cutoff
