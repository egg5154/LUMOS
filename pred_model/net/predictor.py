import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import jax
import jax.numpy as jnp
import flax.linen as nn

from jax import Array
from ml_collections.config_dict import ConfigDict
from flax.linen.initializers import truncated_normal
from typing import Union, Optional, Tuple

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from molsculptor.src.model.transformer import AttentionBlock
from molsculptor.src.common.layers.mlp import MLP
from molsculptor.src.module.transformer import NormBlock

from .embedding import GraphEmbedding, ConformationEmbedding, ElecEmbedding
from .encoder import MolEncoder, ConfEncoder, SolEncoder, ElecEncoder, FeatureTransformer, ResTransformerBlock, CondEmbedding
from .mpn import MPNEncoder, AttnMPNEncoder

class Readout(nn.Module):

    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, input_features, elec_features):
        # features: (B, F)
        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32

        _, f_ = input_features.shape
        preds = MLP(
            output_sizes = [f_ // 2, 1],
            activation = 'relu',
            param_dtype = jnp.float32,
            dtype = arr_dtype,
        )(input_features).squeeze(-1) ## (B,)
        return preds

class AbsReadout(nn.Module):

    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, input_features, elec_features):
        # features: (B, F)
        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32

        _, f_ = input_features.shape
        preds = MLP(
            output_sizes = [f_ // 2, 1],
            activation = 'relu',
            param_dtype = jnp.float32,
            dtype = arr_dtype,
        )(input_features).squeeze(-1) ## (B,)
        return preds

class EmiReadout(nn.Module):
    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, input_features, elec_features):
        # features: (B, F)
        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32

        _, f_ = input_features.shape
        preds = MLP(
            output_sizes = [f_ // 2, 1],
            activation = 'relu',
            param_dtype = jnp.float32,
            dtype = arr_dtype,
        )(input_features).squeeze(-1) ## (B,)
        return preds
    
class EpsReadout(nn.Module):
    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, input_features, elec_features):
        # features: (B, F)
        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32

        _, f_ = input_features.shape
        preds = MLP(
            output_sizes = [f_ // 2, 1],
            activation = 'relu',
            param_dtype = jnp.float32,
            dtype = arr_dtype,
        )(input_features).squeeze(-1) ## (B,)
        return preds

class PlqyReadout(nn.Module):
    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, input_features, elec_features):
        # features: (B, F)
        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32


        _, f_ = input_features.shape
        preds = MLP(
            output_sizes = [f_ // 2, 1],
            activation = 'relu',
            param_dtype = jnp.float32,
            dtype = arr_dtype,
        )(input_features).squeeze(-1) ## (B,)
        return preds
    
_get_readout = {
    'abs': AbsReadout,
    'emi': EmiReadout,
    'e': EpsReadout,
    'plqy': PlqyReadout,
}


class Predictor(nn.Module):
    """Module for predicting /lambda_ex or /lambda_em."""
    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, 
                 mol_features: dict, 
                 solvent_features: dict = None,
                 elec_features: dict = None):
        
        norm_method = self.global_config.norm_method
        norm_small = self.global_config.norm_small
        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32
        
        ## mol embedding
        f_raw_atom, f_raw_bond = GraphEmbedding(
            self.config.graph_embedding, self.global_config
            )(mol_features['atom_features'], mol_features['bond_features'])
        neighbor_list, rev_bond_list = \
            mol_features['bond_features']['neighbor_list'], mol_features['bond_features']['rev_bond_list']
        m_atom, m_bond = \
            mol_features['atom_features']['atom_mask'], mol_features['bond_features']['bond_mask']
        
        f_atom = MPNEncoder(self.config.mol_encoder, self.global_config)(f_raw_atom, f_raw_bond, neighbor_list, rev_bond_list)
        # (B, A, F_atom) -> (B, F_atom)
        f_pooled_mol = jnp.sum(f_atom * m_atom[..., None], axis=-2) / (jnp.sum(m_atom, axis=-1, keepdims=True) + 1e-6)
        bs, atm, _ = f_atom.shape

        # ## mol fingerprints
        # f_mol_fingerprints = mol_features['fingerprints']  # (B, F_fp)

        # ## conf embedding
        # if self.config.use_conformation:
        #     f_3d, c_3d = ConformationEmbedding(
        #         self.config.conformation_embedding, self.global_config
        #         )(mol_features['distance_matrix'], mol_features['atom_features']['atom_mask']) # (B, A, A, F_3d)
        #     f_conf_atom = ConfEncoder(self.config.conf_encoder, self.global_config)(f_atom, f_3d, c_3d) ## TODO
        #     m_conf_atom = m_atom
        #     # (B, A, F_conf) -> (B, F_conf)
        #     f_pooled_mol = jnp.sum(f_conf_atom * m_conf_atom[..., None], axis=-2) / (jnp.sum(m_conf_atom, axis=-1, keepdims=True) + 1e-6)
        
        ## solvent embedding
        if self.config.use_solvent:
            f_raw_sol_atom, f_raw_sol_bond = GraphEmbedding(
                self.config.graph_embedding, self.global_config
                )(solvent_features['atom_features'], solvent_features['bond_features'])
            m_sol_atom, m_sol_bond = \
                solvent_features['atom_features']['atom_mask'], solvent_features['bond_features']['bond_mask']
            sol_neighbor_list, sol_rev_bond_list = \
                solvent_features['bond_features']['neighbor_list'], solvent_features['bond_features']['rev_bond_list']
            f_sol_atom = MPNEncoder(
                self.config.sol_encoder, self.global_config)(f_raw_sol_atom, f_raw_sol_bond, sol_neighbor_list, sol_rev_bond_list)
            f_pooled_sol = jnp.sum(
                f_sol_atom * m_sol_atom[..., None], axis=-2) / (jnp.sum(m_sol_atom, axis=-1, keepdims=True) + 1e-6)
            ## sol eps embedding
            # f_mol_fingerprints = jnp.concatenate(
            #     [f_mol_fingerprints, solvent_features['dielectric_const']], axis=-1)
            # f_sol_fingerprints = solvent_features['dielectric_const']
        else:
            f_pooled_sol = jax.lax.stop_gradient(jnp.zeros(shape=(bs, 0), dtype=f_atom.dtype))
        
        # ## electron embedding
        # if self.config.use_electron:
        #     f_raw_elec_atom, f_raw_elec_bond, m_elec_bond = ElecEmbedding(
        #         self.config.elec_embedding, self.global_config)(elec_features, m_atom)
        #     """Full connection in ElecEncoder"""
        #     # m_elec_bond = jnp.ones_like(m_elec_bond)
        #     f_elec_atom = ElecEncoder(self.config.elec_encoder, self.global_config)(f_raw_elec_atom, f_raw_elec_bond, m_elec_bond)
        #     f_pooled_elec = jnp.sum(
        #         f_elec_atom * m_atom[..., None], axis=-2) / (jnp.sum(m_atom, axis=-1, keepdims=True) + 1e-6)
        # else:
        #     f_pooled_elec = jax.lax.stop_gradient(jnp.zeros(shape=(bs, 0), dtype=f_atom.dtype))
        
        ## add
        # if self.config.use_molfp:
        #     f_mol_fingerprints = nn.Dense(
        #         features=f_pooled_mol.shape[-1], use_bias=False, dtype=arr_dtype,
        #         kernel_init=nn.initializers.zeros_init())(f_mol_fingerprints)
        #     f_pooled_mol += f_mol_fingerprints
        #     if self.config.use_solvent:
        #         f_sol_fingerprints = nn.Dense(
        #             features=f_pooled_sol.shape[-1], use_bias=False, dtype=arr_dtype,
        #             kernel_init=nn.initializers.zeros_init())(f_sol_fingerprints)
        #         f_pooled_sol += f_sol_fingerprints

        # ## film
        # if self.config.use_molfp:
        #     f_mol_gamma = nn.Dense(
        #         features=f_pooled_mol.shape[-1], use_bias=False, dtype=arr_dtype)(f_mol_fingerprints)
        #     f_mol_beta = nn.Dense(
        #         features=f_pooled_mol.shape[-1], use_bias=False, dtype=arr_dtype)(f_mol_fingerprints)
        #     f_pooled_mol = f_mol_gamma * f_pooled_mol + f_mol_beta
        #     if self.config.use_solvent:
        #         f_sol_gamma = nn.Dense(
        #             features=f_pooled_sol.shape[-1], use_bias=False, dtype=arr_dtype)(f_sol_fingerprints)
        #         f_sol_beta = nn.Dense(
        #             features=f_pooled_sol.shape[-1], use_bias=False, dtype=arr_dtype)(f_sol_fingerprints)
        #         f_pooled_sol = f_sol_gamma * f_pooled_sol + f_sol_beta
        # ## concat
        # else:
        #     f_mol_fingerprints = jax.lax.stop_gradient(jnp.zeros(shape=(bs, 0), dtype=f_atom.dtype))
        # f_pooled = jnp.concatenate([f_pooled_mol, f_pooled_sol, f_mol_fingerprints, f_pooled_elec], axis=-1)
        f_pooled = jnp.concatenate([f_pooled_mol, f_pooled_sol,], axis=-1)

        readout_module = _get_readout[self.config.label_col_name]
        return readout_module(self.config.readout, self.global_config)(f_pooled, elec_features)

class LatentReadout(nn.Module):
    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, input_features,):
        # features: (B, F)
        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32

        _, f_ = input_features.shape
        preds = MLP(
            output_sizes = [f_ * 2, f_, 1],
            activation = 'relu',
            param_dtype = jnp.float32,
            dtype = arr_dtype,
        )(input_features).squeeze(-1) ## (B,)
        return preds

class LatentAddPredictor(nn.Module):

    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, latents: Array, solvent_features: dict = None):
        
        bs, f = latents.shape
        latents = jnp.sum(latents.reshape(bs, 16, 32), axis=1) ## test
        
        ## solvent embedding
        if self.config.use_solvent:
            f_raw_sol_atom, f_raw_sol_bond = GraphEmbedding(
                self.config.graph_embedding, self.global_config
                )(solvent_features['atom_features'], solvent_features['bond_features'])
            m_sol_atom, m_sol_bond = \
                solvent_features['atom_features']['atom_mask'], solvent_features['bond_features']['bond_mask']
            sol_neighbor_list, sol_rev_bond_list = \
                solvent_features['bond_features']['neighbor_list'], solvent_features['bond_features']['rev_bond_list']
            f_sol_atom = MPNEncoder(
                self.config.sol_encoder, self.global_config)(f_raw_sol_atom, f_raw_sol_bond, sol_neighbor_list, sol_rev_bond_list)
            f_pooled_sol = jnp.sum(
                f_sol_atom * m_sol_atom[..., None], axis=-2) / (jnp.sum(m_sol_atom, axis=-1, keepdims=True) + 1e-6)
        else:
            f_pooled_sol = jax.lax.stop_gradient(jnp.zeros(shape=(bs, 0), dtype=latents.dtype))
        
        f_pooled = jnp.concatenate([latents, f_pooled_sol], axis=-1)
        return LatentReadout(self.config.readout, self.global_config)(f_pooled,)


class LatentConcatPredictor(nn.Module):

    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, latents: Array, solvent_features: dict = None):
        
        bs, f = latents.shape
        
        ## solvent embedding
        if self.config.use_solvent:
            f_raw_sol_atom, f_raw_sol_bond = GraphEmbedding(
                self.config.graph_embedding, self.global_config
                )(solvent_features['atom_features'], solvent_features['bond_features'])
            m_sol_atom, m_sol_bond = \
                solvent_features['atom_features']['atom_mask'], solvent_features['bond_features']['bond_mask']
            sol_neighbor_list, sol_rev_bond_list = \
                solvent_features['bond_features']['neighbor_list'], solvent_features['bond_features']['rev_bond_list']
            f_sol_atom = MPNEncoder(
                self.config.sol_encoder, self.global_config)(f_raw_sol_atom, f_raw_sol_bond, sol_neighbor_list, sol_rev_bond_list)
            f_pooled_sol = jnp.sum(
                f_sol_atom * m_sol_atom[..., None], axis=-2) / (jnp.sum(m_sol_atom, axis=-1, keepdims=True) + 1e-6)
        else:
            f_pooled_sol = jax.lax.stop_gradient(jnp.zeros(shape=(bs, 0), dtype=latents.dtype))
        
        f_pooled = jnp.concatenate([latents, f_pooled_sol], axis=-1)
        return _get_readout[self.config.label_col_name](self.config.readout, self.global_config)(f_pooled, None)
    
from .encoder import CrossAttentionModule
class UnifiedPredictor(nn.Module):
    """Module for predicting all four properties.
    Note that \lambda_em = \lambda_ex + stokes_shift.
    """
    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, 
                 mol_features: dict, 
                 solvent_features: dict = None,
                 aux_features: dict = None,):
        
        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32
        
        ## mol embedding
        f_raw_atom, f_raw_bond = GraphEmbedding(
            self.config.graph_embedding, self.global_config
            )(mol_features['atom_features'], mol_features['bond_features'])
        neighbor_list, rev_bond_list = \
            mol_features['bond_features']['neighbor_list'], mol_features['bond_features']['rev_bond_list']
        m_atom, m_bond = \
            mol_features['atom_features']['atom_mask'], mol_features['bond_features']['bond_mask']
        
        f_atom = MPNEncoder(self.config.mol_encoder, self.global_config)(f_raw_atom, f_raw_bond, neighbor_list, rev_bond_list)
        bs, atm, _ = f_atom.shape
        
        # ## conf embedding
        # if self.config.use_conformation:
        #     f_3d, c_3d = ConformationEmbedding(
        #         self.config.conformation_embedding, self.global_config
        #         )(mol_features['distance_matrix'], mol_features['atom_features']['atom_mask']) # (B, A, A, F_3d)
        #     f_atom = ConfEncoder(self.config.conf_encoder, self.global_config)(f_atom, f_3d, c_3d) ## TODO
        
        ## solvent embedding
        if self.config.use_solvent:
            f_raw_sol_atom, f_raw_sol_bond = GraphEmbedding(
                self.config.graph_embedding, self.global_config
                )(solvent_features['atom_features'], solvent_features['bond_features'])
            m_sol_atom, m_sol_bond = \
                solvent_features['atom_features']['atom_mask'], solvent_features['bond_features']['bond_mask']
            sol_neighbor_list, sol_rev_bond_list = \
                solvent_features['bond_features']['neighbor_list'], solvent_features['bond_features']['rev_bond_list']
            f_sol_atom = MPNEncoder(
                self.config.sol_encoder, self.global_config)(f_raw_sol_atom, f_raw_sol_bond, sol_neighbor_list, sol_rev_bond_list)
        else:
            f_sol_atom = jax.lax.stop_gradient(jnp.zeros(shape=(bs, 0, f_atom.shape[-1]), dtype=f_atom.dtype))
            m_sol_atom = jax.lax.stop_gradient(jnp.zeros(shape=(bs, 0), dtype=f_atom.dtype))
        
        # (B, A, F) | (B, A_sol, F) -> (B, A + A_sol, F)
        n_props = 4
        f_atom = jnp.concatenate([f_atom, f_sol_atom], axis=1)
        m_atom = jnp.concatenate([m_atom, m_sol_atom], axis=1)
        print(f_sol_atom.mean(), f_sol_atom.min(), f_sol_atom.max())
        # f_pooled = jnp.ones((bs, n_props, f_atom.shape[-1]), dtype=f_atom.dtype)
        f_pooled = self.param(
            'Queries', truncated_normal(stddev=1.), (1, n_props, f_atom.shape[-1]), dtype=arr_dtype
        )
        f_pooled = jnp.tile(f_pooled, (bs, 1, 1))  # (B, n_props, F)
        # (B, n_props, F), (B, A + A_sol, n_props)
        f_pooled, attn_weights = CrossAttentionModule(
            self.config.cross_attention_module, self.global_config
        )(f_pooled, f_atom, jnp.ones((bs, n_props), jnp.int32), m_atom)  # (B, n_props, F)
        
        # (B, n_props, F) -> (B, n_props)
        print(f_pooled.mean(), f_pooled.min(), f_pooled.max())
        _, _, f_ = f_pooled.shape
        preds = {'abs': None, 'stokes': None, 'e': None, 'plqy': None,}
        for i, k in enumerate(preds.keys()):
            preds[k] = MLP(
                output_sizes = [f_ // 2, 1],
                activation = 'relu',
                dtype = arr_dtype,
                param_dtype = jnp.float32,
            )(f_pooled[:, i, :]).squeeze(-1)
        preds['emi'] = preds['abs'] + preds['stokes']
        preds['attn_weights'] = attn_weights

        return preds

class UnifiedLatentConcatPredictor(nn.Module):

    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, latents: Array, solvent_features: dict = None):
        
        bs, f = latents.shape
        
        ## solvent embedding
        if self.config.use_solvent:
            f_raw_sol_atom, f_raw_sol_bond = GraphEmbedding(
                self.config.graph_embedding, self.global_config
                )(solvent_features['atom_features'], solvent_features['bond_features'])
            m_sol_atom, m_sol_bond = \
                solvent_features['atom_features']['atom_mask'], solvent_features['bond_features']['bond_mask']
            sol_neighbor_list, sol_rev_bond_list = \
                solvent_features['bond_features']['neighbor_list'], solvent_features['bond_features']['rev_bond_list']
            f_sol_atom = MPNEncoder(
                self.config.sol_encoder, self.global_config)(f_raw_sol_atom, f_raw_sol_bond, sol_neighbor_list, sol_rev_bond_list)
            f_pooled_sol = jnp.sum(
                f_sol_atom * m_sol_atom[..., None], axis=-2) / (jnp.sum(m_sol_atom, axis=-1, keepdims=True) + 1e-6)
        else:
            f_pooled_sol = jax.lax.stop_gradient(jnp.zeros(shape=(bs, 0), dtype=latents.dtype))
        
        f_pooled = jnp.concatenate([latents, f_pooled_sol], axis=-1)
        preds = {
            'abs': Readout(self.config.readout, self.global_config)(f_pooled, None),
            'stokes': Readout(self.config.readout, self.global_config)(f_pooled, None),
            'e': Readout(self.config.readout, self.global_config)(f_pooled, None),
            'plqy': Readout(self.config.readout, self.global_config)(f_pooled, None),
        }
        preds['emi'] = preds['abs'] + preds['stokes']
        return preds

class DeltaPredictor(nn.Module):

    config: ConfigDict
    global_config: ConfigDict

    @nn.compact
    def __call__(self, 
                 mol_features: dict, solvent_features: dict, aux_features: dict = None,):

        arr_dtype = jnp.bfloat16 if self.global_config.bf16_flag else jnp.float32

        ## mol embedding
        f_raw_atom, f_raw_bond = GraphEmbedding(
            self.config.graph_embedding, self.global_config
            )(mol_features['atom_features'], mol_features['bond_features'])
        neighbor_list, rev_bond_list = \
            mol_features['bond_features']['neighbor_list'], mol_features['bond_features']['rev_bond_list']
        m_atom, m_bond = \
            mol_features['atom_features']['atom_mask'], mol_features['bond_features']['bond_mask']
        
        f_atom = MPNEncoder(self.config.mol_encoder, self.global_config)(f_raw_atom, f_raw_bond, neighbor_list, rev_bond_list)
        # (B, A, F_atom) -> (B, F_atom)
        f_pooled_mol = jnp.sum(f_atom * m_atom[..., None], axis=-2) / (jnp.sum(m_atom, axis=-1, keepdims=True) + 1e-6)
        
        ## solvent embedding
        f_raw_sol_atom, f_raw_sol_bond = GraphEmbedding(
            self.config.graph_embedding, self.global_config
            )(solvent_features['atom_features'], solvent_features['bond_features'])
        m_sol_atom, m_sol_bond = \
            solvent_features['atom_features']['atom_mask'], solvent_features['bond_features']['bond_mask']
        sol_neighbor_list, sol_rev_bond_list = \
            solvent_features['bond_features']['neighbor_list'], solvent_features['bond_features']['rev_bond_list']
        f_sol_atom = MPNEncoder(
            self.config.sol_encoder, self.global_config)(f_raw_sol_atom, f_raw_sol_bond, sol_neighbor_list, sol_rev_bond_list)
        f_pooled_sol = jnp.sum(
            f_sol_atom * m_sol_atom[..., None], axis=-2) / (jnp.sum(m_sol_atom, axis=-1, keepdims=True) + 1e-6)
        
        f_pooled = jnp.concatenate([f_pooled_mol, f_pooled_sol], axis=-1)
        f_ = f_pooled.shape[-1]
        preds = {
            'abs_scale_shift': MLP(
                output_sizes = [f_ // 2, 2],
                activation = 'relu',
                param_dtype = jnp.float32,
                dtype = arr_dtype,
            )(f_pooled,),
            'emi_scale_shift': MLP(
                output_sizes = [f_ // 2, 2],
                activation = 'relu',
                param_dtype = jnp.float32,
                dtype = arr_dtype,
            )(f_pooled,),
        }
        return preds