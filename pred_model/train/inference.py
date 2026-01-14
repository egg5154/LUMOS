import numpy as np
import pandas as pd
import concurrent.futures
import pickle as pkl

import jax
import functools
from logging import Logger
from ml_collections.config_dict import ConfigDict
from rdkit import Chem
from rdkit.Chem import rdmolops, AllChem
from .dataloader import get_neighbor_features, get_sparse_features
ENCODING_DTYPE = np.int32

def read_sdf(fn):
    supplier = Chem.SDMolSupplier(fn)
    return supplier # molecule list

def read_sdf_in_parallel(fns, nworker = 32):
    with concurrent.futures.ThreadPoolExecutor(max_workers = nworker) as executor:
        results = list(executor.map(read_sdf, fns))
    return results

def encoding_graphs(mol_to_process: Chem.Mol, remove_hs: bool = True):
    if remove_hs: mol_to_process = Chem.RemoveHs(mol_to_process)

    #### get atom features:
    #### atom type, formal charge, degree, #H, aromaticity and hybridization, chiral
    atom_type = [atom.GetAtomicNum() for atom in mol_to_process.GetAtoms()]
    atom_type = np.array(atom_type, ENCODING_DTYPE)
    formal_charge = [atom.GetFormalCharge() for atom in mol_to_process.GetAtoms()]
    formal_charge = np.array(formal_charge, ENCODING_DTYPE)
    num_degree = [atom.GetTotalDegree() for atom in mol_to_process.GetAtoms()]
    num_degree = np.array(num_degree, ENCODING_DTYPE)
    num_H = [atom.GetTotalNumHs() for atom in mol_to_process.GetAtoms()]
    num_H = np.array(num_H, ENCODING_DTYPE)
    aromaticity = [atom.GetIsAromatic() for atom in mol_to_process.GetAtoms()]
    aromaticity = np.array(aromaticity, ENCODING_DTYPE)
    hybridization = [atom.GetHybridization() for atom in mol_to_process.GetAtoms()]
    hybridization = np.array(hybridization, ENCODING_DTYPE)
    chiral = []
    chiral_f = {"S": 1, "R": 2}
    for atom in mol_to_process.GetAtoms():
        if atom.HasProp('_CIPCode'):
            try:
                chiral.append(chiral_f[atom.GetProp('_CIPCode')])
            except:
                chiral.append(3) ## unk
        else:
            chiral.append(0) ## others
    chiral = np.array(chiral, ENCODING_DTYPE)

    #### get bond features:
    #### bond type, stereo, conjugated, in ring, graph distance
    num_atoms = mol_to_process.GetNumAtoms()
    bond_type = np.zeros((num_atoms, num_atoms), ENCODING_DTYPE)
    for bond in mol_to_process.GetBonds():
        bond_type[bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()] = bond.GetBondType()
        bond_type[bond.GetEndAtomIdx(), bond.GetBeginAtomIdx()] = bond.GetBondType()
    stereo = np.zeros((num_atoms, num_atoms), ENCODING_DTYPE)
    for bond in mol_to_process.GetBonds():
        stereo[bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()] = bond.GetStereo()
        stereo[bond.GetEndAtomIdx(), bond.GetBeginAtomIdx()] = bond.GetStereo()
    conjugated = np.zeros((num_atoms, num_atoms), ENCODING_DTYPE)
    for bond in mol_to_process.GetBonds():
        conjugated[bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()] = bond.GetIsConjugated() + 1
        conjugated[bond.GetEndAtomIdx(), bond.GetBeginAtomIdx()] = bond.GetIsConjugated() + 1
    in_ring = np.zeros((num_atoms, num_atoms), ENCODING_DTYPE)
    for bond in mol_to_process.GetBonds():
        in_ring[bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()] = bond.IsInRing() + 1
        in_ring[bond.GetEndAtomIdx(), bond.GetBeginAtomIdx()] = bond.IsInRing() + 1 ## for unk
    graph_distance = np.zeros((num_atoms, num_atoms), ENCODING_DTYPE) #### 24-06-19 add graph distance
    distance_matrix = rdmolops.GetDistanceMatrix(mol_to_process)
    graph_distance = np.asarray(distance_matrix, dtype=ENCODING_DTYPE)

    atom_features = {
        "atom_type": atom_type,
        "formal_charge": formal_charge,
        "num_degree": num_degree,
        "num_H": num_H,
        "aromaticity": aromaticity,
        "hybridization": hybridization,
        "chiral": chiral,
        "atom_mask": np.ones_like(atom_type, dtype=ENCODING_DTYPE),
    }

    bond_features = {
        "bond_type": bond_type,
        "stereo": stereo,
        "conjugated": conjugated,
        "in_ring": in_ring,
        "bond_mask": np.array(bond_type > 0, dtype=ENCODING_DTYPE),
        "graph_distance": graph_distance,
    }

    graph_features = {
        "atom_features": atom_features,
        "bond_features": bond_features,
    }

    return graph_features

def crop_pad_fn(arr: np.ndarray, max_natom: int = 128,):
    n_heavy_atom = arr.shape[0]
    if arr.ndim == 1:
        return np.pad(arr, (0, max_natom - n_heavy_atom), mode='constant', constant_values=0)
    elif arr.ndim == 2:
        assert arr.shape[0] == arr.shape[1]
        return np.pad(arr, 
            ((0, max_natom - n_heavy_atom), (0, max_natom - n_heavy_atom)), mode='constant', constant_values=0)
    else:
        raise ValueError(f"Not supported array with ndim = {arr.ndim}.")

class InferDataLoader:

    def __init__(self, name_list: pd.DataFrame, config: ConfigDict, logger: Logger):

        self.logger = logger
        self.config = config
        if self.config.data_format == 'sdf':
            self.name_list = pd.DataFrame({'path': name_list})
            self.load_data = self.load_data_sdf
        elif self.config.data_format == 'smiles':
            self.name_list = name_list
            self.load_data = self.load_data_smiles
        else:
            raise ValueError(f"Not supported data format: {self.config.data_format}.")

    def load_data_smiles(self,):
        # breakpoint()
        mols: list[Chem.Mol] = [Chem.MolFromSmiles(smiles.split(' ')[0]) for smiles in self.name_list]
        solvents: list[Chem.Mol] = [Chem.MolFromSmiles(smiles.split(' ')[1]) for smiles in self.name_list]
        self.data_size = len(mols)
        mol_features = [encoding_graphs(mol) for mol in mols]

        # padding and stack
        atom_feature_keys = list(mol_features[0]['atom_features'].keys())
        bond_feature_keys = list(mol_features[0]['bond_features'].keys())
        _pad_fn = functools.partial(crop_pad_fn, max_natom = self.config.n_pad_atom)
        mol_features = {
            'atom_features': {
                k: np.stack([_pad_fn(d['atom_features'][k],) for d in mol_features], axis=0) for k in atom_feature_keys
                },
            'bond_features': {
                k: np.stack([_pad_fn(d['bond_features'][k],) for d in mol_features], axis=0) for k in bond_feature_keys
                },
        }
        if self.config.sparse_flag:
            ## If sparse = True, bond features will be gathered: (B, A, A) -> (B, A, N)
            mol_neighbor_list, mol_rev_bond_list = \
                get_neighbor_features(mol_features['bond_features']['bond_mask'], self.config.n_max_neighbor)
            mol_features['bond_features'] = jax.tree_util.tree_map(
                lambda x: get_sparse_features(x, mol_neighbor_list), mol_features['bond_features'],)
            mol_features['bond_features']['neighbor_list'] = mol_neighbor_list
            mol_features['bond_features']['rev_bond_list'] = mol_rev_bond_list

        sol_features = [encoding_graphs(solvent) for solvent in solvents]
        _sol_pad_fn = functools.partial(crop_pad_fn, max_natom = self.config.n_sol_pad_atom)
        sol_features = {
            'atom_features': {
                k: np.stack([_sol_pad_fn(d['atom_features'][k]) for d in sol_features], axis=0) for k in atom_feature_keys
                },
            'bond_features': {
                k: np.stack([_sol_pad_fn(d['bond_features'][k]) for d in sol_features], axis=0) for k in bond_feature_keys
                },
        }
        if self.config.sparse_flag:
            sol_neighbor_list, sol_rev_bond_list = \
                get_neighbor_features(sol_features['bond_features']['bond_mask'], self.config.n_max_neighbor)
            sol_features['bond_features'] = jax.tree_util.tree_map(
                lambda x: get_sparse_features(x, sol_neighbor_list), sol_features['bond_features'],)
            sol_features['bond_features']['neighbor_list'] = sol_neighbor_list
            sol_features['bond_features']['rev_bond_list'] = sol_rev_bond_list
        
        return mol_features, sol_features

    def load_data_sdf(self,):
        suppliers = read_sdf_in_parallel(self.name_list['path'].tolist(), self.config['nworker'])
        start_index, n_mols, mols = [0,], [], []
        for supp in suppliers:
            start_index.append(len(supp) + start_index[-1])
            n_mols.append(len(supp))
            mols.extend(supp)
        self.name_list['start_index'] = start_index[:-1]
        self.name_list['n_mols'] = n_mols
        self.data_size = len(mols)
        mols: list[Chem.Mol]
        mol_features = [encoding_graphs(mol) for mol in mols]
        distance_matrixs = [AllChem.Get3DDistanceMatrix(mol) for mol in mols]
        for feat, dm in zip(mol_features, distance_matrixs):
            feat['distance_matrix'] = dm
        # padding and stack
        atom_feature_keys = list(mol_features[0]['atom_features'].keys())
        bond_feature_keys = list(mol_features[0]['bond_features'].keys())
        _pad_fn = functools.partial(crop_pad_fn, max_natom = self.config.n_pad_atom)
        mol_features = {
            'distance_matrix': np.stack([_pad_fn(d['distance_matrix'],) for d in mol_features], axis=0),
            'atom_features': {
                k: np.stack([_pad_fn(d['atom_features'][k],) for d in mol_features], axis=0) for k in atom_feature_keys
                },
            'bond_features': {
                k: np.stack([_pad_fn(d['bond_features'][k],) for d in mol_features], axis=0) for k in bond_feature_keys
                },
        }
        if self.config.sparse_flag:
            ## If sparse = True, bond features will be gathered: (B, A, A) -> (B, A, N)
            mol_neighbor_list, mol_rev_bond_list = \
                get_neighbor_features(mol_features['bond_features']['bond_mask'], self.config.n_max_neighbor)
            mol_features['bond_features'] = jax.tree_util.tree_map(
                lambda x: get_sparse_features(x, mol_neighbor_list), mol_features['bond_features'],)
            mol_features['bond_features']['neighbor_list'] = mol_neighbor_list
            mol_features['bond_features']['rev_bond_list'] = mol_rev_bond_list
        
        sol_features = [encoding_graphs(Chem.MolFromSmiles(mol.GetProp('solvent'))) for mol in mols]
        _sol_pad_fn = functools.partial(crop_pad_fn, max_natom = self.config.n_sol_pad_atom)
        sol_features = {
            'atom_features': {
                k: np.stack([_sol_pad_fn(d['atom_features'][k]) for d in sol_features], axis=0) for k in atom_feature_keys
                },
            'bond_features': {
                k: np.stack([_sol_pad_fn(d['bond_features'][k]) for d in sol_features], axis=0) for k in bond_feature_keys
                },
        }
        if self.config.sparse_flag:
            sol_neighbor_list, sol_rev_bond_list = \
                get_neighbor_features(sol_features['bond_features']['bond_mask'], self.config.n_max_neighbor)
            sol_features['bond_features'] = jax.tree_util.tree_map(
                lambda x: get_sparse_features(x, sol_neighbor_list), sol_features['bond_features'],)
            sol_features['bond_features']['neighbor_list'] = sol_neighbor_list
            sol_features['bond_features']['rev_bond_list'] = sol_rev_bond_list
        
        return mol_features, sol_features
    
    def restore_label(self, label: np.ndarray, base: np.ndarray = 0.):
        label = label * self.config.scale + self.config.shift
        if self.config.label_col_name == 'e':
            label = np.expm1(label)
            label = np.where(label < 0, np.zeros_like(label), label)
            label = np.log10(label + 1e-12)
        return label

import flax.linen as nn
from ..net.predictor import Predictor, LatentConcatPredictor, LatentAddPredictor
LABEL_COL_NAMES = {'abs': 'abs', 'emi': 'emi', 'loge': 'e', 'plqy': 'plqy', 'all': 'all'}
def load_predictor_configs(config_path: str, label_name: str):
    with open(config_path, 'rb') as f:
        config_dicts = pkl.load(f)
    global_config = ConfigDict(config_dicts['global_config'])
    global_config.dropout_flag = False
    net_config = ConfigDict(config_dicts['net_config'])
    net_config.label_col_name = LABEL_COL_NAMES[label_name]
    return net_config, global_config

from .dataloader import get_fingerprint
import json
import os
# SCRIPT_PATH = os.path.dirname(os.path.abspath(__file__))
# with open(os.path.join(SCRIPT_PATH, '../../experiments/sol_name2smiles.json'), 'r') as f:
#     SOL_NAME2SMI = json.load(f)
# SOL_SMI2NAME = {v: k for k, v in SOL_NAME2SMI.items()}
# with open(os.path.join(SCRIPT_PATH, '../../experiments/sol_name2diconst.json'), 'r') as f:
#     SOL_NAME2DICONST = json.load(f)
class AllPredictor:

    def __init__(self, scale_shift: dict, ckpt_paths: dict,):
        self.scale_shift = scale_shift
        # self.solvent = solvent
        abs_predictor = Predictor(*load_predictor_configs(ckpt_paths['abs'], 'abs'))
        self.abs_prediction = jax.jit(abs_predictor.apply)
        emi_predictor = Predictor(*load_predictor_configs(ckpt_paths['emi'], 'emi'))
        self.emi_prediction = jax.jit(emi_predictor.apply)
        loge_predictor = Predictor(*load_predictor_configs(ckpt_paths['loge'], 'loge'))
        self.loge_prediction = jax.jit(loge_predictor.apply)
        plqy_predictor = Predictor(*load_predictor_configs(ckpt_paths['plqy'], 'plqy'))
        self.plqy_prediction = jax.jit(plqy_predictor.apply)

    def load_data(self, smiles_list: list[str], solvent_smiles_list: list[str] = None,):
        mols: list[Chem.Mol] = \
            [Chem.MolFromSmiles(smiles) for smiles in smiles_list]
        mol_features = [encoding_graphs(mol) for mol in mols]
        # fingerprints = np.stack([get_fingerprint(smiles) for smiles in smiles_list], axis=0)
        # padding and stack
        atom_feature_keys = list(mol_features[0]['atom_features'].keys())
        bond_feature_keys = list(mol_features[0]['bond_features'].keys())
        _pad_fn = functools.partial(crop_pad_fn, max_natom = 128)
        mol_features = {
            'atom_features': {
                k: np.stack([_pad_fn(d['atom_features'][k],) for d in mol_features], axis=0) for k in atom_feature_keys
                },
            'bond_features': {
                k: np.stack([_pad_fn(d['bond_features'][k],) for d in mol_features], axis=0) for k in bond_feature_keys
                },
            # 'fingerprints': fingerprints,
        }
        mol_neighbor_list, mol_rev_bond_list = \
            get_neighbor_features(mol_features['bond_features']['bond_mask'], 5)
        mol_features['bond_features'] = jax.tree_util.tree_map(
            lambda x: get_sparse_features(x, mol_neighbor_list), mol_features['bond_features'],)
        mol_features['bond_features']['neighbor_list'] = mol_neighbor_list
        mol_features['bond_features']['rev_bond_list'] = mol_rev_bond_list

        sol_features = None
        if solvent_smiles_list is not None:
            assert len(smiles_list) == len(solvent_smiles_list)
            solvents: list[Chem.Mol] = [Chem.MolFromSmiles(s) for s in solvent_smiles_list]
            sol_features = [encoding_graphs(solvent) for solvent in solvents]
            _sol_pad_fn = functools.partial(crop_pad_fn, max_natom = 16)
            sol_features = {
                'atom_features': {
                    k: np.stack([_sol_pad_fn(d['atom_features'][k]) for d in sol_features], axis=0) for k in atom_feature_keys
                    },
                'bond_features': {
                    k: np.stack([_sol_pad_fn(d['bond_features'][k]) for d in sol_features], axis=0) for k in bond_feature_keys
                    },
                # 'dielectric_const': _simple_gaussian_rbf(
                #     np.array([SOL_NAME2DICONST[SOL_SMI2NAME[self.solvent]],] * len(mols), np.float32) / 100, r_min=0., r_max=1., num_basis=16),
            }
            sol_neighbor_list, sol_rev_bond_list = \
                get_neighbor_features(sol_features['bond_features']['bond_mask'], 5)
            sol_features['bond_features'] = jax.tree_util.tree_map(
                lambda x: get_sparse_features(x, sol_neighbor_list), sol_features['bond_features'],)
            sol_features['bond_features']['neighbor_list'] = sol_neighbor_list
            sol_features['bond_features']['rev_bond_list'] = sol_rev_bond_list
        
        return mol_features, sol_features
    
    def restore_labels(self, labels: dict):
        restored_labels = {}
        restored_labels['abs'] = \
            labels['abs'] * self.scale_shift['abs'][0] + self.scale_shift['abs'][1]
        restored_labels['emi'] = \
            labels['emi'] * self.scale_shift['emi'][0] + self.scale_shift['emi'][1]
        tmp = labels['loge'] * self.scale_shift['loge'][0] + self.scale_shift['loge'][1]
        tmp = np.expm1(tmp)
        tmp = np.where(tmp < 0, np.zeros_like(tmp), tmp)
        restored_labels['loge'] = np.log10(tmp + 1e-12)
        restored_labels['plqy'] = np.clip(labels['plqy'], 0., 1.)
        return restored_labels
    
    def predict(self, mol_features, sol_features, params,):
        pred_abs = self.abs_prediction(
            params['abs'], mol_features, sol_features)
        pred_emi = self.emi_prediction(
            params['emi'], mol_features, sol_features)
        pred_loge = self.loge_prediction(
            params['loge'], mol_features, sol_features)
        pred_plqy = self.plqy_prediction(
            params['plqy'], mol_features, sol_features)
        pred_labels = {
            'abs': np.asarray(pred_abs, np.float32),
            'emi': np.asarray(pred_emi, np.float32),
            'loge': np.asarray(pred_loge, np.float32),
            'plqy': np.asarray(pred_plqy, np.float32),
        }
        pred_labels = self.restore_labels(pred_labels)
        return pred_labels

import jax.numpy as jnp
from .dataloader import _simple_gaussian_rbf
class AllLatentPredictor:

    def __init__(self, scale_shift: dict, ckpt_paths: dict,):
        self.scale_shift = scale_shift
        # self.solvent = solvent
        # self.n_mols = n_mols
        abs_predictor = LatentConcatPredictor(*load_predictor_configs(ckpt_paths['abs'], 'abs'))
        self.abs_prediction = jax.jit(abs_predictor.apply)
        emi_predictor = LatentConcatPredictor(*load_predictor_configs(ckpt_paths['emi'], 'emi'))
        self.emi_prediction = jax.jit(emi_predictor.apply)
        loge_predictor = LatentConcatPredictor(*load_predictor_configs(ckpt_paths['loge'], 'loge'))
        self.loge_prediction = jax.jit(loge_predictor.apply)
        plqy_predictor = LatentConcatPredictor(*load_predictor_configs(ckpt_paths['plqy'], 'plqy'))
        self.plqy_prediction = jax.jit(plqy_predictor.apply)
        self.solvent_features = None
        # if self.solvent is not None:
        #     self.solvent_features = self.load_solvent_features()
    
    def load_mol_features(self, smiles):
        mols = [Chem.MolFromSmiles(s) for s in smiles]
        mol_features = [encoding_graphs(m) for m in mols]
        atom_feature_keys = list(mol_features[0]['atom_features'].keys())
        bond_feature_keys = list(mol_features[0]['bond_features'].keys())
        _pad_fn = functools.partial(crop_pad_fn, max_natom = 128)
        mol_features = {
            'atom_features': {
                k: np.stack([_pad_fn(d['atom_features'][k],) for d in mol_features], axis=0) for k in atom_feature_keys
                },
            'bond_features': {
                k: np.stack([_pad_fn(d['bond_features'][k],) for d in mol_features], axis=0) for k in bond_feature_keys
                },
        }
        return mol_features

    def load_solvent_features(self, solvent_smiles):
        solvents: list[Chem.Mol] = [Chem.MolFromSmiles(s) for s in solvent_smiles]
        sol_features = [encoding_graphs(solvent) for solvent in solvents]
        _sol_pad_fn = functools.partial(crop_pad_fn, max_natom = 16)
        atom_feature_keys = list(sol_features[0]['atom_features'].keys())
        bond_feature_keys = list(sol_features[0]['bond_features'].keys())
        sol_features = {
            'atom_features': {
                k: np.stack([_sol_pad_fn(d['atom_features'][k]) for d in sol_features], axis=0) for k in atom_feature_keys
                },
            'bond_features': {
                k: np.stack([_sol_pad_fn(d['bond_features'][k]) for d in sol_features], axis=0) for k in bond_feature_keys
                },
            # 'dielectric_const': _simple_gaussian_rbf(
            #     np.array([SOL_NAME2DICONST[SOL_SMI2NAME[self.solvent]],] * self.n_mols, np.float32) / 100, r_min=0., r_max=1., num_basis=16),
        }
        sol_neighbor_list, sol_rev_bond_list = \
            get_neighbor_features(sol_features['bond_features']['bond_mask'], 5)
        sol_features['bond_features'] = jax.tree_util.tree_map(
            lambda x: get_sparse_features(x, sol_neighbor_list), sol_features['bond_features'],)
        sol_features['bond_features']['neighbor_list'] = sol_neighbor_list
        sol_features['bond_features']['rev_bond_list'] = sol_rev_bond_list
    
        return sol_features
    
    def restore_labels(self, labels: dict):
        restored_labels = {}
        restored_labels['abs'] = \
            labels['abs'] * self.scale_shift['abs'][0] + self.scale_shift['abs'][1]
        restored_labels['emi'] = \
            labels['emi'] * self.scale_shift['emi'][0] + self.scale_shift['emi'][1]
        tmp = labels['loge'] * self.scale_shift['loge'][0] + self.scale_shift['loge'][1]
        tmp = jnp.expm1(tmp)
        tmp = jnp.where(tmp < 0, jnp.zeros_like(tmp), tmp)
        restored_labels['loge'] = jnp.log10(tmp + 1e-12)
        restored_labels['plqy'] = jnp.clip(labels['plqy'], 0., 1.)
        return restored_labels
    
    def predict(self, latents, solvent_features, params):
        pred_abs = self.abs_prediction(params['abs'], latents, solvent_features)
        pred_emi = self.emi_prediction(params['emi'], latents, solvent_features)
        pred_loge = self.loge_prediction(params['loge'], latents, solvent_features)
        pred_plqy = self.plqy_prediction(params['plqy'], latents, solvent_features)
        pred_labels = {
            'abs': jnp.asarray(pred_abs, jnp.float32), 'emi': jnp.asarray(pred_emi, jnp.float32),
            'loge': jnp.asarray(pred_loge, jnp.float32), 'plqy': jnp.asarray(pred_plqy, jnp.float32),
        }
        pred_labels = self.restore_labels(pred_labels)
        return pred_labels

from ..net.predictor import UnifiedPredictor
class AllUnifiedPredictor:

    def __init__(self, scale_shift: dict, ckpt_path: dict,):
        self.scale_shift = scale_shift
        # self.solvent = solvent
        predictor = UnifiedPredictor(*load_predictor_configs(ckpt_path, 'all'))
        self.prediction = jax.jit(predictor.apply)

    def load_data(self, smiles_list: list[str], solvent_smiles_list: list[str] = None):
        mols: list[Chem.Mol] = \
            [Chem.MolFromSmiles(smiles) for smiles in smiles_list]
        mol_features = [encoding_graphs(mol) for mol in mols]
        # fingerprints = np.stack([get_fingerprint(smiles) for smiles in smiles_list], axis=0)
        # padding and stack
        atom_feature_keys = list(mol_features[0]['atom_features'].keys())
        bond_feature_keys = list(mol_features[0]['bond_features'].keys())
        _pad_fn = functools.partial(crop_pad_fn, max_natom = 128)
        mol_features = {
            'atom_features': {
                k: np.stack([_pad_fn(d['atom_features'][k],) for d in mol_features], axis=0) for k in atom_feature_keys
                },
            'bond_features': {
                k: np.stack([_pad_fn(d['bond_features'][k],) for d in mol_features], axis=0) for k in bond_feature_keys
                },
            # 'fingerprints': fingerprints,
        }
        mol_neighbor_list, mol_rev_bond_list = \
            get_neighbor_features(mol_features['bond_features']['bond_mask'], 5)
        mol_features['bond_features'] = jax.tree_util.tree_map(
            lambda x: get_sparse_features(x, mol_neighbor_list), mol_features['bond_features'],)
        mol_features['bond_features']['neighbor_list'] = mol_neighbor_list
        mol_features['bond_features']['rev_bond_list'] = mol_rev_bond_list

        sol_features = None
        if solvent_smiles_list is not None:
            solvents: list[Chem.Mol] = [Chem.MolFromSmiles(s) for s in solvent_smiles_list]
            sol_features = [encoding_graphs(solvent) for solvent in solvents]
            _sol_pad_fn = functools.partial(crop_pad_fn, max_natom = 16)
            sol_features = {
                'atom_features': {
                    k: np.stack([_sol_pad_fn(d['atom_features'][k]) for d in sol_features], axis=0) for k in atom_feature_keys
                    },
                'bond_features': {
                    k: np.stack([_sol_pad_fn(d['bond_features'][k]) for d in sol_features], axis=0) for k in bond_feature_keys
                    },
                # 'dielectric_const': _simple_gaussian_rbf(
                #     np.array([SOL_NAME2DICONST[SOL_SMI2NAME[self.solvent]],] * len(mols), np.float32) / 100, r_min=0., r_max=1., num_basis=16),
            }
            sol_neighbor_list, sol_rev_bond_list = \
                get_neighbor_features(sol_features['bond_features']['bond_mask'], 5)
            sol_features['bond_features'] = jax.tree_util.tree_map(
                lambda x: get_sparse_features(x, sol_neighbor_list), sol_features['bond_features'],)
            sol_features['bond_features']['neighbor_list'] = sol_neighbor_list
            sol_features['bond_features']['rev_bond_list'] = sol_rev_bond_list
        
        return mol_features, sol_features
    
    def restore_labels(self, labels: dict):
        # labels['emi'] = labels['abs'] + np.clip(labels['stokes'], 0, None)
        restored_labels = {}
        restored_labels['abs'] = \
            labels['abs'] * self.scale_shift['abs'][0] + self.scale_shift['abs'][1]
        restored_labels['emi'] = \
            labels['emi'] * self.scale_shift['emi'][0] + self.scale_shift['emi'][1]
        tmp = labels['loge'] * self.scale_shift['loge'][0] + self.scale_shift['loge'][1]
        tmp = np.expm1(tmp)
        tmp = np.where(tmp < 0, np.zeros_like(tmp), tmp)
        restored_labels['loge'] = np.log10(tmp + 1e-12)
        restored_labels['plqy'] = np.clip(labels['plqy'], 0., 1.)
        return restored_labels
    
    def predict(self, mol_features, sol_features, params,):
        preds: dict = self.prediction(params, mol_features, sol_features)
        preds = jax.tree_util.tree_map(lambda x: np.asarray(x, np.float32), preds)
        preds.pop('attn_weights')
        preds['loge'] = preds.pop('e')
        preds = self.restore_labels(preds)
        return preds

from ..net.predictor import UnifiedLatentConcatPredictor
class AllUnifiedLatentPredictor:

    def __init__(self, scale_shift: dict, ckpt_path: str,):
        self.scale_shift = scale_shift
        # self.solvent = solvent
        # self.n_mols = n_mols
        predictor = UnifiedLatentConcatPredictor(*load_predictor_configs(ckpt_path, 'all'))
        self.prediction = jax.jit(predictor.apply)
        self.solvent_features = None
        # if self.solvent is not None:
        #     self.solvent_features = self.load_solvent_features()

    def load_mol_features(self, smiles):
        mols = [Chem.MolFromSmiles(s) for s in smiles]
        mol_features = [encoding_graphs(m) for m in mols]
        atom_feature_keys = list(mol_features[0]['atom_features'].keys())
        bond_feature_keys = list(mol_features[0]['bond_features'].keys())
        _pad_fn = functools.partial(crop_pad_fn, max_natom = 128)
        mol_features = {
            'atom_features': {
                k: np.stack([_pad_fn(d['atom_features'][k],) for d in mol_features], axis=0) for k in atom_feature_keys
                },
            'bond_features': {
                k: np.stack([_pad_fn(d['bond_features'][k],) for d in mol_features], axis=0) for k in bond_feature_keys
                },
        }
        return mol_features

    def load_solvent_features(self, solvent_smiles):
        solvents: list[Chem.Mol] = [Chem.MolFromSmiles(s) for s in solvent_smiles]
        sol_features = [encoding_graphs(solvent) for solvent in solvents]
        _sol_pad_fn = functools.partial(crop_pad_fn, max_natom = 16)
        atom_feature_keys = list(sol_features[0]['atom_features'].keys())
        bond_feature_keys = list(sol_features[0]['bond_features'].keys())
        sol_features = {
            'atom_features': {
                k: np.stack([_sol_pad_fn(d['atom_features'][k]) for d in sol_features], axis=0) for k in atom_feature_keys
                },
            'bond_features': {
                k: np.stack([_sol_pad_fn(d['bond_features'][k]) for d in sol_features], axis=0) for k in bond_feature_keys
                },
            # 'dielectric_const': _simple_gaussian_rbf(
            #     np.array([SOL_NAME2DICONST[SOL_SMI2NAME[self.solvent]],] * self.n_mols, np.float32) / 100, r_min=0., r_max=1., num_basis=16),
        }
        sol_neighbor_list, sol_rev_bond_list = \
            get_neighbor_features(sol_features['bond_features']['bond_mask'], 5)
        sol_features['bond_features'] = jax.tree_util.tree_map(
            lambda x: get_sparse_features(x, sol_neighbor_list), sol_features['bond_features'],)
        sol_features['bond_features']['neighbor_list'] = sol_neighbor_list
        sol_features['bond_features']['rev_bond_list'] = sol_rev_bond_list
    
        return sol_features
    
    def restore_labels(self, labels: dict):
        # labels['emi'] = labels['abs'] + jnp.clip(labels['stokes'], min = 0, max = None)
        restored_labels = {}
        restored_labels['abs'] = \
            labels['abs'] * self.scale_shift['abs'][0] + self.scale_shift['abs'][1]
        restored_labels['emi'] = \
            labels['emi'] * self.scale_shift['emi'][0] + self.scale_shift['emi'][1]
        tmp = labels['loge'] * self.scale_shift['loge'][0] + self.scale_shift['loge'][1]
        tmp = jnp.expm1(tmp)
        tmp = jnp.where(tmp < 0, jnp.zeros_like(tmp), tmp)
        restored_labels['loge'] = jnp.log10(tmp + 1e-12)
        restored_labels['plqy'] = jnp.clip(labels['plqy'], 0., 1.)
        return restored_labels
    
    def predict(self, latents, solvent_features, params):
        preds: dict = self.prediction(params, latents, solvent_features)
        preds = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), preds)
        preds['loge'] = preds.pop('e')
        preds = self.restore_labels(preds)
        return preds

from ..net.predictor import DeltaPredictor
class DeltaAbsEmiPredictor:

    def __init__(self, scale_shift: dict, ckpt_path: dict,):
        self.scale_shift = scale_shift
        predictor = DeltaPredictor(*load_predictor_configs(ckpt_path, 'all'))
        self.prediction = jax.jit(predictor.apply)

    def load_data(self, smiles_list: list[str], solvent_smiles_list: list[str] = None):
        mols: list[Chem.Mol] = \
            [Chem.MolFromSmiles(smiles) for smiles in smiles_list]
        mol_features = [encoding_graphs(mol) for mol in mols]

        # padding and stack
        atom_feature_keys = list(mol_features[0]['atom_features'].keys())
        bond_feature_keys = list(mol_features[0]['bond_features'].keys())
        _pad_fn = functools.partial(crop_pad_fn, max_natom = 128)
        mol_features = {
            'atom_features': {
                k: np.stack([_pad_fn(d['atom_features'][k],) for d in mol_features], axis=0) for k in atom_feature_keys
                },
            'bond_features': {
                k: np.stack([_pad_fn(d['bond_features'][k],) for d in mol_features], axis=0) for k in bond_feature_keys
                },
        }
        mol_neighbor_list, mol_rev_bond_list = \
            get_neighbor_features(mol_features['bond_features']['bond_mask'], 5)
        mol_features['bond_features'] = jax.tree_util.tree_map(
            lambda x: get_sparse_features(x, mol_neighbor_list), mol_features['bond_features'],)
        mol_features['bond_features']['neighbor_list'] = mol_neighbor_list
        mol_features['bond_features']['rev_bond_list'] = mol_rev_bond_list

        sol_features = None
        if solvent_smiles_list is not None:
            solvents: list[Chem.Mol] = [Chem.MolFromSmiles(s) for s in solvent_smiles_list]
            sol_features = [encoding_graphs(solvent) for solvent in solvents]
            _sol_pad_fn = functools.partial(crop_pad_fn, max_natom = 16)
            sol_features = {
                'atom_features': {
                    k: np.stack([_sol_pad_fn(d['atom_features'][k]) for d in sol_features], axis=0) for k in atom_feature_keys
                    },
                'bond_features': {
                    k: np.stack([_sol_pad_fn(d['bond_features'][k]) for d in sol_features], axis=0) for k in bond_feature_keys
                    },
            }
            sol_neighbor_list, sol_rev_bond_list = \
                get_neighbor_features(sol_features['bond_features']['bond_mask'], 5)
            sol_features['bond_features'] = jax.tree_util.tree_map(
                lambda x: get_sparse_features(x, sol_neighbor_list), sol_features['bond_features'],)
            sol_features['bond_features']['neighbor_list'] = sol_neighbor_list
            sol_features['bond_features']['rev_bond_list'] = sol_rev_bond_list
        
        return mol_features, sol_features
    
    def restore_labels(self, labels: dict):

        restored_labels = {}
        restored_labels['abs'] = \
            labels['abs'] * self.scale_shift['abs'][0] + self.scale_shift['abs'][1]
        restored_labels['emi'] = \
            labels['emi'] * self.scale_shift['emi'][0] + self.scale_shift['emi'][1]
        
        return restored_labels
    
    def scale_shift_fn(self, k, v):
        assert k in ['abs', 'emi']
        return (v - self.scale_shift[k][1]) / self.scale_shift[k][0]
    
    def predict(self, mol_features, sol_features, params, calcs):
        # calcs: {'abs', 'emi',}
        calcs = {k: self.scale_shift_fn(k, v) for k, v in calcs.items()}
        preds: dict = self.prediction(params, mol_features, sol_features)
        preds = jax.tree_util.tree_map(lambda x: np.asarray(x, np.float32), preds)
        preds['abs'] = preds['abs_scale_shift'][:, 0] * calcs['abs'] + preds['abs_scale_shift'][:, 1]
        preds['emi'] = preds['emi_scale_shift'][:, 0] * calcs['emi'] + preds['emi_scale_shift'][:, 1]
        preds = self.restore_labels(preds)
        return preds