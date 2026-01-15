import os
import jax
import subprocess
import multiprocessing
from tqdm import tqdm
import numpy as np
import pandas as pd
import pickle as pkl
import json
import pyscf
from pyscf import lib, gto
import datetime
from rdkit.rdBase import BlockLogs

import argparse
import datetime

####### replace with your own path #######
SCRIPT_PATH = os.path.dirname(os.path.abspath(__file__))
RIS_SCRIPT_PATH = os.path.join(SCRIPT_PATH, 'tddft_ris_calculation_xtb.py')
with open(os.path.join(SCRIPT_PATH, 'pyscf_python_path.json'), 'r') as f:
    PYSCF_PYTHON_PATH = json.load(f)['python_path']
with open(os.path.join(SCRIPT_PATH, 'sol_name2smiles.json'), 'r') as f:
    SOL_NAME2SMI = json.load(f)
SOL_SMI2NAME = {v: k for k, v in SOL_NAME2SMI.items()}
with open(os.path.join(SCRIPT_PATH, 'sol_name2diconst.json'), 'r') as f:
    SOL_NAME2DICONST = json.load(f)

from rdkit import Chem
from rdkit.Chem import AllChem, rdmolops

def smi2xyz(smiles, solvent, save_path):

    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = 42             
    params.useRandomCoords = True

    AllChem.EmbedMolecule(mol, params)
    AllChem.UFFOptimizeMolecule(mol, maxIters=500)
    conf = mol.GetConformer()
    num_atoms = mol.GetNumAtoms()
    lines = []
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        symbol = atom.GetSymbol()
        pos = conf.GetAtomPosition(idx)
        x, y, z = pos.x, pos.y, pos.z
        lines.append(f"{symbol:<2}       {x:>9.5f}      {y:>9.5f}      {z:>9.5f}")
    chrg = rdmolops.GetFormalCharge(mol)
    xyz_content = []
    xyz_content.append(str(num_atoms))
    xyz_content.append(f"charge:{chrg};solvent:{solvent}") # charge
    xyz_content.extend(lines)
    
    filename = os.path.join(save_path, 'rdkit.xyz')
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(xyz_content))
    ## write smiles
    with open(os.path.join(save_path, 'smiles.txt'), 'w') as f:
        f.write(smiles)
    return mol

def load_conf_from_xyz(mol: Chem.Mol, xyz_path: str):
    with open(xyz_path, 'r') as f:
        xyz_content = f.read()
        coordinates = xyz_content.strip().split('\n')[2:]
        coordinates = [l.split()[1:] for l in coordinates]
        coordinates = np.array(coordinates).astype(np.float32).tolist()
    conf = mol.GetConformer()
    for i, coords in enumerate(coordinates):
        conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(*coords))
    # mol = Chem.RemoveHs(mol)
    return mol

def processing_main(args):
    DF = pd.read_csv(args.data_path)
    NDATA = len(DF)

    def worker(trunk, gpu_id, queue):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        os.environ["OMP_NUM_THREADS"] = "8"
        err_indexes = []
        sub_df: pd.DataFrame = DF.iloc[trunk]
        for row in sub_df.itertuples():
            
            path_it = os.path.join(args.save_path, f'ris_{row.idx:05d}')
            path_it = os.path.abspath(path_it)
            if os.path.exists(os.path.join(path_it, f'success.txt')): continue
            os.makedirs(path_it, exist_ok=True)
            os.chdir(path_it)

            ## kernel
            try:
                with BlockLogs():
                    mol: Chem.Mol = smi2xyz(row.smiles, row.solvent, path_it)
                    with open(f'log.txt', 'w') as f:
                        subprocess.run(f'{PYSCF_PYTHON_PATH} {RIS_SCRIPT_PATH}',
                            shell=True, check=True, stdout=f, stderr=f)
                   
            except Exception as e:
                print(f'Error processing task {row.idx} with smiles {row.smiles}')
                err_indexes.append(row.idx)
                print(e)

        queue.put(err_indexes)
        return

    num_gpus = jax.local_device_count()
    trunks = np.array_split(np.arange(NDATA), args.n_nodes)[args.node_id]
    trunks = [
        np.array([trunks[i] for i in range(len(trunks)) if i % num_gpus == j]) for j in range(num_gpus)]
    # trunks = np.array_split(trunks, num_gpus)
    queue = multiprocessing.Queue()
    

    breakpoint()
    processes = []
    for gpu_id in range(num_gpus):
        p = multiprocessing.Process(target=worker, args=(trunks[gpu_id], gpu_id, queue))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()
    
    results = []
    for _ in range(num_gpus):
        results.extend(queue.get())

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, help='Dataframe path to load smiles')
    parser.add_argument('--save_path', type=str, help='Path to save rdkit and tddft-ris calculation results') # abspath!
    parser.add_argument('--node_id', type=int, required=True, help='The node id for current calculation')
    parser.add_argument('--n_nodes', type=int, required=True, help='Total number of nodes in the calculation')
    args = parser.parse_args()
    
    t0 = datetime.datetime.now()
    processing_main(args)
    t1 = datetime.datetime.now()
    print(f'Finished, time used {t1 - t0}, file saved in', args.save_path)
