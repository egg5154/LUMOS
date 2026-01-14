import pyscf
from pyscf import lib
from gpu4pyscf.dft import rks, uks # type: ignore
import gpu4pyscf.tdscf.ris as ris # type: ignore
import pickle as pkl
import subprocess
import os
import datetime
import cupy as cp

SCRIPT_PATH = os.path.dirname(os.path.abspath(__file__))

import json
with open(os.path.join(SCRIPT_PATH, 'sol_name2smiles.json'), 'r') as f:
    SOL_NAME2SMI = json.load(f)
SOL_SMI2NAME = {v: k for k, v in SOL_NAME2SMI.items()}
with open(os.path.join(SCRIPT_PATH, 'sol_name2diconst.json'), 'r') as f:
    SOL_NAME2DICONST = json.load(f)

from pyscf.geomopt.geometric_solver import optimize
from pyscf import gto
import numpy as np
def xtb_opt():
    '''Run xtb optimization'''
    
    with open(f'./rdkit.xyz', 'r') as f:
        xyz_file = f.read()
        chrg = int(xyz_file.split('\n')[1].split(';')[0].split(':')[1].strip())
        solvent_smiles = xyz_file.split('\n')[1].split(';')[1].split(':')[1].strip()
    
    sol = SOL_SMI2NAME[solvent_smiles]
    cmd = f'xtb --gfnff --opt normal -c {chrg} rdkit.xyz && mv xtbopt.xyz xtbopt_gfnff.xyz && \
        xtb --gfn2 --alpb {sol} --opt tight -c {chrg} xtbopt_gfnff.xyz'
    os.system(cmd)
    return chrg, sol

def ris_calc(chrg, sol):
    with open(f'./xtbopt.xyz', 'r') as f:
        xyz_file = f.read()
        coordinates = "\n".join(xyz_file.split('\n')[2:])
    mol = pyscf.M(atom=coordinates, basis='def2-svp', verbose=4, charge=chrg)
    mol.charge = chrg
    # implicit sol
    mf = rks.RKS(mol, xc='pbe0').density_fit().PCM()
    mf.with_solvent.method = 'IEF-PCM' # C-PCM, SS(V)PE, COSMO
    mf.with_solvent.eps = SOL_NAME2DICONST[sol] # 78.3553 # for water
    # save chk
    mf.chkfile = 'pyscf.chk'

    e_dft = mf.kernel()
    print(f"total energy = {e_dft}")

    ''' TDDFT-ris'''
    td = ris.TDDFT(mf=mf.to_gpu(), nstates=5, spectra=True)
    td.kernel()
    # for ris
    energies = td.energies
    oscillator_strength = td.oscillator_strength
    rotatory_strength = td.rotatory_strength
    td_data = {
        'energies': cp.asnumpy(energies),
        'oscillator_strength': cp.asnumpy(oscillator_strength),
        'x': cp.asnumpy(td.X),
        'y': cp.asnumpy(td.Y),
    }
    lib.chkfile.dump(mf.chkfile, 'td_data', td_data)
    lib.chkfile.dump(mf.chkfile, 'eps', SOL_NAME2DICONST[sol])
    lib.chkfile.dump(mf.chkfile, 'charge', chrg)

    print("TDDFT-ris ex energies:", "|".join([f"{e:.3f}" for e in energies]))
    print("TDDFT-ris ex wavelength:", "|".join([f"{(1240 / e):.1f}" for e in energies]))
    print("TDDFT-ris oscillator strength:", "|".join([f"{e:.3e}" for e in oscillator_strength]))

if __name__ == '__main__':

    t0 = datetime.datetime.now()
    try:
        chrg, sol = xtb_opt()
        ris_calc(chrg, sol)
        with open(f'success.txt', 'w') as f:
            f.write('1')
    except Exception as e:
        print("Error occurred:", e)
        raise e
    t1 = datetime.datetime.now()
    print("time used:", t1-t0)