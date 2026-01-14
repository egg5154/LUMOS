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
def ris_calc():
    with open(f'./rdkit.xyz', 'r') as f:
        xyz_file = f.read()
        chrg = int(xyz_file.split('\n')[1].split(';')[0].split(':')[1].strip())
        # sol = xyz_file.split('\n')[1].split(';')[1].split(':')[1].strip()
        # sol = SOL_SMI2NAME[sol]
        dielectric_const = float(xyz_file.split('\n')[1].split(';')[1].split(':')[1].strip())
        coordinates = "\n".join(xyz_file.split('\n')[2:])
    mol = gto.M(atom=coordinates, basis='def2-svp', verbose=4, charge=chrg, unit='angstrom')
    mol.charge = chrg
    if dielectric_const > 0.:
        mf = rks.RKS(mol, xc='pbe0').density_fit().PCM().to_gpu()
        mf.with_solvent.method = 'IEF-PCM'
        # mf.with_solvent.eps = SOL_NAME2DICONST[sol]
        mf.with_solvent.eps = dielectric_const
    else:
        mf = rks.RKS(mol, xc='pbe0').density_fit().to_gpu()

    mol_opt = optimize(mf,)
    mol_opt.unit = 'angstrom'
    with open('m_opt.xyz', 'w') as f:
        f.write(f"{mol_opt.natm}\n\n")
        for atm, c in mol_opt.atom:
            scale = 0.52917720859 # bohr to angstrom
            c = (c[0]*scale, c[1]*scale, c[2]*scale)
            f.write(f"{atm:<2}       {c[0]:>9.5f}      {c[1]:>9.5f}      {c[2]:>9.5f}\n")
    with open(f'./m_opt.xyz', 'r') as f:
        xyz_file = f.read()
        coordinates = "\n".join(xyz_file.split('\n')[2:])
    mol_opt = gto.M(atom=coordinates, basis='def2-svp', verbose=4, charge=chrg, unit='angstrom')
    mol_opt.charge = chrg

    if dielectric_const > 0.:
        mf_opt = rks.RKS(mol_opt, xc='pbe0').density_fit().PCM().to_gpu()
        mf.with_solvent.method = 'IEF-PCM'
        # mf.with_solvent.eps = SOL_NAME2DICONST[sol]
        mf.with_solvent.eps = dielectric_const
    else:
        mf_opt = rks.RKS(mol_opt, xc='pbe0').density_fit().to_gpu()
    mf_opt.chkfile = 'pyscf.chk'
    mf_opt.kernel()

    ''' TDDFT-ris'''
    td = ris.TDDFT(mf=mf_opt, nstates=10, spectra=True)
    # td = mf_opt.TDDFT(equilibrium_solvation=True, nstates=10,)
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
    lib.chkfile.dump(mf_opt.chkfile, 'td_data', td_data)
    # if sol is not None:
    #     lib.chkfile.dump(mf_opt.chkfile, 'solvent', sol)
    lib.chkfile.dump(mf_opt.chkfile, 'eps', dielectric_const)
    lib.chkfile.dump(mf_opt.chkfile, 'charge', chrg)

    print("TDDFT-ris ex energies:", "|".join([f"{e:.3f}" for e in energies]))
    print("TDDFT-ris ex wavelength:", "|".join([f"{(1240 / e):.1f}" for e in energies]))
    print("TDDFT-ris oscillator strength:", "|".join([f"{e:.3e}" for e in oscillator_strength]))

if __name__ == '__main__':

    t0 = datetime.datetime.now()
    try:
        ris_calc()
        with open(f'success.txt', 'w') as f:
            f.write('1')
    except Exception as e:
        print("Error occurred:", e)
        raise e
    t1 = datetime.datetime.now()
    print("time used:", t1-t0)