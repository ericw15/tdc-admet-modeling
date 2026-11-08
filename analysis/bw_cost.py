"""Cost of ensemble-weighted solvation against the current single-conformer version."""
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[1]   # repo root (this file lives in analysis/)
import sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, str(_ROOT))
import data_prep as D
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

mols = pd.read_csv(D.OUT / "molecules.csv")["smiles"]
print(f"molecules.csv: {len(mols)} total")
rot = np.array([rdMolDescriptors.CalcNumRotatableBonds(Chem.MolFromSmiles(s)) or 0
                for s in mols])
nconf = np.minimum(1 + 5 * rot, 20)
print(f"rotatable bonds: median {np.median(rot):.0f}  mean {rot.mean():.1f}")
print(f"conformers per molecule: mean {nconf.mean():.1f}  median {np.median(nconf):.0f}  "
      f"at the 20 cap: {(nconf >= 20).mean():.0%}\n")

idx = [int(i) for i in np.argsort(rot)[:: max(1, len(rot) // 6)][:6]]
tot_old = tot_new = 0.0
for i in idx:
    s = mols[i]
    t = time.time(); D._sigma_one(s); old = time.time() - t
    t = time.time(); ens = D._ensemble(s); emb = time.time() - t
    n = 0 if ens is None else len(list(ens[0].GetConformers()))
    t = time.time()
    if ens is not None:
        m, en = ens
        nums = np.array([a.GetAtomicNum() for a in m.GetAtoms()])
        ch = float(Chem.GetFormalCharge(m))
        from tblite.interface import Calculator
        for c in m.GetConformers():
            pos = c.GetPositions() / D.BOHR
            for solv in (None, "water", "octanol"):
                k = Calculator("GFN2-xTB", nums, pos, charge=ch)
                k.set("verbosity", 0)
                if solv:
                    k.add("alpb-solvation", solv)
                k.singlepoint()
    new = emb + time.time() - t
    tot_old += old; tot_new += new
    print(f"  rot {rot[i]:2d}  nconf {n:2d}   current {old:6.2f}s   ensemble {new:7.2f}s   "
          f"x{new/max(old,1e-9):5.1f}")
print(f"\n  sample totals: current {tot_old:.1f}s  ensemble {tot_new:.1f}s  "
      f"ratio x{tot_new/tot_old:.1f}")
per = tot_new / len(idx)
print(f"  extrapolated to {len(mols)} molecules, 8 cores: "
      f"{per*len(mols)/8/3600:.1f} h   (current block would be "
      f"{tot_old/len(idx)*len(mols)/8/3600:.2f} h)")
