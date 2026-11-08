"""Canonicalize the TDC ADMET SMILES and cache every feature block, once per unique molecule.

    uv run python data_prep.py            # prepare + all feature blocks
    uv run python data_prep.py --blocks geom --datasets caco2_wang    # only those molecules
    uv run python data_prep.py status

Interruptible: each chunk of CHUNK molecules is saved atomically and skipped on rerun.
Chunks live in a folder keyed by a hash of the molecule list, so stale chunks are never reused.
A block may be cached for a subset of the molecules: every block file always has one row per
molecule, and <block>.mask.npy records which of those rows are real. load_features refuses to
serve a row the mask says was never computed, so a partial block can never pass as NaN.
Nothing is ever deleted. Benchmark rows keep their original order; SMILES RDKit can't parse
get mol_id -1 and NaN features.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from multiprocessing import Pool
from rdkit import Chem, RDLogger
from rdkit.Avalon import pyAvalonTools
from rdkit.Chem import (AllChem, Descriptors, Descriptors3D, rdFingerprintGenerator,
                        rdMolDescriptors, rdReducedGraphs)

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent
TDC = ROOT / "data" / "tdc" / "admet_group"
OUT = Path(os.environ.get("ADMET_DATA", ROOT / "data" / "processed"))
CHUNK = 2000


def canonical(smiles):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return Chem.MolToSmiles(m) if m is not None and m.GetNumAtoms() else None


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def save_npy(path, arr):
    def write(tmp):
        with open(tmp, "wb") as fh:
            np.save(fh, arr)
    atomic_write(path, write)


def features_key(smiles, chunk=CHUNK):
    return hashlib.sha256(("\n".join(smiles) + f"\n{chunk}").encode()).hexdigest()[:12]


def step_prepare():
    """rows/<dataset>.csv (train_val then test, original order) and molecules.csv."""
    marker = OUT / "prepare.json"
    if marker.exists():
        return pd.read_csv(OUT / "molecules.csv")
    tables = {}
    for d in sorted(p.name for p in TDC.iterdir() if p.is_dir()):
        df = pd.concat([pd.read_csv(TDC / d / f"{s}.csv").assign(split=s) for s in ("train_val", "test")],
                       ignore_index=True)
        df["smiles"] = df["Drug"].map(canonical)
        tables[d] = df
    unique = sorted({s for df in tables.values() for s in df["smiles"].dropna()})
    ids = {s: i for i, s in enumerate(unique)}
    for d, df in tables.items():
        df["mol_id"] = [ids.get(s, -1) for s in df["smiles"]]
        atomic_write(OUT / "rows" / f"{d}.csv", lambda tmp: df.to_csv(tmp, index=False))
    mols = pd.DataFrame({"mol_id": range(len(unique)), "smiles": unique})
    atomic_write(OUT / "molecules.csv", lambda tmp: mols.to_csv(tmp, index=False))
    atomic_write(marker, lambda tmp: tmp.write_text(json.dumps({"features_key": features_key(unique)})))
    print(f"{sum(map(len, tables.values()))} rows -> {len(unique)} unique molecules")
    return mols


# ---------------------------------------------------------------- feature blocks

MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
# Same generator with configuration switched on. ECFP, Avalon and ErG are all stereo-blind:
# enantiomers, diastereomers and cis/trans isomers get byte-identical vectors. This is the
# only block that can see configuration at all.
MORGAN_CHIRAL = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024,
                                                          includeChirality=True)
# NOTE: a block's cache key is (name, molecule-list hash) and does NOT cover its definition.
# Changing how an existing block is computed will silently reuse the stale file -- give the
# new definition a new name instead.
DESC_NAMES = [n for n, _ in Descriptors._descList]


def _per_mol(fn, dim):
    def block(smiles):
        out = np.full((len(smiles), dim), np.nan, dtype=np.float32)
        for i, s in enumerate(smiles):
            out[i] = fn(Chem.MolFromSmiles(s))
        return out
    return block


def _avalon(m):
    v = np.zeros(1024, np.float32)
    for k, c in pyAvalonTools.GetAvalonCountFP(m, nBits=1024).GetNonzeroElements().items():
        v[k] = c
    return v


def _descriptors(m):
    v = np.array([Descriptors.CalcMolDescriptors(m, missingVal=np.nan)[n] for n in DESC_NAMES], np.float64)
    v[~np.isfinite(v) | (np.abs(v) > 1e30)] = np.nan   # would overflow float32
    return v.astype(np.float32)


# --- 3D: one ETKDGv3 conformer per molecule, then shape-dependent descriptors.
# Arm A is entirely 2D, so these encode geometry it cannot express. GETAWAY is left
# out: it costs 2.3 s/molecule against 0.3 ms for the rest.
SHAPE = ["Asphericity", "Eccentricity", "InertialShapeFactor", "NPR1", "NPR2",
         "PMI1", "PMI2", "PMI3", "RadiusOfGyration", "SpherocityIndex"]
DESC3D_DIM = 80 + 210 + 224 + 114 + len(SHAPE)


def _desc3d_one(smiles):
    """638 conformer-dependent descriptors, or None if no conformer can be made.

    Never raises: an exception here would have to pickle back to the parent process,
    and RDKit's Boost.Python errors cannot.
    """
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        m = Chem.AddHs(m)
        ps = AllChem.ETKDGv3()
        ps.randomSeed = 0xf00d                          # one deterministic conformer
        if AllChem.EmbedMolecule(m, ps) != 0:
            return None
        AllChem.MMFFOptimizeMolecule(m, maxIters=200)   # no-op without MMFF params
        return (list(rdMolDescriptors.CalcAUTOCORR3D(m)) + list(rdMolDescriptors.CalcRDF(m))
                + list(rdMolDescriptors.CalcMORSE(m)) + list(rdMolDescriptors.CalcWHIM(m))
                + [getattr(Descriptors3D, n)(m) for n in SHAPE])
    except Exception:
        return None


def _desc3d(smiles):
    out = np.full((len(smiles), DESC3D_DIM), np.nan, dtype=np.float32)
    with Pool() as pool:
        for i, v in enumerate(pool.imap(_desc3d_one, smiles, chunksize=16)):
            if v is not None:
                a = np.array(v, np.float64)
                a[~np.isfinite(a) | (np.abs(a) > 1e30)] = np.nan
                out[i] = a
    return out


# --- Conformer ensemble + semi-empirical QM, both from one embedding pass.
# A cheap single-conformer embed gates the expensive ensemble: 0.49% of molecules
# cannot be embedded at all, and failing fast costs 10 attempts instead of 200.
ENS_SHAPE = ["Asphericity", "Eccentricity", "InertialShapeFactor", "NPR1", "NPR2",
             "PMI1", "PMI2", "PMI3", "RadiusOfGyration", "SpherocityIndex"]
CONF3D_DIM = 2 * (len(ENS_SHAPE) + 1) + 2      # Boltzmann mean + spread, then energy range, n_conf
ELEC_DIM = 12
RT_KCAL = 0.5924                                # kT at 298 K, MMFF energies are kcal/mol
BOHR = 0.52917721092


def _ensemble(smiles):
    """(mol with optimised conformers, energies) or None if it cannot be embedded."""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    m = Chem.AddHs(m)
    gate = Chem.Mol(m)
    ps = AllChem.ETKDGv3(); ps.randomSeed = 0xf00d
    if AllChem.EmbedMolecule(gate, ps) != 0:     # cheap: gives up after ~10 attempts
        return None
    n = int(min(1 + 5 * rdMolDescriptors.CalcNumRotatableBonds(m), 20))
    ps = AllChem.ETKDGv3(); ps.randomSeed = 0xf00d; ps.pruneRmsThresh = 0.5
    ps.maxIterations = 40
    if not len(AllChem.EmbedMultipleConfs(m, numConfs=n, params=ps)):
        m = gate                                  # fall back to the one conformer we have
        AllChem.MMFFOptimizeMolecule(m, maxIters=400)
        return m, np.zeros(1)
    res = AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=400)
    return m, np.array([e for _, e in res], dtype=np.float64)


def _shape_part(m, energies):
    if True:
        w = np.exp(-(energies - energies.min()) / RT_KCAL)
        w = w / w.sum()
        per_conf = []
        for c in m.GetConformers():
            vals = [getattr(Descriptors3D, nm)(m, confId=c.GetId()) for nm in ENS_SHAPE]
            per_conf.append(vals + [rdMolDescriptors.CalcPBF(m, confId=c.GetId())])
        P = np.array(per_conf, dtype=np.float64)          # (n_conf, 11)
        mean = (P * w[:, None]).sum(0)
        spread = np.sqrt((w[:, None] * (P - mean) ** 2).sum(0))
        return list(mean) + list(spread) + [float(np.ptp(energies)), float(len(P))]


def _elec_part(m, energies):
    if True:
        from tblite.interface import Calculator
        best = int(np.argmin(energies)) if len(energies) > 1 else 0
        conf = list(m.GetConformers())[best]
        nums = np.array([a.GetAtomicNum() for a in m.GetAtoms()])
        calc = Calculator("GFN2-xTB", nums, conf.GetPositions() / BOHR,
                          charge=float(Chem.GetFormalCharge(m)))
        calc.set("verbosity", 0)
        r = calc.singlepoint()
        occ = np.asarray(r.get("orbital-occupations"))
        eps = np.asarray(r.get("orbital-energies"))
        homo = eps[occ > 1e-6].max() if (occ > 1e-6).any() else np.nan
        lumo = eps[occ <= 1e-6].min() if (occ <= 1e-6).any() else np.nan
        q = np.asarray(r.get("charges"))
        bo = np.asarray(r.get("bond-orders"))
        return [homo, lumo, lumo - homo,
                float(np.linalg.norm(np.asarray(r.get("dipole")))),
                q.min(), q.max(), np.abs(q).mean(), q.std(),
                bo.max(), bo[bo > 0.05].mean() if (bo > 0.05).any() else np.nan,
                float(r.get("energy")) / len(nums), float(len(nums))]


GEOM_SLOW = 30.0        # report any molecule this far into the tail, so a stall has a name


# --- Crude COSMO-RS surrogate. COSMO-RS predicts partitioning by integrating statistical
# thermodynamics over a "sigma-profile": the distribution of screening charge density across
# the molecular surface. We substitute GFN2-xTB Mulliken charges for DFT screening charges and
# per-atom SASA for surface segments, and hand the GBM the profile instead of the integral --
# the trees can learn the integration, they cannot do the quantum chemistry. Keeping the
# profile also restores the per-atom locality that min/max/mean/sd aggregation destroys.
SIGMA_NBIN = 24
SIGMA_EDGES = np.linspace(-0.45, 0.45, SIGMA_NBIN + 1)
SIGMA_DIM = SIGMA_NBIN + 2                      # profile + total SASA + xTB transfer logP
HARTREE_KCAL = 627.5095
RT_LN10 = 2.303 * RT_KCAL


def _sigma_one(smiles):
    """24-bin sigma-profile, total SASA and an ALPB water->octanol transfer logP."""
    try:
        from rdkit.Chem import rdFreeSASA
        from tblite.interface import Calculator
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        m = Chem.AddHs(m)
        ps = AllChem.ETKDGv3(); ps.randomSeed = 0xf00d
        if AllChem.EmbedMolecule(m, ps) != 0:
            return None
        AllChem.MMFFOptimizeMolecule(m, maxIters=400)
        nums = np.array([a.GetAtomicNum() for a in m.GetAtoms()])
        pos = m.GetConformer().GetPositions() / BOHR
        charge = float(Chem.GetFormalCharge(m))

        def run(solvent):
            c = Calculator("GFN2-xTB", nums, pos, charge=charge)
            c.set("verbosity", 0)
            if solvent:
                c.add("alpb-solvation", solvent)
            return c.singlepoint()

        gas = run(None)
        e0 = float(gas.get("energy"))
        logp = ((float(run("water").get("energy")) - e0)
                - (float(run("octanol").get("energy")) - e0)) * HARTREE_KCAL / RT_LN10
        q = np.asarray(gas.get("charges"))
        rdFreeSASA.CalcSASA(m, rdFreeSASA.classifyAtoms(m))
        sasa = np.array([a.GetDoubleProp("SASA") for a in m.GetAtoms()])
        prof, _ = np.histogram(np.clip(q, SIGMA_EDGES[0], SIGMA_EDGES[-1]),
                               bins=SIGMA_EDGES, weights=sasa)
        return list(prof) + [float(sasa.sum()), float(logp)]
    except Exception:
        return None


def _geom_one(smiles):
    """24 conformer-ensemble + 12 GFN2-xTB columns from a single embedding pass."""
    t = time.time()
    try:
        out = _ensemble(smiles)
        v = None if out is None else _shape_part(*out) + _elec_part(*out)
    except Exception:
        v = None
    dt = time.time() - t
    if dt > GEOM_SLOW:
        print(f"  slow geom {dt:7.0f}s  {smiles}", file=sys.stderr, flush=True)
    return v


SIGMA_BW_SLOW = 60.0    # the ensemble sweep is ~10x the single-conformer block; name the tail


def _sigma_bw_one(smiles):
    """Ensemble-weighted twin of _sigma_one, same 26 columns.

    _sigma_one does its three xTB single points on one ETKDG conformer, so the profile and
    the transfer term describe whichever geometry the embedder happened to return. Here the
    whole MMFF ensemble is swept in all three phases.

    The transfer term is an ensemble free-energy difference, G = -RT ln sum_i exp(-E_i/RT)
    evaluated separately in water and octanol, rather than a weighted mean of per-conformer
    differences. That is the point of doing this at all: the conformer population itself
    shifts between the phases -- a molecule can fold to bury a polar group in octanol and
    open up in water -- and only a per-phase partition function carries that. The profile
    and SASA are Boltzmann averages over the gas-phase energies, those being gas-phase
    quantities in this surrogate.
    """
    t = time.time()
    try:
        from rdkit.Chem import rdFreeSASA
        from tblite.interface import Calculator
        out = _ensemble(smiles)
        if out is None:
            return None
        m, _ = out
        nums = np.array([a.GetAtomicNum() for a in m.GetAtoms()])
        charge = float(Chem.GetFormalCharge(m))
        radii = rdFreeSASA.classifyAtoms(m)

        def sp(pos, solvent):
            c = Calculator("GFN2-xTB", nums, pos, charge=charge)
            c.set("verbosity", 0)
            if solvent:
                c.add("alpb-solvation", solvent)
            return c.singlepoint()

        e_gas, e_wat, e_oct, charges, sasas = [], [], [], [], []
        for conf in m.GetConformers():
            pos = conf.GetPositions() / BOHR
            gas = sp(pos, None)
            e_gas.append(float(gas.get("energy")))
            e_wat.append(float(sp(pos, "water").get("energy")))
            e_oct.append(float(sp(pos, "octanol").get("energy")))
            charges.append(np.asarray(gas.get("charges")))
            rdFreeSASA.CalcSASA(m, radii, confIdx=conf.GetId())
            sasas.append(np.array([a.GetDoubleProp("SASA") for a in m.GetAtoms()]))

        rt = RT_KCAL / HARTREE_KCAL                       # RT in hartree

        def gfree(e):
            e = np.asarray(e, dtype=np.float64)
            lo = e.min()                                  # shift out, or exp underflows
            return lo - rt * np.log(np.exp(-(e - lo) / rt).sum())

        logp = (gfree(e_wat) - gfree(e_oct)) * HARTREE_KCAL / RT_LN10
        w = np.exp(-(np.asarray(e_gas) - min(e_gas)) / rt)
        w = w / w.sum()
        prof, total = np.zeros(SIGMA_NBIN), 0.0
        for wi, q, sa in zip(w, charges, sasas):
            h, _ = np.histogram(np.clip(q, SIGMA_EDGES[0], SIGMA_EDGES[-1]),
                                bins=SIGMA_EDGES, weights=sa)
            prof += wi * h
            total += wi * sa.sum()
        return list(prof) + [float(total), float(logp)]
    except Exception:
        return None
    finally:
        dt = time.time() - t
        if dt > SIGMA_BW_SLOW:
            print(f"  slow sigma_bw {dt:7.0f}s  {smiles}", file=sys.stderr, flush=True)


def _pooled(fn, dim):
    def block(smiles):
        out = np.full((len(smiles), dim), np.nan, dtype=np.float32)
        with Pool() as pool:
            for i, v in enumerate(pool.imap(fn, smiles, chunksize=8)):
                if v is not None:
                    a = np.array(v, np.float64)
                    a[~np.isfinite(a) | (np.abs(a) > 1e30)] = np.nan
                    out[i] = a
        return out
    return block


def _chemeleon(smiles):
    import embed_chemeleon
    return embed_chemeleon.embed(smiles)


def _molformer(smiles):
    import embed_molformer
    return embed_molformer.embed(smiles)


# name -> (function on a list of canonical SMILES, dimension)
BLOCKS = {
    "ecfp": (_per_mol(MORGAN.GetCountFingerprintAsNumPy, 1024), 1024),
    "ecfp_chiral": (_per_mol(MORGAN_CHIRAL.GetCountFingerprintAsNumPy, 1024), 1024),
    "avalon": (_per_mol(_avalon, 1024), 1024),
    "erg": (_per_mol(rdReducedGraphs.GetErGFingerprint, 315), 315),
    "rdkit_desc": (_per_mol(_descriptors, len(DESC_NAMES)), len(DESC_NAMES)),
    "desc3d": (_desc3d, DESC3D_DIM),
    "geom": (_pooled(_geom_one, CONF3D_DIM + ELEC_DIM), CONF3D_DIM + ELEC_DIM),
    "sigma": (_pooled(_sigma_one, SIGMA_DIM), SIGMA_DIM),
    "sigma_bw": (_pooled(_sigma_bw_one, SIGMA_DIM), SIGMA_DIM),
    "chemeleon": (_chemeleon, 2048),
    "molformer": (_molformer, 768),
}


def block_path(name, key):
    return OUT / "features" / key / f"{name}.npy"


def mask_path(name, key):
    return OUT / "features" / key / f"{name}.mask.npy"


def coverage(name, key, n):
    """Which molecule rows of this block really hold computed features."""
    mp, fp = mask_path(name, key), block_path(name, key)
    if mp.exists():
        return np.load(mp)
    return np.ones(n, bool) if fp.exists() else np.zeros(n, bool)   # pre-mask blocks are complete


def dataset_mol_ids(datasets):
    """The mol_ids used by these benchmark datasets (unparseable rows dropped)."""
    ids = np.unique(np.concatenate(
        [pd.read_csv(OUT / "rows" / f"{d}.csv")["mol_id"].to_numpy() for d in datasets]))
    return ids[ids >= 0]


def step_block(name, smiles, chunk=CHUNK, idx=None):
    """Compute the block for molecule rows `idx` (all of them by default) and merge it in."""
    fn, dim = BLOCKS[name]
    key = features_key(smiles, chunk)
    final, mp = block_path(name, key), mask_path(name, key)
    have = coverage(name, key, len(smiles))
    idx = np.arange(len(smiles)) if idx is None else np.unique(np.asarray(idx, np.int64))
    todo = idx[~have[idx]]
    if not len(todo):
        return final
    # Full runs keep the original chunk names so a half-finished full run still resumes.
    tag = "chunk" if len(todo) == len(smiles) else hashlib.sha256(todo.tobytes()).hexdigest()[:8]
    cdir = final.parent / f"{name}_chunks"
    n_chunks = -(-len(todo) // chunk)
    for c in range(n_chunks):
        path = cdir / f"{tag}_{c:05d}.npy"
        if not path.exists():
            save_npy(path, fn([smiles[i] for i in todo[c * chunk:(c + 1) * chunk]]))
            print(f"  {name}: chunk {c + 1}/{n_chunks}", flush=True)
    new = np.concatenate([np.load(cdir / f"{tag}_{c:05d}.npy") for c in range(n_chunks)])
    assert new.shape == (len(todo), dim), new.shape
    full = np.load(final) if final.exists() else np.full((len(smiles), dim), np.nan, np.float32)
    full[todo] = new
    have[todo] = True
    save_npy(final, full)
    save_npy(mp, have)
    print(f"  {name}: {have.sum()}/{len(smiles)} molecules cached", flush=True)
    return final


def load_features(rows, blocks):
    """Feature matrix for benchmark rows in their given order; mol_id -1 rows get NaN."""
    key = json.loads((OUT / "prepare.json").read_text())["features_key"]
    ids = rows["mol_id"].to_numpy()
    need = np.unique(ids[ids >= 0])
    parts = []
    for b in blocks:
        if not block_path(b, key).exists():
            raise SystemExit(f"block '{b}' is not cached: run data_prep.py --blocks {b}")
        missing = int((~coverage(b, key, len(np.load(block_path(b, key), mmap_mode="r"))))[need].sum())
        if missing:
            raise SystemExit(f"block '{b}' is cached for only part of these molecules "
                             f"({missing} of {len(need)} missing): run data_prep.py --blocks {b} "
                             f"--datasets <the datasets you are training on>")
        parts.append(np.load(block_path(b, key), mmap_mode="r"))
    X = np.full((len(ids), sum(p.shape[1] for p in parts)), np.nan, np.float32)
    X[ids >= 0] = np.concatenate([p[ids[ids >= 0]] for p in parts], axis=1)
    return X


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="all", choices=["all", "status"])
    ap.add_argument("--blocks", nargs="+", default=list(BLOCKS), choices=list(BLOCKS))
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="only compute the molecules these benchmark datasets use")
    args = ap.parse_args()
    if args.command == "status":
        key = json.loads((OUT / "prepare.json").read_text())["features_key"] if (OUT / "prepare.json").exists() else None
        n = len(pd.read_csv(OUT / "molecules.csv")) if (OUT / "molecules.csv").exists() else 0
        for b in BLOCKS:
            got = int(coverage(b, key, n).sum()) if key else 0
            print(f"{b:11s} {'done' if got == n and n else f'{got}/{n}' if got else 'pending'}")
        return
    try:
        smiles = step_prepare()["smiles"].tolist()
        idx = dataset_mol_ids(args.datasets) if args.datasets else None
        if idx is not None:
            print(f"restricted to {len(idx)} molecules from {' '.join(args.datasets)}")
        for b in args.blocks:
            step_block(b, smiles, idx=idx)
            print(f"{b} done", flush=True)
    except KeyboardInterrupt:
        print("\nInterrupted. Finished chunks are saved; rerun to continue.")
        sys.exit(130)


if __name__ == "__main__":
    main()
