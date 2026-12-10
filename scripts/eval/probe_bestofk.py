"""best-of-K 构象选择可行性探针（2026-12-04，学长提议："多采 RDKit 构象，
选离 DFT 最近的"，对话拍板先测这一步的成本和收益）。

对 pairs132k 的等距抽样行：
  1) 从 SMILES 重新 ETKDG+MMFF 采 K=16 个构象；
  2) 各自 Kabsch 对齐到 DFT 坐标算 RMSD；
  3) 记录：cache 默认构象 RMSD（现状）、best-of-k 曲线（k=1,2,4,8,16）、
     best-by-MMFF 能量构象的 RMSD（推理期合法协议：不碰 DFT）；
  4) 计时 -> 外推全量 132k 预处理成本。

判读：best-of-8 若把默认 RMSD 分布的"混沌尾部"（>1.5 Å）砍掉大半，
则"选最近构象 + τ 微调"的 basin 对齐路线成立；best-by-MMFF 的 RMSD
决定推理期能兑现多少。

跑法（服务器 demol venv）：python scripts/eval/probe_bestofk.py
"""
import gzip
import json
import multiprocessing as mp
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE),
           os.path.dirname(os.path.dirname(_HERE))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

JSONL = "data/pcq/pairs132k.jsonl.gz"
CACHE = "data/pcq_cache_pairs132k"
DFTPOS = "data/pcq/pairs132k_dftpos.npz"
OUT = "data/pcq/bestofk_probe.npz"
N_ROWS = 2000          # 等距抽样行数
K = 16                 # 每分子采样构象数（曲线取 1/2/4/8/16 前缀最小值）
SEED = 2026

# jsonl/cache 的原子序 ≠ SMILES 序（cache 按元素分组：C 在前 N/O 殿后），
# 必须 VF2 图同构求映射，否则 fresh 构象与 DFT 坐标对不上（初版全表
# RMSD~3 Å 的假象就是这么来的，z 序 20/20 不匹配抓获）。
_BT = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
       3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC}


def build_cache_mol(z_list, bond_pairs, bond_class):
    """按 cache 原子序重建分子（键型来自 cache bond_class）。"""
    rw = Chem.RWMol()
    for z in z_list:
        rw.AddAtom(Chem.Atom(int(z)))
    for (i, j), bc in zip(bond_pairs, bond_class):
        rw.AddBond(int(i), int(j), _BT[int(bc)])
    m = rw.GetMol()
    m.UpdatePropertyCache(False)
    Chem.FastFindRings(m)
    return m


def kabsch_rmsd(mobile: np.ndarray, ref: np.ndarray) -> float:
    cm, cr = mobile.mean(0), ref.mean(0)
    h = (mobile - cm).T @ (ref - cr)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    aligned = (mobile - cm) @ rot + cr
    return float(np.sqrt(((aligned - ref) ** 2).sum(-1).mean()))


def one(task):
    row, smi, z_ref, bond_pairs, bond_class, pos_ref, pos_dft = task
    t0 = time.time()
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    z_mol = [a.GetAtomicNum() for a in mol.GetAtoms()]
    if sorted(z_mol) != sorted(int(z) for z in z_ref):
        return ("z-mismatch", row)
    # VF2：cache 序 -> mol 序 原子映射
    mol_c = build_cache_mol(z_ref, bond_pairs, bond_class)
    match = mol_c.GetSubstructMatch(mol, useChirality=False)
    if not match or len(match) != len(z_ref):
        return ("map-fail", row)
    match = np.asarray(match, dtype=np.int64)   # jsonl j -> mol match[j]
    # ETKDG 采 K 个 + 轻 MMFF
    params = AllChem.ETKDGv3()
    params.randomSeed = SEED + row
    ids = AllChem.EmbedMultipleConfs(mol, numConfs=K, params=params)
    if len(ids) == 0:
        return None
    rmsds, energies = [], []
    for cid in ids:
        try:
            mp_ = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
            ff = AllChem.MMFFGetMoleculeForceField(mol, mp_, confId=int(cid))
            ff.Minimize(maxIts=200)
            energies.append(ff.CalcEnergy())
        except Exception:
            energies.append(np.nan)
        conf = mol.GetConformer(int(cid))
        xyz_mol = conf.GetPositions()
        xyz = xyz_mol[match]              # 换到 cache 原子序再比 DFT
        rmsds.append(kabsch_rmsd(xyz, pos_dft))
    # cache 默认构象（现状协议）对 DFT 的 RMSD
    rmsd_default = kabsch_rmsd(pos_ref, pos_dft)
    rmsds = np.asarray(rmsds)
    energies = np.asarray(energies)
    best_mmff = int(np.nanargmin(energies)) if np.isfinite(energies).any() else 0
    return (row, rmsd_default, rmsds, float(rmsds[best_mmff]),
            len(ids), time.time() - t0)


def main() -> None:
    from demol.qm9 import QM9Dataset
    ds = QM9Dataset(CACHE, (0,))
    side = np.load(DFTPOS)
    dft_pos = side["pos_dft"].astype(np.float64)
    dft_off = np.concatenate([[0], np.cumsum(side["n_atoms"])]).astype(np.int64)

    # 单遍流式读取，只解析被抽中的行（132k 行全解析要几分钟+GB 内存）
    n_all = 132141   # pairs132k 行数（plan_stats 已知）
    step = max(1, n_all // N_ROWS)
    pick = set(range(0, n_all, step))
    rows_meta = {}
    with gzip.open(JSONL, "rt") as f:
        for i, line in enumerate(f):
            if i in rows_meta or i not in pick:
                continue
            d = json.loads(line)
            rows_meta[i] = (d["labels"]["object"]["SMILES"],
                            d["node_class"],
                            np.asarray(d["position"], dtype=np.float64))
    pick = sorted(rows_meta)
    print(f"[data] rows={n_all} pick={len(pick)} step={step}", flush=True)

    tasks = []
    for row in pick:
        smi, z_ref, pos_ref = rows_meta[row]
        b0, b1 = (int(ds.arrays["bond_offsets"][row]),
                  int(ds.arrays["bond_offsets"][row + 1]))
        bond_pairs = np.asarray(ds.arrays["bond_pairs"][b0:b1])
        bond_class = np.asarray(ds.arrays["bond_class"][b0:b1])
        pos_d = dft_pos[dft_off[row]:dft_off[row + 1]]
        tasks.append((row, smi, z_ref, bond_pairs, bond_class, pos_ref, pos_d))

    t0 = time.time()
    results = []
    with mp.Pool(min(32, os.cpu_count() or 8)) as pool:
        for i, r in enumerate(pool.imap_unordered(one, tasks, chunksize=8)):
            results.append(r)
            if (i + 1) % 200 == 0:
                dt = time.time() - t0
                print(f"[scan] {i + 1}/{len(tasks)} "
                      f"{dt / (i + 1) * 1000:.0f} ms/mol "
                      f"eta {(dt / (i + 1) * (len(tasks) - i - 1)) / 60:.1f} min",
                      flush=True)

    ok = [r for r in results
          if r is not None and not isinstance(r[0], str)]
    n_bad = len(results) - len(ok)
    n_mismatch = sum(1 for r in results
                     if r is not None and r[0] == "z-mismatch")
    print(f"[done] ok={len(ok)} bad={n_bad} (z-mismatch={n_mismatch})",
          flush=True)

    rows = np.array([r[0] for r in ok])
    rmsd_default = np.array([r[1] for r in ok])
    rmsd_all = np.stack([np.pad(r[2], (0, K), constant_values=np.nan)[:K]
                         for r in ok])
    rmsd_mmff = np.array([r[3] for r in ok])
    times = np.array([r[5] for r in ok])
    np.savez(OUT, rows=rows, rmsd_default=rmsd_default, rmsd_all=rmsd_all,
             rmsd_mmff=rmsd_mmff, times=times)

    ks = [1, 2, 4, 8, 16]
    print("[result] RMSD to DFT (A): mean/median/frac>1.5A", flush=True)
    print(f"  default(cache): {rmsd_default.mean():.3f} / "
          f"{np.median(rmsd_default):.3f} / {(rmsd_default > 1.5).mean():.3f}",
          flush=True)
    for k in ks:
        m = np.nanmin(rmsd_all[:, :k], axis=1)
        print(f"  best-of-{k:<2d}:      {m.mean():.3f} / {np.median(m):.3f} / "
              f"{(m > 1.5).mean():.3f}", flush=True)
    print(f"  best-by-MMFF:   {rmsd_mmff.mean():.3f} / "
          f"{np.median(rmsd_mmff):.3f} / {(rmsd_mmff > 1.5).mean():.3f}",
          flush=True)
    mt = times.mean()
    print(f"[time] {mt * 1000:.0f} ms/mol/core -> 132k x K={K}: "
          f"~{132141 * mt / 3600:.1f} core-hours "
          f"(32 cores ~{132141 * mt / 32 / 60:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
