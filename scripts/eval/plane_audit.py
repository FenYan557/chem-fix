#!/usr/bin/env python
"""面间角审计（"实际上的面定义"第一轮，纯数据分析，不训练）。

规则（12-07 与学长/用户拍板）：
  - 面核心 = sp2/芳香原子中由**双键/芳香键**连成的连通分量；稠环共享芳香键
    天然成一个面，联苯中间是单键自动分开。
  - 单键合并仅一处例外：一端是羰基碳（sp2 C 带 =O/=S）、另一端是 N/O
    （酰胺/酯/脲整体一个面）。其余 sp2-sp2 单键一律切开 = 面间自由度。
  - 片段原子 = 核心 + 核心的直接邻居（sp2 三角平面含取代基；酰胺面 = 经典
    6 原子面）。sp/sp3 永远不成核心。成员资格**纯拓扑**，坐标只负责测量
    （LSQ 拟合 -> 法向 + 平面度 RMS）。
  - 面间键 = 非环单键、两端分属两个不同面片段 -> theta = 两个定向法向在
    ⊥键轴平面上的有号夹角。法向定向用拓扑序号规则（片段内最低序号参照
    原子），RDKit/DFT 配对共享序号 -> 签名跨域一致。
  - 对照：同分子复算旧 quad-τ（build_surgery_plans 规则：重-重单键非环、
    两侧最低序号重原子锚），看 40° 口径在面定义下变成多少。

用法（服务器 repo 根目录）：
  python scripts/plane_audit.py --limit 2000          # smoke
  python scripts/plane_audit.py                       # 全量 132k
输出：终端汇总 + data/pcq/plane_audit.npz（per-bond/per-fragment 原始数组）。
"""
import argparse
import json
import os
import sys

import numpy as np

# features.py 字段布局（cache 自洽性靠它，改了会炸）
F_HYBRID, F_AROMATIC = 4, 5
B_TYPE, B_CONJ, B_RING = 0, 1, 2
HYBRID_SP, HYBRID_SP2, HYBRID_SP3 = 3, 4, 5
SINGLE, DOUBLE, TRIPLE, AROMATIC = 1, 2, 3, 4
Z_C, Z_N, Z_O, Z_S = 6, 7, 8, 16


def find_plane_fragments(z, atom_fields, bond_pairs, bond_fields):
    """返回 fragments: list[list[int]]（片段原子 = 核心+邻居），cores: 同序核心。"""
    n = len(z)
    hybrid = atom_fields[:, F_HYBRID]
    aromatic = atom_fields[:, F_AROMATIC] == 2
    sp2 = (hybrid == HYBRID_SP2) | aromatic

    adj = [[] for _ in range(n)]
    dbl_to_os = [False] * n          # 羰基碳判定用：是否有 =O/=S
    for k, (a, b) in enumerate(bond_pairs):
        a, b = int(a), int(b)
        adj[a].append(b)
        adj[b].append(a)
        if int(bond_fields[k, B_TYPE]) == DOUBLE:
            if z[a] == Z_C and z[b] in (Z_O, Z_S):
                dbl_to_os[a] = True
            if z[b] == Z_C and z[a] in (Z_O, Z_S):
                dbl_to_os[b] = True

    carbonyl = [bool(sp2[a]) and z[a] == Z_C and dbl_to_os[a] for a in range(n)]

    # 并查集（只在 sp2 核心之间合并）
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for k, (a, b) in enumerate(bond_pairs):
        a, b = int(a), int(b)
        if not (sp2[a] and sp2[b]):
            continue
        bt = int(bond_fields[k, B_TYPE])
        if bt in (DOUBLE, AROMATIC):
            union(a, b)
        elif bt == SINGLE:
            if (carbonyl[a] and z[b] in (Z_N, Z_O)) or \
               (carbonyl[b] and z[a] in (Z_N, Z_O)):
                union(a, b)

    comp = {}
    for a in range(n):
        if sp2[a]:
            comp.setdefault(find(a), []).append(a)

    fragments, cores = [], []
    for root, core in comp.items():
        atoms = set(core)
        for a in core:
            atoms.update(adj[a])
        atoms = sorted(atoms)
        if len(atoms) >= 3:
            fragments.append(atoms)
            cores.append(sorted(core))
    return fragments, cores, sp2, carbonyl, adj


def fit_plane(pos, atoms):
    """LSQ 平面。返回 (normal, rms_off, inplane_min_rms)。

    rms_off = 离面 RMS（褶皱度）；inplane_min_rms = 面内短轴展布
    （≈0 = 近共线，法向方向感差）。协方差除以 K 归一。
    """
    x = pos[np.asarray(atoms)]
    xc = x - x.mean(axis=0)
    cov = xc.T @ xc / len(atoms)
    w, v = np.linalg.eigh(cov)
    n = v[:, 0]
    rms = float(np.sqrt(np.mean((xc @ n) ** 2)))
    return n, rms, float(np.sqrt(max(w[1], 0.0)))


def orient_normal_tri(n, pos, atoms):
    """法向定向：片段内序号最低的不共线三元组 (a,b,c)，n 取 cross(b-a,c-a)
    正侧。纯拓扑选择 + 同批原子，两域签名必然一致（原子穿过拟合面才会翻，
    正常几何扰动不可能）。替代旧的轴向参照原子规则——后者在三原子小片段
    （酚/甲酰 [C,O,H]）上签名不稳，造成 Δθ≈180° 伪影（12-07 flip-debug
    实锤：位移 0.02 Å、θ 从 -180.0 跳到 0.0）。"""
    na_ = len(atoms)
    for i in range(na_ - 2):
        a = atoms[i]
        ra = pos[a]
        for j in range(i + 1, na_ - 1):
            b = atoms[j]
            ab = pos[b] - ra
            for k in range(j + 1, na_):
                c = atoms[k]
                t = np.cross(ab, pos[c] - ra)
                if float(np.linalg.norm(t)) > 1e-3:
                    return n if float(t @ n) > 0 else -n
    return None


def interplane_theta(pos, u, v, n_a, n_b, atoms_a, atoms_b):
    """面间有号夹角（deg）。轴 u->v（u 属低序号面），法向三元组定向。"""
    e = pos[v] - pos[u]
    Le = float(np.linalg.norm(e))
    if Le < 1e-6:
        return None
    e = e / Le
    na = orient_normal_tri(n_a, pos, atoms_a)
    nb = orient_normal_tri(n_b, pos, atoms_b)
    if na is None or nb is None:
        return None
    ma = na - (na @ e) * e
    mb = nb - (nb @ e) * e
    la, lb = np.linalg.norm(ma), np.linalg.norm(mb)
    if la < 1e-3 or lb < 1e-3:          # 法向几乎平行键轴（面不含键，病态）
        return None
    ma, mb = ma / la, mb / lb
    c = float(np.clip(ma @ mb, -1.0, 1.0))
    s = float(np.cross(ma, mb) @ e)
    return np.degrees(np.arctan2(s, c))


def quad_tau(pos, q):
    """旧定义 4 原子二面角（deg），与 torsion.py batch_torsion_cossin 同式。"""
    p0, p1, p2, p3 = (pos[q[i]] for i in range(4))
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    Lb1 = float(np.linalg.norm(b1))
    if Lb1 < 1e-6:
        return None
    b1n = b1 / Lb1
    v = b0 - (b0 @ b1n) * b1n
    w = b2 - (b2 @ b1n) * b1n
    if np.linalg.norm(v) < 0.05 or np.linalg.norm(w) < 0.05:
        return None                     # 近共线退化，旧定义在这里无定义
    x = float(v @ w)
    y = float(np.cross(b1n, v) @ w)
    return np.degrees(np.arctan2(y, x))


def wrap180(d):
    return (d + 180.0) % 360.0 - 180.0


def wrap_p180(d):
    """无向平面周期：wrap 到 (-90, 90]。平面是无向对象，旋转 180° 是同一
    个面——12-07 flip-debug 实锤：酚/甲酰三原子片段的"180° 翻转"只是
    端基 H 换了侧，重原子不动、无向面不变。"""
    return (d + 90.0) % 180.0 - 90.0


def axis_symmetric(z, adj, frag_atoms, anchor, partner):
    """片段关于键轴是否有 2 重镜像对称（WL 颜色法，片段小图够用）。

    判定：anchor 在片段内的邻居中，除掉 partner（轴的另一端），是否存在
    两个 WL 颜色相同者。苯环 ipso 的两个邻位、硝基的两个 O 会被判等 ->
    180° 翻转是同一分子；邻位不对称取代则颜色不同 -> 翻转是真实构象差。
    """
    atoms = sorted(frag_atoms)
    idx = {a: i for i, a in enumerate(atoms)}
    aset = set(atoms)
    nbrs = {a: [] for a in atoms}
    for a in atoms:
        for b in (x for x in adj[a] if x in aset):
            nbrs[a].append(b)
    colors = [(int(z[a]), a == anchor, a == partner) for a in atoms]
    for _ in range(4):                  # WL 迭代（片段 <=~20 原子，4 轮足够）
        colors = [
            (colors[idx[a]],
             tuple(sorted(colors[idx[x]] for x in nbrs[a])))
            for a in atoms
        ]
    seen = set()
    for x in nbrs[anchor]:
        if x == partner:
            continue
        c = colors[idx[x]]
        if c in seen:
            return True
        seen.add(c)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="data/pcq_cache_pairs132k")
    ap.add_argument("--dftpos", default="data/pcq/pairs132k_dftpos.npz")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="data/pcq/plane_audit.npz")
    args = ap.parse_args()

    cache = args.cache
    need = ["z", "atom_fields", "bond_pairs", "bond_fields", "pos",
            "atom_offsets", "bond_offsets"]
    arr = {k: np.load(os.path.join(cache, f"{k}.npy"), mmap_mode="r")
           for k in need}
    side = np.load(args.dftpos)
    pos_dft_all = side["pos_dft"]
    n_atoms_side = side["n_atoms"]

    atom_off, bond_off = arr["atom_offsets"], arr["bond_offsets"]
    n_rows = len(atom_off) - 1
    if len(n_atoms_side) != n_rows:
        raise SystemExit(f"行数不一致: cache {n_rows} vs dftpos {len(n_atoms_side)}")
    if args.limit:
        n_rows = min(n_rows, args.limit)

    d_off = np.concatenate([[0], np.cumsum(n_atoms_side)]).astype(np.int64)

    # 累积容器
    mol_stat = []            # (n_frag, n_ipb, n_quad)
    frag_rec = []            # (rms_rdkit, rms_dft, size, aromatic, carbonyl)
    ipb_rec = []             # (|dtheta|, folded, theta_r, theta_d)
    quad_rec = []            # |dtau|
    n_ipb_skip = n_quad_skip = n_frag_degen = n_frag_weak3 = 0

    for row in range(n_rows):
        a0, a1 = int(atom_off[row]), int(atom_off[row + 1])
        b0, b1 = int(bond_off[row]), int(bond_off[row + 1])
        z = np.asarray(arr["z"][a0:a1])
        af = np.asarray(arr["atom_fields"][a0:a1])
        bp = np.asarray(arr["bond_pairs"][b0:b1])
        bf = np.asarray(arr["bond_fields"][b0:b1])
        pos_r = np.asarray(arr["pos"][a0:a1], dtype=np.float64)
        pos_d = np.asarray(pos_dft_all[d_off[row]:d_off[row + 1]],
                           dtype=np.float64)

        frags, cores, sp2, carbonyl, adj = find_plane_fragments(z, af, bp, bf)

        # 每个面：两域拟合
        fid_of_atom = {}
        planes_r, planes_d, keep = [], [], []
        for fid, atoms in enumerate(frags):
            for a in cores[fid]:
                fid_of_atom[a] = fid
            n_r, rms_r, ip_r = fit_plane(pos_r, atoms)
            n_d, rms_d, ip_d = fit_plane(pos_d, atoms)
            # 测量质量门（两域 jointly，成员资格仍纯拓扑）：
            #   面内短轴 RMS <0.15A = 近共线（"接近直线"，法向方向感差）；
            #   离面 RMS >0.25A = 褶皱（半饱和环等，LSQ 面是坏模型）。
            quality = min(ip_r, ip_d) >= 0.15 and max(rms_r, rms_d) <= 0.25
            # 弱面门：3 原子片段形状必为 {u,v,x}（两原子是键轴端点），
            # θ 退化为端基方位角 = H 换侧噪声源，不进 θ 统计。
            weak3 = len(atoms) == 3
            if not quality:
                n_frag_degen += 1
            if weak3:
                n_frag_weak3 += 1
            keep.append(quality and not weak3)
            planes_r.append((n_r, rms_r))
            planes_d.append((n_d, rms_d))
            frag_rec.append((rms_r, rms_d, len(atoms),
                             all(bool(af[c, F_AROMATIC] == 2) for c in cores[fid]),
                             any(carbonyl[c] for c in cores[fid])))

        # 面间键：非环单键、两端 sp2、分属不同片段
        n_ipb = 0
        for k, (a, b) in enumerate(bp):
            a, b = int(a), int(b)
            if int(bf[k, B_TYPE]) != SINGLE or int(bf[k, B_RING]) == 2:
                continue
            fa, fb = fid_of_atom.get(a), fid_of_atom.get(b)
            if fa is None or fb is None or fa == fb:
                continue
            if not (keep[fa] and keep[fb]):
                n_ipb_skip += 1
                continue
            # 轴：低序号面 -> 高序号面
            if min(frags[fa]) < min(frags[fb]):
                (fa_, fb_, u, v) = (fa, fb, a, b)
            else:
                (fa_, fb_, u, v) = (fb, fa, b, a)
            th_r = interplane_theta(pos_r, u, v,
                                    planes_r[fa_][0], planes_r[fb_][0],
                                    frags[fa_], frags[fb_])
            th_d = interplane_theta(pos_d, u, v,
                                    planes_d[fa_][0], planes_d[fb_][0],
                                    frags[fa_], frags[fb_])
            if th_r is None or th_d is None:
                n_ipb_skip += 1
                continue
            dth = abs(wrap180(th_d - th_r))
            dth_p180 = abs(wrap_p180(th_d - th_r))
            # 2 重对称（任一侧）-> 翻转不可观测，按 min(d, 180-d) 折叠
            sym = (axis_symmetric(z, adj, frags[fa_], u, v)
                   or axis_symmetric(z, adj, frags[fb_], v, u))
            kind = (2 if (all(bool(af[c, F_AROMATIC] == 2) for c in cores[fa_])
                          and all(bool(af[c, F_AROMATIC] == 2)
                                  for c in cores[fb_]))
                    else 0)
            ipb_rec.append((dth, min(dth, 180.0 - dth) if sym else dth,
                            float(sym), float(kind), th_r, th_d, dth_p180))
            n_ipb += 1

        # 旧 quad-τ 对照（build_surgery_plans 规则）
        n_quad = 0
        heavy_nb = {}
        for kk, (a, b) in enumerate(bp):
            a, b = int(a), int(b)
            if z[a] > 1:
                heavy_nb.setdefault(b, []).append(a)
            if z[b] > 1:
                heavy_nb.setdefault(a, []).append(b)
        for k, (i, j) in enumerate(bp):
            i, j = int(i), int(j)
            if z[i] <= 1 or z[j] <= 1:
                continue
            if int(bf[k, B_TYPE]) != SINGLE or int(bf[k, B_RING]) == 2:
                continue
            na = sorted(x for x in heavy_nb.get(i, []) if x != j)
            nd = sorted(x for x in heavy_nb.get(j, []) if x != i)
            if not na or not nd:
                continue
            q = (na[0], i, j, nd[0])
            t_r = quad_tau(pos_r, q)
            t_d = quad_tau(pos_d, q)
            if t_r is None or t_d is None:
                n_quad_skip += 1
                continue
            quad_rec.append(abs(wrap180(t_d - t_r)))
            n_quad += 1

        mol_stat.append((len(frags), n_ipb, n_quad))
        if (row + 1) % 10000 == 0:
            print(f"[audit] {row + 1}/{n_rows}", flush=True)

    mol_stat = np.asarray(mol_stat, dtype=np.int64)
    frag_rec = np.asarray(frag_rec, dtype=np.float64).reshape(-1, 5)
    ipb_rec = np.asarray(ipb_rec, dtype=np.float64).reshape(-1, 7)
    quad_rec = np.asarray(quad_rec, dtype=np.float64)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(
        args.out,
        mol_stat=mol_stat, frag_rec=frag_rec, ipb_rec=ipb_rec,
        quad_dtau_deg=quad_rec,
    )

    def pct(x, ps=(50, 90, 95)):
        return {f"p{p}": float(np.percentile(x, p)) for p in ps} if len(x) else {}

    edges = [0, 5, 10, 20, 30, 45, 60, 90, 180.001]
    dth, dtau = ipb_rec[:, 0], quad_rec
    sym = ipb_rec[:, 2] > 0.5
    dth_p180 = ipb_rec[:, 6]
    dth_s2, dth_s1 = dth[sym], dth[~sym]
    fold_s2 = ipb_rec[sym, 1]
    hist_th = np.histogram(dth, bins=edges)[0]
    hist_p180 = np.histogram(dth_p180, bins=edges)[0]
    hist_tau = np.histogram(dtau, bins=edges)[0]

    summary = {
        "rows": int(n_rows),
        "fragments_total": int(len(frag_rec)),
        "fragments_per_mol_mean": float(mol_stat[:, 0].mean()),
        "frag_quality_dropped": int(n_frag_degen),
        "frag_weak3_dropped": int(n_frag_weak3),
        "interplane_bonds_total": int(len(ipb_rec)),
        "ipb_per_mol_mean": float(mol_stat[:, 1].mean()),
        "mols_with_ipb_frac": float((mol_stat[:, 1] > 0).mean()),
        "ipb_skipped": int(n_ipb_skip),
        "dtheta_deg_mean": float(dth.mean()) if len(dth) else None,
        "dtheta_deg": pct(dth),
        "sym2_frac": float(sym.mean()) if len(dth) else None,
        "dtheta_sym2_raw_mean": float(dth_s2.mean()) if len(dth_s2) else None,
        "dtheta_sym2_folded_mean": float(fold_s2.mean()) if len(fold_s2) else None,
        "dtheta_sym2_folded": pct(fold_s2),
        "dtheta_sym1_mean": float(dth_s1.mean()) if len(dth_s1) else None,
        "dtheta_sym1": pct(dth_s1),
        "dtheta_p180_mean": float(dth_p180.mean()) if len(dth) else None,
        "dtheta_p180": pct(dth_p180),
        "quad_total": int(len(dtau)),
        "quad_per_mol_mean": float(mol_stat[:, 2].mean()),
        "quad_skipped_collinear": int(n_quad_skip),
        "dtau_deg_mean": float(dtau.mean()) if len(dtau) else None,
        "dtau_deg": pct(dtau),
        "planarity_rms_rdkit": {"mean": float(frag_rec[:, 0].mean()),
                                **pct(frag_rec[:, 0])},
        "planarity_rms_dft": {"mean": float(frag_rec[:, 1].mean()),
                              **pct(frag_rec[:, 1])},
        "dtheta_hist_edges": edges[:-1],
        "dtheta_hist": hist_th.tolist(),
        "dtheta_p180_hist": hist_p180.tolist(),
        "dtau_hist": hist_tau.tolist(),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    out_json = args.out.replace(".npz", ".json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"[done] npz={args.out} json={out_json}", flush=True)


if __name__ == "__main__":
    main()
