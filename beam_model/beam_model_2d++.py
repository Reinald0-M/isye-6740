#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Force-controlled crush-test (2D Euler-Bernoulli FRAME) — robust + platen mode

- Filters geometry to the component that connects TOP and BOTTOM edges
- Skips designs with no load path, avoids singular K by removing floating parts
- Adds tiny diagonal regularization to Kff as a guard (capacity mode)
- FIX: Transformation T maps GLOBAL → LOCAL (u_local = T @ u_global), K_global = T.T @ K_local @ T
- More robust node masking if adjacency diagonal is not populated
- NEW: Displacement-controlled platen mode (--mode disp): prescribe top Δy and read reaction

Outputs:
  capacity mode → data/results_beam_force_2d.csv  (F_max_N etc.)
  disp mode      → data/results_beam_force_2d.csv  (F_disp_N etc.)
"""

from __future__ import annotations
import argparse, os, csv
import numpy as np
from collections import defaultdict, deque
import re

# ------------------------
# Geometry helpers
# ------------------------

def load_sample(npz_path: str, idx: int):
    D = np.load(npz_path, allow_pickle=True)
    has_positions = ("positions" in D.files) and ("adj" in D.files)
    has_maskn     = ("mask_n" in D.files)

    if has_positions:
        Pq = D["positions"][idx].astype(float)
        A  = D["adj"][idx].astype(bool)
        if has_maskn:
            mask = D["mask_n"][idx].astype(bool)
        else:
            diag_mask = np.diag(A).astype(bool) if A.ndim == 2 else None
            if diag_mask is not None and diag_mask.any():
                mask = diag_mask
            else:
                mask = np.any(A, axis=1)
    else:
        # fallback: node_feat[:, :2] are xy
        nf   = D["node_feat"][idx]
        A    = D["adj"][idx].astype(bool)
        Pq   = nf[:, :2].astype(float)
        mask = D["mask_n"][idx].astype(bool) if has_maskn else np.any(A, axis=1)

    return Pq, mask, A

def edge_list_from_adj(A: np.ndarray, mask: np.ndarray):
    edges=[]
    M=A.shape[0]
    for i in range(M):
        if not mask[i]: continue
        for j in range(i+1, M):
            if mask[j] and A[i,j]:
                edges.append((i,j))
    return edges

def build_full_cell(Pq, edges_q, tol=1e-9):
    M = Pq.shape[0]
    x,y = Pq[:,0:1], Pq[:,1:2]
    copies = [np.hstack([x,y]), np.hstack([1-x,y]), np.hstack([x,1-y]), np.hstack([1-x,1-y])]
    P4 = np.vstack(copies)
    offs=[0,M,2*M,3*M]
    E4=[(i+off, j+off) for off in offs for (i,j) in edges_q]

    def keyify(pt): return (int(round(pt[0]/tol)), int(round(pt[1]/tol)))
    key_to_new={}; unique_pts=[]; old_to_new={}
    for k,pt in enumerate(P4):
        kk=keyify(pt)
        if kk not in key_to_new:
            key_to_new[kk]=len(unique_pts); unique_pts.append(pt)
        old_to_new[k]=key_to_new[kk]

    edges_set=set()
    for a,b in E4:
        a2,b2=old_to_new[a], old_to_new[b]
        if a2!=b2: edges_set.add(tuple(sorted((a2,b2))))
    return np.array(unique_pts,float), sorted(edges_set)

def tile_full(P_unit, edges_unit, nx, ny, L_mm):
    nodes=[]; edges=[]; N=int(P_unit.shape[0])
    for iy in range(ny):
        for ix in range(nx):
            shift=np.array([ix,iy],float); off=(iy*nx+ix)*N
            nodes.append(P_unit+shift[None,:])
            edges.extend([(a+off,b+off) for (a,b) in edges_unit])
    return np.vstack(nodes)*L_mm, edges

def fit_inside_frame(P_mm, nx, ny, L_mm, d_or_b_mm, frame_mm):
    if not frame_mm or frame_mm<=0: return P_mm
    W=nx*L_mm; H=ny*L_mm; r=0.5*d_or_b_mm
    margin=float(frame_mm)+r
    sx=(W-2*margin)/W; sy=(H-2*margin)/H
    if sx<=0 or sy<=0: raise ValueError("Frame + radius too large.")
    P2=P_mm.copy()
    P2[:,0]=margin + P_mm[:,0]*sx
    P2[:,1]=margin + P_mm[:,1]*sy
    return P2

# ------------------------
# Sections
# ------------------------

class Section:
    def __init__(self, A, I, c):
        self.A=A; self.I=I; self.c=c

def make_section_circle(d_mm: float) -> Section:
    d = d_mm*1e-3
    A = 0.25*np.pi*d**2
    I = (np.pi*d**4)/64.0
    c = 0.5*d
    return Section(A,I,c)

def make_section_rectangle(b_mm: float, h_mm: float) -> Section:
    b=b_mm*1e-3; h=h_mm*1e-3
    A=b*h
    I=b*h**3/12.0
    c=0.5*h
    return Section(A,I,c)

# ------------------------
# 2D EB frame element
# ------------------------

def frame_element_stiffness(E,A,I,L,cth,sth):
    EA_L=E*A/L; EI=E*I; L2=L*L; L3=L2*L
    k_loc=np.array([
        [ EA_L,      0,           0,      -EA_L,       0,            0],
        [ 0,      12*EI/L3,   6*EI/L2,      0,   -12*EI/L3,    6*EI/L2],
        [ 0,      6*EI/L2,    4*EI/L,       0,   -6*EI/L2,     2*EI/L ],
        [-EA_L,      0,           0,       EA_L,       0,            0],
        [ 0,     -12*EI/L3,  -6*EI/L2,      0,    12*EI/L3,   -6*EI/L2],
        [ 0,      6*EI/L2,    2*EI/L,       0,   -6*EI/L2,     4*EI/L ],
    ],float)

    # Rotation that maps GLOBAL -> LOCAL (so u_local = T @ u_global)
    R=np.array([[ cth,  sth, 0.0],
                [-sth,  cth, 0.0],
                [ 0.0,  0.0, 1.0]], float)

    T=np.zeros((6,6),float); T[:3,:3]=R; T[3:,3:]=R
    k_glob=T.T@k_loc@T
    return k_glob,T,k_loc

def assemble_frame(P_mm, edges, sec: Section, E):
    xy=(P_mm*1e-3).astype(float); ndof=3*xy.shape[0]
    K=np.zeros((ndof,ndof),float); meta=[]
    for (a,b) in edges:
        xa,ya=xy[a]; xb,yb=xy[b]
        dx,dy=xb-xa,yb-ya
        L=float(np.hypot(dx,dy))
        if L<1e-12: continue
        cth,sth=dx/L,dy/L
        k_glob,T,k_loc=frame_element_stiffness(E,sec.A,sec.I,L,cth,sth)
        dofs=[3*a,3*a+1,3*a+2,3*b,3*b+1,3*b+2]
        K[np.ix_(dofs,dofs)] += k_glob
        meta.append((a,b,L,T,k_loc,sec))
    return K,meta

def recover_element_forces(meta, u_glob):
    out=[]
    for (a,b,L,T,k_loc,sec) in meta:
        dofs=[3*a,3*a+1,3*a+2,3*b,3*b+1,3*b+2]
        u_e_g=u_glob[dofs]
        u_e_l=T@u_e_g            # global -> local
        f_loc=k_loc@u_e_l        # [Na,Va,Ma,Nb,Vb,Mb]
        out.append((a,b,L,f_loc,sec))
    return out

# ------------------------
# Connectivity filtering (fix for singular K)
# ------------------------

def connected_components(n_nodes: int, edges):
    g = defaultdict(list)
    for a,b in edges:
        g[a].append(b); g[b].append(a)
    seen = [False]*n_nodes
    comps=[]
    for s in range(n_nodes):
        if seen[s]: continue
        q=deque([s]); seen[s]=True; comp=[s]
        while q:
            v=q.popleft()
            for w in g[v]:
                if not seen[w]:
                    seen[w]=True; q.append(w); comp.append(w)
        comps.append(sorted(comp))
    return comps

def filter_to_top_bottom_component(P_mm, edges):
    """Keep only the component that contains both a TOP and a BOTTOM node.
       Drop other components and isolated nodes. Return (P_new, edges_new, kept_index_map, top_new, bottom_new)."""
    n = P_mm.shape[0]
    if not edges:
        return None
    y = P_mm[:,1]; ymin,ymax = float(y.min()), float(y.max())
    tol=1e-9
    bottom = set(np.where(np.isclose(y, ymin, atol=tol))[0].tolist())
    top    = set(np.where(np.isclose(y, ymax, atol=tol))[0].tolist())
    if not top or not bottom:
        return None

    comps = connected_components(n, edges)

    best_ci = None
    for ci, comp in enumerate(comps):
        has_top = any(v in top for v in comp)
        has_bot = any(v in bottom for v in comp)
        if has_top and has_bot:
            best_ci = ci
            break
    if best_ci is None:
        return None

    keep_nodes = set(comps[best_ci])
    old_to_new = {v:i for i,v in enumerate(sorted(keep_nodes))}
    P_new = P_mm[sorted(keep_nodes)]
    edges_new=[]
    for (a,b) in edges:
        if a in keep_nodes and b in keep_nodes:
            edges_new.append((old_to_new[a], old_to_new[b]))

    y2 = P_new[:,1]; ymin2,ymax2 = float(y2.min()), float(y2.max()); tol2=1e-9
    bottom_new = np.where(np.isclose(y2, ymin2, atol=tol2))[0]
    top_new    = np.where(np.isclose(y2, ymax2, atol=tol2))[0]
    return (P_new, edges_new, old_to_new, top_new, bottom_new)

# ------------------------
# Force-controlled solve & capacity metric
# ------------------------

def solve_force_control(K, bc_fix, loads, ridge=1e-12):
    nd=K.shape[0]
    fix=np.array(sorted(bc_fix),int)
    free=np.setdiff1d(np.arange(nd),fix)
    f=np.zeros(nd,float)
    if loads.size:
        f[loads[:,0].astype(int)] = loads[:,1]
    u=np.zeros(nd,float)
    if free.size:
        Kff=K[np.ix_(free,free)].copy()
        if ridge>0:
            Kff[np.diag_indices_from(Kff)] += ridge
        rhs=f[free]
        try:
            u[free]=np.linalg.solve(Kff, rhs)
        except np.linalg.LinAlgError:
            u[free]=np.linalg.lstsq(Kff, rhs, rcond=None)[0]
    r=K@u - f
    return u, f, r

def capacity_from_unit_force(elem_forces, sigma_y, E, K_buckling):
    candidates=[]
    for i,(a,b,L,f_loc,sec) in enumerate(elem_forces):
        A,I,c=sec.A,sec.I,sec.c
        Na,Va,Ma,Nb,Vb,Mb = f_loc
        for end,N,M in (("a",Na,Ma),("b",Nb,Mb)):
            s1=N/A + M*c/I
            s2=N/A - M*c/I
            s=max(abs(s1),abs(s2))
            if s>0:
                candidates.append((sigma_y/s, i, end, "yield_fiber"))
            if N<0:
                Ncr=(np.pi**2*E*I)/((K_buckling*L)**2)
                if Ncr>0:
                    candidates.append((Ncr/abs(N), i, end, "buckling"))
    if not candidates:
        return 0.0, None, None, "no_limit", 0.0
    lam, idx, end, mode = min(candidates, key=lambda t: t[0])
    return lam, idx, end, mode, lam

# ------------------------
# Displacement-controlled solver (platen mode)
# ------------------------

def solve_with_prescribed_displacements(K, bc_fix, bc_prescribed):
    """
    Solve K u = f with Dirichlet constraints (some nonzero).
    bc_fix: set(int) dofs with u=0
    bc_prescribed: dict{dof: value} for additional prescribed displacements
    Returns (u, r) where r are reactions (K u - f) on constrained dofs.
    """
    nd = K.shape[0]
    u = np.zeros(nd, float)
    presc = dict(bc_prescribed)
    for d in bc_fix:
        presc[int(d)] = 0.0

    all_p = np.array(sorted(presc.keys()), int)
    u[all_p] = np.array([presc[d] for d in all_p], float)

    free = np.setdiff1d(np.arange(nd), all_p)
    f = np.zeros(nd, float)

    if free.size:
        Kff = K[np.ix_(free, free)]
        Kfp = K[np.ix_(free, all_p)]
        rhs = f[free] - Kfp @ u[all_p]
        try:
            u[free] = np.linalg.solve(Kff, rhs)
        except np.linalg.LinAlgError:
            u[free] = np.linalg.lstsq(Kff, rhs, rcond=None)[0]

    r = K @ u - f
    return u, r

# ------------------------
# Mass proxy
# ------------------------

def material_metrics(edges, P_mm, d_mm, t_mm):
    Lsum=0.0
    for (a,b) in edges:
        xa,ya=P_mm[a]; xb,yb=P_mm[b]
        Lsum += float(np.hypot(xb-xa, yb-ya))
    ink_area = d_mm * Lsum
    volume = ink_area * t_mm
    return Lsum, ink_area, volume

# ------------------------
# One sample
# ------------------------

def analyze_one(npz_path, idx, args):
    Pq,mask,A = load_sample(npz_path, idx)
    edges_q = edge_list_from_adj(A, mask)
    P_unit, edges_unit = build_full_cell(Pq, edges_q)
    P_mm_raw, edges0 = tile_full(P_unit, edges_unit, args.nx, args.ny, args.L)

    # IMPORTANT: use strut width for margin shrink (circle: d, rectangle: b)
    d_or_b = args.d if args.section=="circle" else args.b
    P_mm0 = fit_inside_frame(P_mm_raw, args.nx, args.ny, args.L, d_or_b, args.frame)

    # Filter to the component that connects TOP and BOTTOM
    filt = filter_to_top_bottom_component(P_mm0, edges0)
    if filt is None:
        return {"idx": idx, "status": "no_load_path"}
    P_mm, edges, _, top_nodes, bot_nodes = filt
    if len(edges)==0 or P_mm.shape[0]==0 or top_nodes.size==0 or bot_nodes.size==0:
        return {"idx": idx, "status": "no_load_path"}

    # section
    if args.section=="circle":
        sec = make_section_circle(args.d)
    else:
        sec = make_section_rectangle(args.b, args.h)

    # assemble
    K, meta = assemble_frame(P_mm, edges, sec, args.E)

    # supports: bottom fully fixed, pin one top node in x
    bc_fix=set()
    for n in bot_nodes:
        bc_fix.update([3*n+0, 3*n+1, 3*n+2])
    bc_fix.add(3*int(top_nodes[0])+0)  # pin one top node in x

    if args.mode == "capacity":
        # load: 1 N downward, evenly distributed on connected top edge
        F_total = -1.0  # N
        Fy_each = F_total / top_nodes.size
        loads = np.array([[3*n+1, Fy_each] for n in top_nodes], float)

        # solve (force control)
        u, f, r = solve_force_control(K, bc_fix, loads, ridge=1e-12)

        # recover forces for 1 N case
        ef = recover_element_forces(meta, u)

        # capacity from 1 N
        F_max, i_gov, end, mode, lam = capacity_from_unit_force(ef, args.sigma_y, args.E, args.K_buckling)

        # material metrics
        d_for_area = args.d if args.section=="circle" else args.b
        Lsum, ink_area, vol = material_metrics(edges, P_mm, d_for_area, args.t)
        mass_proxy = vol * args.rho if args.rho>0 else vol

        return {
            "idx": idx, "status": "ok",
            "nodes": P_mm.shape[0],
            "elems": len(meta),
            "metric": "capacity",
            "F_N": float(abs(F_max)),
            "mode": mode,
            "elem_idx": (-1 if i_gov is None else int(i_gov)),
            "end": ("" if end is None else end),
            "lambda": float(lam),
            "L_mm": args.L, "nx": args.nx, "ny": args.ny,
            "section": args.section, "d_mm": (args.d if args.section=='circle' else ""),
            "b_mm": (args.b if args.section=='rectangle' else ""),
            "h_mm": (args.h if args.section=='rectangle' else ""),
            "frame_mm": args.frame,
            "E_Pa": args.E, "sigma_y_Pa": args.sigma_y, "K_buckling": args.K_buckling,
            "mass_proxy": mass_proxy,
            "F_per_mass": (float(abs(F_max))/mass_proxy if mass_proxy>0 else "")
        }

    else:  # displacement-controlled "platen" metric
        delta = float(args.delta_mm) * 1e-3  # mm -> m
        # prescribe top node vertical displacements = -delta
        bc_presc = { 3*int(n)+1: -delta for n in top_nodes }
        # keep x-pin at top_nodes[0] via bc_fix
        u, r = solve_with_prescribed_displacements(K, bc_fix, bc_presc)

        # Sum reactions on the prescribed top y dofs → total platen load
        top_y_dofs = [3*int(n)+1 for n in top_nodes]
        F_disp = float(np.sum(r[top_y_dofs]))
        F_disp = abs(F_disp)

        # Equivalent stiffness (optional)
        K_equiv = F_disp / (abs(delta) if abs(delta)>0 else 1.0)

        d_for_area = args.d if args.section=="circle" else args.b
        Lsum, ink_area, vol = material_metrics(edges, P_mm, d_for_area, args.t)
        mass_proxy = vol * args.rho if args.rho>0 else vol

        return {
            "idx": idx, "status": "ok",
            "nodes": P_mm.shape[0], "elems": len(meta),
            "metric": "disp",
            "delta_mm": args.delta_mm,
            "F_N": F_disp,
            "K_equiv_N_per_m": K_equiv,
            "L_mm": args.L, "nx": args.nx, "ny": args.ny,
            "section": args.section, "d_mm": (args.d if args.section=='circle' else ""),
            "b_mm": (args.b if args.section=='rectangle' else ""),
            "h_mm": (args.h if args.section=='rectangle' else ""),
            "frame_mm": args.frame,
            "E_Pa": args.E, "sigma_y_Pa": args.sigma_y, "K_buckling": args.K_buckling,
            "mass_proxy": mass_proxy,
            "F_per_mass": (F_disp/mass_proxy if mass_proxy>0 else "")
        }

# ------------------------
# CLI
# ------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', type=str, default='data/dataset.npz')
    ap.add_argument('--idx', default='all', help="index or 'all'")

    # geometry (mirror STL)
    ap.add_argument('--L', type=float, default=50.0)
    ap.add_argument('--nx', type=int, default=1)
    ap.add_argument('--ny', type=int, default=1)
    ap.add_argument('--d',  type=float, default=1.0)
    ap.add_argument('--t',  type=float, default=3.0)
    ap.add_argument('--frame', type=float, default=1.2)

    # section
    ap.add_argument('--section', choices=['circle','rectangle'], default='rectangle')
    ap.add_argument('--b', type=float, default=1.0)
    ap.add_argument('--h', type=float, default=3.0)

    # material / capacity
    ap.add_argument('--E', type=float, default=2.5e9, help='Pa')
    ap.add_argument('--sigma_y', type=float, default=45e6, help='Pa')
    ap.add_argument('--K_buckling', type=float, default=1.0)

    # mass normalization
    ap.add_argument('--rho', type=float, default=0.0, help='density in g/mm^3 (e.g., PLA ≈ 1.24e-3); 0 = skip mass')

    # metric mode
    ap.add_argument('--mode', choices=['capacity','disp'], default='disp',
                    help="capacity = 1N → member capacity scale; disp = platen displacement control")
    ap.add_argument('--delta_mm', type=float, default=1.0,
                    help="Top platen downward displacement (mm) in disp mode")

    args = ap.parse_args()

    D = np.load(args.npz, allow_pickle=True)
    total = int(D["adj"].shape[0])

    os.makedirs("data", exist_ok=True)

    raw_idx = str(args.idx).lower()

    if raw_idx == "all":
        indices = list(range(total))
        label   = "all"
    elif re.fullmatch(r"r\d+", raw_idx):
        end = int(raw_idx[1:])
        end = min(end, total - 1)
        if end < 0:
            print("Nothing to do: r<number> produced an empty range.")
            return
        indices = list(range(0, end + 1))  # inclusive
        label   = f"r{end}"
    else:
        # single index
        i = int(args.idx)
        if not (0 <= i < total):
            raise IndexError(f"idx {i} is out of bounds for dataset of size {total}")
        res = analyze_one(args.npz, i, args)
        if res.get("status") != "ok":
            print(res)
        else:
            if args.mode == "capacity":
                print(f"F_max ≈ {res['F_N']:.2f} N ({res['mode']}) — λ={res['lambda']:.3f}")
            else:
                print(f"F_disp ≈ {res['F_N']:.2f} N at Δ={args.delta_mm} mm — K≈{res['K_equiv_N_per_m']:.2e} N/m")
        return

    results=[]
    Nsel = len(indices)
    for k, i in enumerate(indices, start=1):
        try:
            res = analyze_one(args.npz, i, args)
            results.append(res)
            if res.get("status") == "ok":
                if args.mode == "capacity":
                    print(f"[{k}/{Nsel}] F_max ≈ {res['F_N']:.2f} N ({res['mode']})")
                else:
                    print(f"[{k}/{Nsel}] F_disp ≈ {res['F_N']:.2f} N at Δ={args.delta_mm} mm")
            else:
                print(f"[{k}/{Nsel}] {res.get('status')}")
        except Exception as e:
            print(f"[{k}/{Nsel}] ERROR: {e}")
            results.append({"idx": i, "status": f"error: {type(e).__name__}: {e}"})

    out_csv = f"data/results_beam_force_2d++.csv"
    keys = sorted(set().union(*(r.keys() for r in results)))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(results)
    print(f"Saved results → {out_csv}")

if __name__ == '__main__':
    main()
