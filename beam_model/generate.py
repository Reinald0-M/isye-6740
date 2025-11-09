"""
Lattice2D FIXED-SHAPE Generator (Square Bravais, quadrant fundamental domain)
----------------------------------------------------------------------------
Direct NPZ output with:
  - positions: [S, M, 2]   (x,y coordinates of active and inactive slots)
  - adj:       [S, M, M]   (binary, symmetric, Aii=1 for active slots)
"""

from __future__ import annotations
import math, random
from dataclasses import dataclass
from typing import List, Tuple, Dict
import numpy as np

EPS = 1e-6

# -----------------------------
# Basic 2D vector
# -----------------------------
class Vec2:
    __slots__ = ("x","y")
    def __init__(self, x: float, y: float):
        self.x = float(x); self.y = float(y)
    def __sub__(self, o: "Vec2") -> "Vec2": return Vec2(self.x-o.x, self.y-o.y)
    def length(self) -> float: return math.hypot(self.x, self.y)

# -----------------------------
# Slot definition (new design)
# -----------------------------
@dataclass
class Slot:
    idx: int
    kind: str   # 'V','B','I'
    mode: str   # 'fixed'|'boundary'|'interior'
    anchor: Tuple[float, float]

def build_catalog_2d_simple(
    n_boundary_per_edge=1,
    n_boundary_per_axis=1,
    n_boundary_per_diag=0,
    n_interior_grid=1,
    include_all_corners=True
) -> List[Slot]:
    catalog = []
    add = lambda k,m,p: catalog.append(Slot(len(catalog),k,m,p))
    # vertices
    verts = [(0,0),(0,0.5),(0.5,0),(0.5,0.5)] if include_all_corners else [(0,0)]
    for v in verts: add('V','fixed',v)

    def spaced(n): return np.linspace(0.5/(n+1), 0.5-0.5/(n+1), n)

    # edges + midlines
    for u in spaced(n_boundary_per_edge): add('B','boundary',(0,u))
    for u in spaced(n_boundary_per_edge): add('B','boundary',(u,0))
    for u in spaced(n_boundary_per_axis): add('B','boundary',(0.5,u))
    for u in spaced(n_boundary_per_axis): add('B','boundary',(u,0.5))

    # diagonals
    for t in spaced(n_boundary_per_diag): add('B','boundary',(t,t))
    for t in spaced(n_boundary_per_diag): add('B','boundary',(t,0.5-t))

    # interior grid
    grid = spaced(n_interior_grid)
    for x in grid:
        for y in grid:
            add('I','interior',(x,y))
    return catalog

CATALOG: List[Slot] = build_catalog_2d_simple()
M = len(CATALOG)

# -----------------------------
# Position jitter
# -----------------------------
def jitter_pos(slot: Slot, rng: random.Random, mag=0.04) -> Tuple[float,float]:
    x0,y0 = slot.anchor
    if slot.mode == 'fixed':
        return x0, y0
    if slot.mode == 'boundary':
        # small jitter but clamp inside [0,0.5]
        x = min(0.5-0.02, max(0.02, x0 + rng.uniform(-mag, mag)))
        y = min(0.5-0.02, max(0.02, y0 + rng.uniform(-mag, mag)))
        return x,y
    # interior
    x = min(0.5-0.05, max(0.05, x0 + rng.uniform(-mag, mag)))
    y = min(0.5-0.05, max(0.05, y0 + rng.uniform(-mag, mag)))
    return x, y

# -----------------------------
# Edge checks
# -----------------------------
def segments_intersect(p1:Vec2,p2:Vec2,q1:Vec2,q2:Vec2) -> bool:
    r = p2 - p1; s = q2 - q1
    rxs = r.x*s.y - r.y*s.x
    if abs(rxs) < EPS: return False
    qp = Vec2(q1.x-p1.x, q1.y-p1.y)
    t = (qp.x*s.y - qp.y*s.x)/rxs
    u = (qp.x*r.y - qp.y*r.x)/rxs
    return (EPS < t < 1.0-EPS) and (EPS < u < 1.0-EPS)

def would_cross(i:int,j:int, coords:List[Tuple[float,float]], adj:List[List[int]]) -> bool:
    pi = Vec2(*coords[i]); pj = Vec2(*coords[j])
    for a in range(M):
        for b in range(a+1, M):
            if adj[a][b] == 0: continue
            if len({i,j,a,b}) < 4: continue
            pa = Vec2(*coords[a]); pb = Vec2(*coords[b])
            if segments_intersect(pi,pj,pa,pb):
                return True
    return False

# -----------------------------
# Sample generation
# -----------------------------
def generate(rng: random.Random, density: float = 0.3, p_edge: float = 0.8) -> Dict:
    mask = [False]*M
    for s in CATALOG:
        if s.kind == 'V':
            mask[s.idx] = True
        elif s.kind == 'B':
            mask[s.idx] = rng.random() < (0.5 + 0.6*density)
        elif s.kind == 'I':
            mask[s.idx] = rng.random() < (0.3 + 0.8*density)
    # guarantee at least one interior
    if not any(mask[i] for i in range(M) if CATALOG[i].kind=='I'):
        ints = [i for i in range(M) if CATALOG[i].kind=='I']
        mask[rng.choice(ints)] = True
    # coordinates
    coords = [jitter_pos(s, rng) for s in CATALOG]
    # adjacency
    adj = [[0]*M for _ in range(M)]
    for i in range(M):
        if mask[i]: adj[i][i] = 1
    pairs = []
    for i in range(M):
        if not mask[i]: continue
        xi,yi = coords[i]
        for j in range(i+1,M):
            if not mask[j]: continue
            xj,yj = coords[j]
            d = math.hypot(xj-xi, yj-yi)
            pairs.append((d,i,j))
    pairs.sort(key=lambda t:t[0])
    for _, i, j in pairs:
        if adj[i][j]: continue
        d = math.hypot(coords[j][0]-coords[i][0], coords[j][1]-coords[i][1])
        p = p_edge * math.exp(-3.0*max(0.0, d-0.15))
        if rng.random() > p: continue
        if would_cross(i,j, coords, adj): continue
        adj[i][j] = adj[j][i] = 1
    # connectivity fix
    active = [i for i in range(M) if mask[i]]
    if len(active) >= 2:
        visited = {active[0]}
        frontier = [active[0]]
        while frontier:
            u = frontier.pop()
            for v in active:
                if v not in visited and adj[u][v]:
                    visited.add(v); frontier.append(v)
        for v in [x for x in active if x not in visited]:
            vi = Vec2(*coords[v])
            cand = sorted(list(visited), key=lambda u: (Vec2(*coords[u]) - vi).length())
            for u in cand:
                if not would_cross(u,v,coords,adj):
                    adj[u][v] = adj[v][u] = 1
                    visited.add(v)
                    break
    return {'positions': coords, 'adj': adj}

# -----------------------------
# Save to NPZ
# -----------------------------
def save_npz_batch(samples: List[Dict], out_path: str):
    S = len(samples)
    positions = np.zeros((S, M, 2), np.float32)
    adj       = np.zeros((S, M, M), np.uint8)
    for s, smp in enumerate(samples):
        positions[s] = np.asarray(smp['positions'], np.float32)
        adj[s]       = np.asarray(smp['adj'], np.uint8)
    np.savez_compressed(out_path, positions=positions, adj=adj)

# -----------------------------
# Main
# -----------------------------
def main(out_npz='dataset.npz', n=64, seed=7, density=0.35):
    rng = random.Random(seed)
    samples = [generate(rng, density=density) for _ in range(n)]
    save_npz_batch(samples, out_npz)
    print(f"Saved {len(samples)} samples → {out_npz}")

def main_densities(out_npz='dataset.npz', n=64, seed=7, densities=[0.35]):
    """
    Generate samples for one or more densities.
    - densities: list of floats in [0,1].
    - n: number of samples per density.
    - output: a single NPZ file with concatenated results.
    """
    rng = random.Random(seed)
    all_samples = []
    density_labels = []

    for d in densities:
        print(f"Generating {n} samples at density={d:.2f}")
        samples = [generate(rng, density=d) for _ in range(n)]
        all_samples.extend(samples)
        density_labels.extend([d] * n)

    S = len(all_samples)
    positions = np.zeros((S, M, 2), np.float32)
    adj       = np.zeros((S, M, M), np.uint8)
    for s, smp in enumerate(all_samples):
        positions[s] = np.asarray(smp['positions'], np.float32)
        adj[s]       = np.asarray(smp['adj'], np.uint8)

    np.savez_compressed(out_npz,
        positions=positions,
        adj=adj,
        density=np.array(density_labels, np.float32)
    )
    print(f"Saved {S} samples → {out_npz}")


if __name__ == '__main__':
    # main(out_npz='data/dataset.npz', n=1000, seed=42, density=0.35)
    main_densities(
        out_npz='data/dataset.npz',
        n=5000,       # per-density
        seed=42,
        densities=[0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
    )
