#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
From fixed-shape NPZ → printable geometry (SVG + STL, with node fillers)
------------------------------------------------------------------------
Inputs (per-sample):
  - positions: [M, 2] in quadrant [0,0.5]^2
  - adj:       [M, M] binary, symmetric, with Aii=1 for active slots

Exports:
  1) SVG of a full unit cell (or tiled array) with stroke width = strut diameter
  2) STL directly (pure Python) by extruding 2D capsules for each strut
     + circular node pads to guarantee sealed joints (no tiny holes).

USAGE:
  python to_STL.py --npz data/dataset.npz --start 0 --num 10 --svg --stl \
      --L 60 --d 1.6 --t 3.0 --nx 2 --ny 2 --frame 3.0 --facets 32 --node_alpha 1.1
"""

from __future__ import annotations
import argparse, os
import numpy as np
from typing import List

# ------------------------
# Geometry helpers
# ------------------------

def load_sample(D, idx: int):
    Pq = D["positions"][idx].astype(float)
    A  = D["adj"][idx].astype(bool)
    mask = np.diag(A).astype(bool)
    return Pq, mask, A

def edge_list_from_adj(A: np.ndarray, mask: np.ndarray):
    edges=[]
    for i in range(A.shape[0]):
        if not mask[i]: continue
        for j in range(i+1, A.shape[0]):
            if mask[j] and A[i,j]:
                edges.append((i,j))
    return edges

def build_full_cell(Pq, edges_q, tol=1e-9):
    M = Pq.shape[0]
    x, y = Pq[:,0:1], Pq[:,1:2]
    copies = [np.hstack([x,y]), np.hstack([1-x,y]), np.hstack([x,1-y]), np.hstack([1-x,1-y])]
    P4 = np.vstack(copies)
    offs=[0,M,2*M,3*M]
    E4=[(i+off,j+off) for off in offs for (i,j) in edges_q]

    def keyify(pt): return (int(round(pt[0]/tol)), int(round(pt[1]/tol)))
    key_to_new={}; unique_pts=[]; old_to_new={}
    for k,pt in enumerate(P4):
        kk=keyify(pt)
        if kk not in key_to_new:
            key_to_new[kk]=len(unique_pts); unique_pts.append(pt)
        old_to_new[k]=key_to_new[kk]

    edges_set=set()
    for a,b in E4:
        a2,b2=old_to_new[a],old_to_new[b]
        if a2!=b2: edges_set.add(tuple(sorted((a2,b2))))
    return np.array(unique_pts,float),sorted(edges_set)

def tile_full(P_unit, edges_unit, nx, ny, L_mm):
    nodes=[]; edges=[]; N=int(P_unit.shape[0])
    for iy in range(ny):
        for ix in range(nx):
            shift=np.array([ix,iy],float); off=(iy*nx+ix)*N
            nodes.append(P_unit+shift[None,:])
            edges.extend([(a+off,b+off) for (a,b) in edges_unit])
    return np.vstack(nodes)*L_mm, edges

def fit_inside_frame(P_mm: np.ndarray, nx: int, ny: int, L_mm: float,
                     d_mm: float, frame_mm: float|None) -> np.ndarray:
    if not frame_mm or frame_mm <= 0:
        return P_mm
    W = nx * L_mm; H = ny * L_mm
    r = 0.5 * d_mm
    margin = float(frame_mm) + r
    sx = (W - 2*margin) / W
    sy = (H - 2*margin) / H
    if sx <= 0 or sy <= 0:
        raise ValueError("Frame + radius too large for given L/nx/ny.")
    P2 = P_mm.copy()
    P2[:,0] = margin + P_mm[:,0] * sx
    P2[:,1] = margin + P_mm[:,1] * sy
    return P2

# ------------------------
# SVG writer
# ------------------------

def write_svg(path: str, P_mm: np.ndarray, edges, L_mm: float, nx: int, ny: int, d_mm: float, frame_mm: float|None):
    W = nx*L_mm; H = ny*L_mm
    P_use = fit_inside_frame(P_mm, nx, ny, L_mm, d_mm, frame_mm)

    svg = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}'>",
           "<g stroke='black' stroke-linecap='round' fill='none'>"]
    for (a,b) in edges:
        x1,y1 = P_use[a]; x2,y2 = P_use[b]
        svg.append(f"<line x1='{x1:.4f}' y1='{H-y1:.4f}' x2='{x2:.4f}' y2='{H-y2:.4f}' stroke-width='{d_mm:.4f}' />")
    svg.append("</g>")
    if frame_mm and frame_mm>0:
        inset = frame_mm/2
        x0,y0 = inset,inset; x1,y1=W-inset,H-inset
        svg.append(f"<rect x='{x0:.4f}' y='{inset:.4f}' width='{(x1-x0):.4f}' height='{(y1-y0):.4f}' stroke='black' fill='none' stroke-width='{frame_mm:.4f}' />")
    svg.append("</svg>")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path,'w') as f: f.write("\n".join(svg))
    print(f"Wrote SVG → {path}")

# ------------------------
# STL writer
# ------------------------

def capsule_polygon(p1, p2, r, facets=24) -> np.ndarray:
    p1 = np.array(p1,float); p2 = np.array(p2,float)
    v = p2 - p1; L=float(np.hypot(v[0],v[1]))
    if L<1e-9:
        th=np.linspace(0,2*np.pi,max(8,2*facets),endpoint=False)
        return np.stack([p1[0]+r*np.cos(th), p1[1]+r*np.sin(th)],axis=1)
    c,s=v[0]/L,v[1]/L; R=np.array([[c,-s],[s,c]])
    th1=np.linspace(np.pi/2,-np.pi/2,facets,endpoint=True)
    th2=np.linspace(-np.pi/2, np.pi/2, facets,endpoint=True)
    arc1=np.stack([r*np.cos(th1), r*np.sin(th1)],axis=1)
    arc2=np.stack([L+r*np.cos(th2), r*np.sin(th2)],axis=1)
    poly_local=np.vstack([arc2,arc1])
    return poly_local@R.T + p1

def circle_polygon(center, r, facets=24) -> np.ndarray:
    cx,cy=float(center[0]),float(center[1])
    th=np.linspace(0,2*np.pi,max(8,2*facets),endpoint=False)
    return np.stack([cx+r*np.cos(th), cy+r*np.sin(th)],axis=1)

def rect_polygon(x0,y0,x1,y1): return np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],float)

def triangulate_convex_fan(poly: np.ndarray): return [(0,i,i+1) for i in range(1,len(poly)-1)]

def extrude_polygon_to_triangles(poly: np.ndarray, z0: float, z1: float):
    tris_bottom=[]; tris_top=[]
    fan=triangulate_convex_fan(poly)
    for a,b,c in fan:
        pA=np.array([poly[a,0],poly[a,1],z0]); pB=np.array([poly[b,0],poly[b,1],z0]); pC=np.array([poly[c,0],poly[c,1],z0])
        tris_bottom.append(np.stack([pA,pC,pB],axis=0))
        pA=np.array([poly[a,0],poly[a,1],z1]); pB=np.array([poly[b,0],poly[b,1],z1]); pC=np.array([poly[c,0],poly[c,1],z1])
        tris_top.append(np.stack([pA,pB,pC],axis=0))
    tris_side=[]
    n=len(poly)
    for i in range(n):
        j=(i+1)%n
        p0=np.array([poly[i,0],poly[i,1],z0]); p1=np.array([poly[j,0],poly[j,1],z0])
        p2=np.array([poly[j,0],poly[j,1],z1]); p3=np.array([poly[i,0],poly[i,1],z1])
        tris_side.append(np.stack([p0,p1,p2],axis=0))
        tris_side.append(np.stack([p0,p2,p3],axis=0))
    return tris_bottom,tris_top,tris_side

def write_ascii_stl(path: str, triangles: List[np.ndarray]) -> None:
    def facet_normal(tri):
        v1=tri[1]-tri[0]; v2=tri[2]-tri[0]; n=np.cross(v1,v2)
        nn=np.linalg.norm(n); return n/nn if nn>0 else n
    os.makedirs(os.path.dirname(path),exist_ok=True)
    with open(path,'w') as f:
        f.write("solid lattice\n")
        for tri in triangles:
            n=facet_normal(tri)
            f.write(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n")
            f.write("    outer loop\n")
            for k in range(3):
                x,y,z=tri[k]; f.write(f"      vertex {x:.6e} {y:.6e} {z:.6e}\n")
            f.write("    endloop\n  endfacet\n")
        f.write("endsolid lattice\n")
    print(f"Wrote STL → {path}")

def add_node_fillers(all_tris: List[np.ndarray], P_use: np.ndarray, edges, z0: float, z1: float,
                     r_fill: float, facets: int):
    used=set()
    for a,b in edges: used.add(a); used.add(b)
    for idx in sorted(used):
        poly=circle_polygon(P_use[idx], r_fill, facets=max(6,facets))
        tb,tt,ts=extrude_polygon_to_triangles(poly,z0,z1)
        all_tris.extend(tb); all_tris.extend(tt); all_tris.extend(ts)

def write_stl(path: str, P_mm: np.ndarray, edges, L_mm: float, nx: int, ny: int,
              d_mm: float, t_mm: float, frame_mm: float|None, facets: int=24,
              node_alpha: float=1.10):
    z0,z1=0.0,float(t_mm); r=d_mm/2.0; r_fill=float(node_alpha)*r
    all_tris=[]
    P_use=fit_inside_frame(P_mm,nx,ny,L_mm,d_mm,frame_mm)
    for (a,b) in edges:
        poly=capsule_polygon(P_use[a],P_use[b],r,facets=max(6,facets))
        tb,tt,ts=extrude_polygon_to_triangles(poly,z0,z1)
        all_tris.extend(tb); all_tris.extend(tt); all_tris.extend(ts)
    add_node_fillers(all_tris,P_use,edges,z0,z1,r_fill,facets)
    if frame_mm and frame_mm>0:
        W=nx*L_mm; H=ny*L_mm; fw=float(frame_mm)
        rects=[rect_polygon(0,0,W,fw), rect_polygon(0,H-fw,W,H),
               rect_polygon(0,fw,fw,H-fw), rect_polygon(W-fw,fw,W,H-fw)]
        for poly in rects:
            tb,tt,ts=extrude_polygon_to_triangles(poly,z0,z1)
            all_tris.extend(tb); all_tris.extend(tt); all_tris.extend(ts)
    write_ascii_stl(path,all_tris)

# ------------------------
# Main
# ------------------------

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--npz',type=str,default="data/dataset.npz")
    ap.add_argument('--start',type=int,default=0,help="starting sample index")
    ap.add_argument('--num',type=int,default=1,help="number of samples to generate")

    ap.add_argument('--L',type=float,default=50.0)
    ap.add_argument('--d',type=float,default=1.0)
    ap.add_argument('--t',type=float,default=3.0)
    ap.add_argument('--nx',type=int,default=1)
    ap.add_argument('--ny',type=int,default=1)
    ap.add_argument('--frame',type=float,default=1.2)

    ap.add_argument('--svg',action='store_true')
    ap.add_argument('--stl',action='store_true')
    ap.add_argument('--facets',type=int,default=24)
    ap.add_argument('--node_alpha',type=float,default=1.0)
    args=ap.parse_args()

    D=np.load(args.npz,allow_pickle=True)
    total=D["positions"].shape[0]
    end_idx=min(args.start+args.num,total)

    for idx in range(args.start,end_idx):
        Pq,mask,A=load_sample(D,idx)
        edges_q=edge_list_from_adj(A,mask)
        P_unit,edges_unit=build_full_cell(Pq,edges_q)
        P_mm,edges=tile_full(P_unit,edges_unit,args.nx,args.ny,args.L)

        if args.svg:
            os.makedirs("data/SVGs",exist_ok=True)
            svg_path=os.path.join("data/SVGs",f"{idx}.svg")
            write_svg(svg_path,P_mm,edges,args.L,args.nx,args.ny,args.d,args.frame)
            print(f"Done sample {idx}/{total}")
            
        if args.stl:
            os.makedirs("data/STLs",exist_ok=True)
            stl_path=os.path.join("data/STLs",f"{idx}.stl")
            write_stl(stl_path,P_mm,edges,args.L,args.nx,args.ny,
                      args.d,args.t,args.frame,args.facets,args.node_alpha)
            print(f"Done sample {idx}/{total}")

if __name__=="__main__":
    main()
