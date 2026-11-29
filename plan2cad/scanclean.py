"""Nettoyage final d'un plan scanné : murs droits et sans doublons, mobilier regroupé en meubles.

- straighten_merge : un mur presque droit et presque horizontal / vertical devient un segment ; les segments alignés et
  voisins (les deux bords d'un double trait, des morceaux bout à bout) sont fusionnés en un seul trait.
- group_furniture : les fragments de mobilier voisins forment UN meuble ; s'il est rectangulaire (table, armoire, bureau),
  il est redessiné en rectangle fermé ; s'il est rond, en cercle ; un petit groupe (chaise, tabouret) en rectangle.
"""
from __future__ import annotations

import cv2
import numpy as np

from .model import Poly


def _pca(P):
    c = P.mean(0)
    u, s, vt = np.linalg.svd(P - c, full_matrices=False)
    return c, vt[0], vt[1], np.abs((P - c) @ vt[1]).max()


def split_runs(polys, layers, band_mm: float, min_len_mm: float = 1500.0):
    """Sépare les parties DROITES (horizontales / verticales) d'un tracé qui les mêle à des arcs ou à des bouts irréguliers :
    un mur droit qui se prolonge dans un coin arrondi redevient un mur droit + un arc. Une partie droite = suite de points
    qui tient dans une bande de ± `band_mm` et s'étend sur au moins `min_len_mm`. Renvoie (nouvelle liste, nb de tracés scindés)."""
    out, n_split = [], 0
    for p in polys:
        if p.layer not in layers or len(p.pts) < 4 or p.closed:
            out.append(p)
            continue
        P = np.asarray(p.pts, float)
        n = len(P)
        pieces, chain, i = [], [0], 0
        found = False
        while i < n - 1:
            best = None
            for ax in (1, 0):                      # ax=1 : bande en y (mur horizontal) ; ax=0 : bande en x (vertical)
                j = i + 1
                lo = hi = P[i, ax]
                while j < n:
                    lo2, hi2 = min(lo, P[j, ax]), max(hi, P[j, ax])
                    if hi2 - lo2 > 2 * band_mm:
                        break
                    lo, hi = lo2, hi2
                    j += 1
                j -= 1
                ext = abs(P[j, 1 - ax] - P[i, 1 - ax]) if j > i else 0.0
                if j > i and ext >= min_len_mm and (best is None or ext > best[0]):
                    best = (ext, j)
            if best is None:
                i += 1
                chain.append(i)
                continue
            j = best[1]
            if len(chain) >= 2:
                pieces.append(("chain", P[chain]))
            pieces.append(("run", P[i:j + 1]))
            found = True
            chain, i = [j], j
        if len(chain) >= 2:
            pieces.append(("chain", P[chain]))
        if not found:
            out.append(p)
            continue
        n_split += 1
        for kind, pts in pieces:
            out.append(Poly(pts, p.layer, False, p.width, p.disc))
    return out, n_split


def straighten_merge(polys, layers, max_dev_mm: float, min_len_mm: float = 600.0, ang_tol: float = 6.0,
                     off_tol_mm: float = 200.0, gap_tol_mm: float = 500.0):
    """Renvoie (nouvelle liste de polys, nb de murs redressés, nb de doublons fusionnés)."""
    keep, segs = [], []                       # segs : [layer, horiz, coord, lo, hi, poly]
    n_fix = 0
    for p in polys:
        if p.layer not in layers or len(p.pts) < 2 or p.closed:
            keep.append(p)
            continue
        P = np.asarray(p.pts, float)
        L = float(np.hypot(*np.diff(P, axis=0).T).sum())
        if L < min_len_mm:
            keep.append(p)
            continue
        c, d, nrm, dev = _pca(P)
        ang = np.degrees(np.arctan2(d[1], d[0])) % 180.0
        off = min(ang % 90.0, 90.0 - ang % 90.0)
        if dev > max_dev_mm or off > ang_tol:
            keep.append(p)
            continue
        horiz = (ang < 45.0) or (ang > 135.0)
        if horiz:
            segs.append([p.layer, True, float(np.median(P[:, 1])), float(P[:, 0].min()), float(P[:, 0].max()), p])
        else:
            segs.append([p.layer, False, float(np.median(P[:, 0])), float(P[:, 1].min()), float(P[:, 1].max()), p])
        n_fix += 1
    n = len(segs)
    par = list(range(n))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = segs[i], segs[j]
            if a[0] == b[0] and a[1] == b[1] and abs(a[2] - b[2]) <= off_tol_mm and a[3] - gap_tol_mm <= b[4] and b[3] - gap_tol_mm <= a[4]:
                par[f(i)] = f(j)
    groups = {}
    for i in range(n):
        groups.setdefault(f(i), []).append(i)
    n_merge = 0
    for g in groups.values():
        S = [segs[i] for i in g]
        w = np.array([s[4] - s[3] for s in S])
        coord = float((np.array([s[2] for s in S]) * w).sum() / max(w.sum(), 1e-9))
        lo, hi = min(s[3] for s in S), max(s[4] for s in S)
        base = S[int(np.argmax(w))][5]
        pts = np.array([[lo, coord], [hi, coord]] if S[0][1] else [[coord, lo], [coord, hi]], float)
        base.pts = pts
        base.width = max(s[5].width for s in S)
        keep.append(base)
        n_merge += len(S) - 1
    return keep, n_fix, n_merge


def group_furniture(polys, gap_mm: float = 120.0, small_max_mm: float = 900.0, fit_tol_mm: float = 90.0,
                    layer: str = "ARC-MOBILIER"):
    """Regroupe les fragments de mobilier voisins en meubles. Renvoie (nouvelle liste, nb de meubles, nb de fragments absorbés)."""
    from scipy.spatial import cKDTree
    mob = [p for p in polys if p.layer == layer and len(p.pts) >= 2]
    if len(mob) < 2:
        return polys, 0, 0
    samples, owner = [], []
    for i, p in enumerate(mob):
        P = np.asarray(p.pts, float)
        pts = [P[:1]]
        for a, b in zip(P[:-1], P[1:]):
            m = max(1, int(np.hypot(*(b - a)) / (gap_mm / 2)))
            t = np.linspace(0, 1, m + 1)[1:]
            pts.append(a + (b - a) * t[:, None])
        S = np.vstack(pts)
        samples.append(S)
        owner += [i] * len(S)
    owner = np.array(owner)
    A = np.vstack(samples)
    tree = cKDTree(A)
    par = list(range(len(mob)))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for a_, b_ in tree.query_pairs(gap_mm):
        if owner[a_] != owner[b_]:
            par[f(int(owner[a_]))] = f(int(owner[b_]))
    clusters = {}
    for i in range(len(mob)):
        clusters.setdefault(f(i), []).append(i)
    new, absorbed_ids = [], set()
    n_meubles = 0
    for ids in clusters.values():
        if len(ids) < 2:
            continue
        Pall = np.vstack([samples[i] for i in ids])
        (cx, cy), (w, h), ang = cv2.minAreaRect(Pall.astype(np.float32))
        long_, short = max(w, h), min(w, h)
        if long_ > 4500.0 or short < 200.0:
            continue
        box = cv2.boxPoints(((cx, cy), (w, h), ang)).astype(float)
        edges = [(box[k], box[(k + 1) % 4]) for k in range(4)]

        def dist_edge(Q):
            d = np.full(len(Q), np.inf)
            for a, b in edges:
                ab = b - a
                t = np.clip(((Q - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
                d = np.minimum(d, np.hypot(*(Q - (a + t[:, None] * ab)).T))
            return d

        frac_rect = float((dist_edge(Pall) <= fit_tol_mm).mean())
        shape = None
        if frac_rect >= 0.6 or (long_ <= small_max_mm and frac_rect >= 0.25):
            shape = np.vstack([box, box[:1]])
        else:
            c0 = Pall.mean(0)
            r = float(np.hypot(*(Pall - c0).T).mean())
            if 200.0 <= r <= 1000.0 and float(np.hypot(*(Pall - c0).T).std()) <= 0.08 * r:
                t = np.linspace(0, 2 * np.pi, 33)
                shape = np.c_[c0[0] + r * np.cos(t), c0[1] + r * np.sin(t)]
        if shape is None:
            continue
        new.append(Poly(shape, layer, True, max(mob[i].width for i in ids), mob[ids[0]].disc))
        absorbed_ids.update(id(mob[i]) for i in ids)
        n_meubles += 1
    out = [p for p in polys if id(p) not in absorbed_ids] + new
    return out, n_meubles, len(absorbed_ids)


PRIORITE = ("ARC-PORTE", "ARC-FENETRE", "ARC-MURS-EXT", "ARC-MURS-INT", "ARC-ESCALIER", "ARC-MOBILIER", "ARC-DETAIL")


def dedupe_polys(polys, tol_mm: float = 70.0, cover: float = 0.7, step_mm: float = 60.0):
    """Supprime les tracés qui en recouvrent un autre (doubles lignes). Un tracé dont au moins `cover` de la longueur est à
    moins de `tol_mm` d'un autre est retiré : dans un même calque, le plus court (ou le moins dense) ; entre calques, celui
    de moindre priorité (porte > fenêtre > façade > mur > escalier > mobilier > détail). La trame (aide aux métrés) et les
    textes non lus ne sont pas touchés. Renvoie (nouvelle liste, nb retirés)."""
    from scipy.spatial import cKDTree
    cand = [p for p in polys if p.layer in PRIORITE and len(p.pts) >= 2]
    if len(cand) < 2:
        return polys, 0
    D = []
    for p in cand:
        P = np.asarray(p.pts, float)
        out = []
        for a, b in zip(P[:-1], P[1:]):
            n = max(1, int(np.hypot(*(b - a)) / step_mm))
            t = np.linspace(0, 1, n + 1)[:-1]
            out.append(a + (b - a) * t[:, None])
        out.append(P[-1:])
        D.append(np.vstack(out))
    allp = np.vstack(D)
    own = np.concatenate([[i] * len(d) for i, d in enumerate(D)])
    tree = cKDTree(allp)
    rank = {l: r for r, l in enumerate(PRIORITE)}
    length = [float(np.hypot(*np.diff(np.asarray(p.pts, float), axis=0).T).sum()) for p in cand]
    dead = set()
    order = sorted(range(len(cand)), key=lambda i: (-rank[cand[i].layer], length[i]))      # on examine d'abord les moins prioritaires / plus courts
    for i in order:
        if len(D[i]) < 3:
            continue
        hit = {}
        for nb in tree.query_ball_point(D[i], tol_mm):
            for j in set(own[nb].tolist()) - {i} - dead:
                hit[j] = hit.get(j, 0) + 1
        for j, c in hit.items():
            if c < cover * len(D[i]):
                continue
            ri, rj = rank[cand[i].layer], rank[cand[j].layer]
            if rj < ri or (rj == ri and (length[j] > length[i] or (length[j] == length[i] and j < i))):
                dead.add(i)
                break
    return [p for p in polys if not any(p is cand[i] for i in dead)], len(dead)
