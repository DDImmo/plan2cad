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
                    layer: str = "ARC-MOBILIER", hull_fill: bool = False):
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
        if long_ > 6000.0 or short < 200.0:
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
        if frac_rect >= 0.5 or (long_ <= small_max_mm and frac_rect >= 0.25):
            shape = np.vstack([box, box[:1]])
        elif (hull_fill and len(ids) >= 3 and 500.0 <= long_ <= 2800.0 and short >= 350.0
              and cv2.contourArea(cv2.convexHull(Pall.astype(np.float32))) >= 0.8 * w * h):
            shape = np.vstack([box, box[:1]])                          # amas dense de traits dont l'enveloppe est un rectangle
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


def _fit_circle(P):
    """Cercle moyen (Kasa) : (cx, cy, r, écart max) ou None."""
    x, y = P[:, 0], P[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(P))]
    try:
        sol = np.linalg.lstsq(A, x * x + y * y, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    cx, cy = sol[0], sol[1]
    r2 = sol[2] + cx * cx + cy * cy
    if r2 <= 0:
        return None
    r = float(np.sqrt(r2))
    return cx, cy, r, float(np.abs(np.hypot(x - cx, y - cy) - r).max())


def fit_arcs(polys, layers, tol_mm: float, r_mm=(500.0, 9000.0), min_span_deg: float = 25.0, max_span_deg: float = 120.0, step_deg: float = 6.0):
    """Remplace les chaînes polygonales qui épousent un cercle (coins arrondis, tourelles) par un vrai arc échantillonné :
    sur chaque tracé ouvert des calques `layers`, on cherche le plus long sous-tracé d'au moins 4 sommets dont l'écart au cercle
    ajusté reste ≤ `tol_mm`, de rayon plausible et d'ouverture ≥ `min_span_deg`. Les extrémités sont conservées (le raccord
    avec les murs droits ne bouge pas). Renvoie (liste, nb d'arcs ajustés)."""
    out, n = [], 0
    for p in polys:
        P = np.asarray(p.pts, float)
        if p.layer not in layers or p.closed or len(P) < 4:
            out.append(p)
            continue
        pieces, i, changed = [], 0, False
        while i < len(P) - 3:
            best = None
            for j in range(i + 3, len(P)):
                c = _fit_circle(P[i:j + 1])
                if c is None or c[3] > tol_mm or not (r_mm[0] <= c[2] <= r_mm[1]):
                    break
                best = (j, c)
            if best is None:
                pieces.append(P[i:i + 1]); i += 1; continue
            j, (cx, cy, r, _) = best
            a = np.unwrap(np.arctan2(P[i:j + 1, 1] - cy, P[i:j + 1, 0] - cx))
            span = abs(a[-1] - a[0])
            mono = np.all(np.diff(a) * np.sign(a[-1] - a[0]) > 0)
            if not (min_span_deg <= np.degrees(span) <= max_span_deg) or not mono:
                pieces.append(P[i:i + 1]); i += 1; continue
            m = max(2, int(np.ceil(np.degrees(span) / step_deg)))
            t = np.linspace(a[0], a[-1], m + 1)
            arc = np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]
            arc[0], arc[-1] = P[i], P[j]
            pieces.append(arc[:-1] if j < len(P) - 1 else arc)
            n += 1
            changed = True
            i = j
            if j == len(P) - 1:
                i = len(P)
        if i < len(P):
            pieces.append(P[i:])
        Q = np.vstack(pieces)
        out.append(Poly(Q, p.layer, p.closed, p.width, p.disc) if changed else p)
    return out, n


def merge_parallel(polys, layers, max_gap_mm: float = 380.0, min_overlap: float = 0.6, ang_tol: float = 3.0):
    """Fusionne les lignes de mur quasi confondues : deux segments droits parallèles distants de moins de `max_gap_mm`
    (deux faces d'un même mur, traits relevés deux fois) dont l'un est couvert à plus de `min_overlap` par l'autre :
    on garde le plus long. Renvoie (liste, nb retirés)."""
    seg = []
    for k, p in enumerate(polys):
        P = np.asarray(p.pts, float)
        if p.layer in layers and len(P) == 2 and not p.closed:
            d = P[1] - P[0]
            L = float(np.hypot(*d))
            if L >= 800:
                seg.append((k, P, L, np.degrees(np.arctan2(d[1], d[0])) % 180.0))
    dead = set()
    seg.sort(key=lambda s: s[2])                     # on traite d'abord les plus courts
    for ia, (ka, A, LA, aa) in enumerate(seg):
        u = (A[1] - A[0]) / LA
        nrm = np.array([-u[1], u[0]])
        for kb, B, LB, ab in seg[ia + 1:]:
            if kb in dead or LB < LA:
                continue
            da = abs(aa - ab)
            if min(da, 180.0 - da) > ang_tol:
                continue
            off = [float((b - A[0]) @ nrm) for b in B]
            if abs(np.mean(off)) > max_gap_mm or abs(off[0] - off[1]) > max_gap_mm * 0.5:
                continue
            t = [float((b - A[0]) @ u) for b in B]
            ov = min(LA, max(t)) - max(0.0, min(t))
            if ov >= min_overlap * LA:
                dead.add(ka)
                break
    return [p for k, p in enumerate(polys) if k not in dead], len(dead)


def tidy_furniture(polys, scale: float, facade_band_mm: float = 500.0, min_ext_mm: float = 250.0, axis_tol_deg: float = 7.0):
    """Remet le mobilier au propre :
      * un tracé de mobilier collé à la façade (≥ 70 % de sa longueur à moins de `facade_band_mm` d'un mur EXT) est la face
        intérieure de la façade épaisse, pas un meuble : → ARC-DETAIL ;
      * les fragments de moins de `min_ext_mm` d'étendue sont du bruit : → ARC-DETAIL ;
      * les tracés restants sont simplifiés (Douglas-Peucker, 0,4 mm papier) et leurs côtés presque horizontaux / verticaux
        (≤ `axis_tol_deg`, ≥ 150 mm) sont redressés.
    Renvoie (nb vers détail, nb tracés redressés)."""
    from scipy.spatial import cKDTree
    ext = [np.asarray(p.pts, float) for p in polys if p.layer == "ARC-MURS-EXT"]
    tree = None
    if ext:
        S = []
        for P in ext:
            for a, b in zip(P[:-1], P[1:]):
                n = max(1, int(np.hypot(*(b - a)) / 80.0))
                S.append(a + (b - a) * np.linspace(0, 1, n + 1)[:-1, None])
        tree = cKDTree(np.vstack(S))
    n_det = n_fix = 0
    for p in polys:
        if p.layer != "ARC-MOBILIER":
            continue
        P = np.asarray(p.pts, float)
        if len(P) < 2:
            continue
        if np.ptp(P, 0).max() < min_ext_mm:
            p.layer = "ARC-DETAIL"; n_det += 1; continue
        if tree is not None:
            seg = []
            for a, b in zip(P[:-1], P[1:]):
                n = max(1, int(np.hypot(*(b - a)) / 80.0))
                seg.append(a + (b - a) * np.linspace(0, 1, n + 1)[:-1, None])
            seg = np.vstack(seg + [P[-1:]])
            dist = tree.query(seg)[0]
            near = float((dist <= facade_band_mm).mean()) >= 0.7
            offset = (not p.closed and len(P) >= 3 and np.ptp(P, 0).max() >= 700.0 and 250.0 <= np.median(dist) <= 1100.0
                      and float(np.std(dist)) <= 110.0)             # courbe parallèle à la façade : doublage / allège, pas un meuble
            if near or offset:
                p.layer = "ARC-DETAIL"; n_det += 1; continue
        Q = P
        if len(P) >= 3 and np.ptp(P, 0).max() > 1200.0:        # sièges et petits objets ronds restent ronds
            Q = cv2.approxPolyDP(P.astype(np.float32).reshape(-1, 1, 2), 0.25 * scale, bool(p.closed)).reshape(-1, 2).astype(float)
            if len(Q) < 2:
                Q = P
        Q = Q.copy()
        m = len(Q) if p.closed else len(Q) - 1
        for i in range(m):
            j = (i + 1) % len(Q)
            d = Q[j] - Q[i]
            L = float(np.hypot(*d))
            if L < 150.0:
                continue
            ang = np.degrees(np.arctan2(abs(d[1]), abs(d[0])))
            if ang <= axis_tol_deg:
                Q[i, 1] = Q[j, 1] = (Q[i, 1] + Q[j, 1]) / 2
            elif ang >= 90 - axis_tol_deg:
                Q[i, 0] = Q[j, 0] = (Q[i, 0] + Q[j, 0]) / 2
        if len(Q) != len(P) or not np.allclose(Q, P):
            p.pts = Q; n_fix += 1
    return n_det, n_fix


def split_chairs(polys, tol_mm: float = 45.0, r_mm=(180.0, 450.0), min_span_deg: float = 200.0, layer: str = "ARC-MOBILIER",
                 circle_layer: str = "ARC-MOBILIER"):
    """Sépare les sièges ronds des tables : sur chaque tracé de mobilier, un sous-tracé d'au moins 5 sommets qui épouse un
    cercle de 18 à 45 cm de rayon sur plus de `min_span_deg` est un siège. Il devient un cercle propre ; le reste du tracé
    (la table) est conservé en tronçons. Renvoie (liste, nb de sièges)."""
    out, n = [], 0
    for p in polys:
        P = np.asarray(p.pts, float)
        if p.layer != layer or len(P) < 5:
            out.append(p)
            continue
        if p.closed:
            P = np.vstack([P, P[:1]])
        pieces, circles, i, start = [], [], 0, 0
        while i < len(P) - 4:
            best = None
            for j in range(i + 4, len(P)):
                c = _fit_circle(P[i:j + 1])
                if c is None or c[3] > tol_mm or not (r_mm[0] <= c[2] <= r_mm[1]):
                    break
                best = (j, c)
            ok = False
            if best is not None:
                j, (cx, cy, r, _) = best
                a = np.unwrap(np.arctan2(P[i:j + 1, 1] - cy, P[i:j + 1, 0] - cx))
                ok = np.degrees(abs(a[-1] - a[0])) >= min_span_deg
            if ok:
                if i - start >= 1:
                    pieces.append(P[start:i + 1])
                t = np.linspace(0, 2 * np.pi, 25)
                circles.append(np.c_[cx + r * np.cos(t), cy + r * np.sin(t)])
                start = i = j
            else:
                i += 1
        if not circles:
            out.append(p)
            continue
        if len(P) - start >= 2:
            pieces.append(P[start:])
        for Q in pieces:
            if len(Q) >= 2:
                out.append(Poly(Q, p.layer, False, p.width, p.disc))
        for C in circles:
            out.append(Poly(C, circle_layer, True, p.width, p.disc))
            n += 1
    return out, n


def reclassify_small_int(polys, max_ext_mm: float = 1300.0, axis_tol_deg: float = 8.0):
    """Nettoie les petits tracés de murs :
      * dans un tracé INT court (≥ 5 sommets, ≤ 2,5 m), le plus long sous-arc qui épouse un cercle de 0,6 à 1,2 m de rayon sur
        50–125° est un arc de porte → ARC-PORTE (le reste du tracé, par exemple le mur qui le prolonge, reste en mur) ;
        sans arc de porte, un tracé sinueux de moins de `max_ext_mm` est un meuble collé au mur → ARC-MOBILIER ;
      * un segment EXT presque horizontal/vertical (≤ `axis_tol_deg`) est redressé ; un petit segment EXT de travers (< 800 mm)
        ou minuscule (< 100 mm) n'est pas un mur → ARC-DETAIL.
    Renvoie (nouvelle liste, nb portes, nb meubles, nb façades corrigées)."""
    out = []
    n_door = n_mob = n_ext = 0
    for p in polys:
        P = np.asarray(p.pts, float)
        if p.layer == "ARC-MURS-INT" and not p.closed and len(P) >= 5 and np.ptp(P, 0).max() <= 2500.0:
            best = None
            for i in range(len(P) - 3):
                for j in range(i + 3, len(P)):
                    c = _fit_circle(P[i:j + 1])
                    if c is None or c[3] > 0.10 * c[2] or not (600.0 <= c[2] <= 1200.0):
                        break
                    a = np.unwrap(np.arctan2(P[i:j + 1, 1] - c[1], P[i:j + 1, 0] - c[0]))
                    if 50.0 <= np.degrees(abs(a[-1] - a[0])) <= 125.0:
                        L = float(np.hypot(*(P[j] - P[i])))
                        if best is None or L > best[0]:
                            best = (L, i, j)
            if best is not None and best[0] >= 0.5 * np.ptp(P, 0).max():
                _, i, j = best
                if i >= 1:
                    out.append(Poly(P[:i + 1], p.layer, False, p.width, p.disc))
                out.append(Poly(P[i:j + 1], "ARC-PORTE", False, p.width, p.disc))
                out.append(Poly(P[i:j + 1].copy(), "ARC-MURS-TRAME", False, p.width, p.disc))   # le tracé d'arc continue à fermer les pièces (couche masquée)
                if len(P) - j >= 2:
                    out.append(Poly(P[j:], p.layer, False, p.width, p.disc))
                n_door += 1
                continue
            e = np.ptp(P, 0)
            if len(P) >= 8 and e.max() <= max_ext_mm and e.min() >= 0.4 * e.max():      # forme compacte et sinueuse, pas un bout de mur bruité
                p.layer = "ARC-MOBILIER"; n_mob += 1
        elif p.layer == "ARC-MURS-EXT" and not p.closed and len(P) == 2:
            d = P[1] - P[0]
            L = float(np.hypot(*d))
            ang = np.degrees(np.arctan2(abs(d[1]), abs(d[0])))
            off = min(ang, 90.0 - ang)
            if L < 100.0 or (L < 800.0 and off > 5.0):
                p.layer = "ARC-DETAIL"; n_ext += 1
            elif 0.0 < off <= axis_tol_deg:
                Q = P.copy()
                if ang <= 45:
                    Q[:, 1] = Q[:, 1].mean()
                else:
                    Q[:, 0] = Q[:, 0].mean()
                p.pts = Q; n_ext += 1
        out.append(p)
    return out, n_door, n_mob, n_ext


def furniture_door_arcs(polys, reach_mm: float = 450.0, max_ext_mm: float = 2500.0):
    """Récupère les arcs de porte rangés en mobilier : un tracé ARC-MOBILIER de ≥ 4 sommets dont un sous-arc épouse un cercle de
    0,6–1,2 m de rayon sur 50–125° (arc + vantail) et dont une extrémité touche un mur (EXT / INT / trame) est une porte
    → ARC-PORTE (le reste du tracé reste du mobilier). Renvoie (liste, nb portes)."""
    from scipy.spatial import cKDTree
    W = []
    for p in polys:
        if p.layer in ("ARC-MURS-EXT", "ARC-MURS-INT", "ARC-MURS-TRAME"):
            P = np.asarray(p.pts, float)
            for a, b in zip(P[:-1], P[1:]):
                n = max(1, int(np.hypot(*(b - a)) / 100.0))
                W.append(a + (b - a) * np.linspace(0, 1, n + 1)[:-1, None])
    if not W:
        return polys, 0
    tree = cKDTree(np.vstack(W))
    out, n = [], 0
    for p in polys:
        P = np.asarray(p.pts, float)
        if p.layer != "ARC-MOBILIER" or p.closed or len(P) < 4 or np.ptp(P, 0).max() > max_ext_mm:
            out.append(p)
            continue
        best = None
        for i in range(len(P) - 3):
            for j in range(i + 3, len(P)):
                c = _fit_circle(P[i:j + 1])
                if c is None or c[3] > 0.08 * c[2] or not (600.0 <= c[2] <= 1200.0):
                    break
                a = np.unwrap(np.arctan2(P[i:j + 1, 1] - c[1], P[i:j + 1, 0] - c[0]))
                if not (50.0 <= np.degrees(abs(a[-1] - a[0])) <= 125.0):
                    continue
                if min(tree.query(P[i])[0], tree.query(P[j])[0]) > reach_mm:
                    continue
                L = float(np.hypot(*(P[j] - P[i])))
                if best is None or L > best[0]:
                    best = (L, i, j)
        if best is None or best[0] < 0.5 * np.ptp(P, 0).max():
            out.append(p)
            continue
        _, i, j = best
        if i >= 1:
            out.append(Poly(P[:i + 1], p.layer, False, p.width, p.disc))
        out.append(Poly(P[i:j + 1], "ARC-PORTE", False, p.width, p.disc))
        if len(P) - j >= 2:
            out.append(Poly(P[j:], p.layer, False, p.width, p.disc))
        n += 1
    return out, n


def split_square_chairs(polys, layer: str = "ARC-MOBILIER", circle_layer: str = "ARC-MOBILIER",
                        side_mm=(250.0, 750.0), angle_tol_deg: float = 30.0):
    """Sépare les sièges carrés accrochés à une table : trois côtés consécutifs formant un « U » (deux angles d'environ 90°
    dans le même sens, côtés de 25 à 75 cm, branches d'égale longueur, ouverture côté table) sont un siège. Il devient un
    rectangle propre ; le reste du tracé est conservé. Renvoie (liste, nb de sièges)."""
    out, n = [], 0
    for p in polys:
        P = np.asarray(p.pts, float)
        if p.layer != layer or p.closed or len(P) < 4:
            out.append(p)
            continue
        pieces, chairs, i, start = [], [], 0, 0
        while i <= len(P) - 4:
            a, b, c = P[i + 1] - P[i], P[i + 2] - P[i + 1], P[i + 3] - P[i + 2]
            la, lb, lc = (float(np.hypot(*v)) for v in (a, b, c))
            ok = False
            if min(la, lb, lc) >= 150.0 and side_mm[0] <= lb <= side_mm[1] and max(la, lc) <= side_mm[1]:
                def turn(u, v):
                    return np.degrees(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v))
                t1, t2 = turn(a, b), turn(b, c)
                if (t1 * t2 > 0 and abs(abs(t1) - 90) <= angle_tol_deg and abs(abs(t2) - 90) <= angle_tol_deg
                        and abs(la - lc) <= 0.4 * max(la, lc)
                        and float(np.hypot(*(P[i + 3] - P[i]))) <= 1.35 * lb):
                    ok = True
            if ok:
                if i - start >= 1:
                    pieces.append(P[start:i + 1])
                chairs.append(P[i:i + 4].copy())
                start = i = i + 3
            else:
                i += 1
        if not chairs:
            out.append(p)
            continue
        if len(P) - start >= 2:
            pieces.append(P[start:])
        for Q in pieces:
            if len(Q) >= 2:
                out.append(Poly(Q, p.layer, False, p.width, p.disc))
        for C in chairs:
            out.append(Poly(C, circle_layer, True, p.width, p.disc))
            n += 1
    return out, n


def drop_specks(polys, layers=("ARC-MOBILIER",), max_ext_mm: float = 900.0, max_len_mm: float = 1500.0, iso_mm: float = 150.0,
                tiny_mm: float = 350.0):
    """Écarte les petits traits sans sens : un tracé ouvert d'un calque de `layers`, long de moins de `tiny_mm`, ou court
    (étendue ≤ `max_ext_mm`, longueur ≤ `max_len_mm`) et isolé (aucun autre tracé à moins de `iso_mm`), passe en ARC-DETAIL.
    Renvoie le nombre de traits écartés."""
    from scipy.spatial import cKDTree
    S, own = [], []
    for k, p in enumerate(polys):
        if p.layer in ("ARC-TEXTE", "Z-TEXTE-NON-LU", "ARC-DETAIL"):
            continue
        P = np.asarray(p.pts, float)
        for a, b in zip(P[:-1], P[1:]):
            n = max(1, int(np.hypot(*(b - a)) / 100.0))
            q = a + (b - a) * np.linspace(0, 1, n + 1)[:, None]
            S.append(q); own += [k] * len(q)
    if not S:
        return 0
    A, own = np.vstack(S), np.array(own)
    tree = cKDTree(A)
    n = 0
    for k, p in enumerate(polys):
        if p.layer not in layers or p.closed:
            continue
        P = np.asarray(p.pts, float)
        L = float(np.hypot(*(P[1:] - P[:-1]).T).sum())
        if L < tiny_mm:
            p.layer = "ARC-DETAIL"; n += 1; continue
        if L <= max_len_mm and np.ptp(P, 0).max() <= max_ext_mm:
            near = set()
            for q in P:
                for i in tree.query_ball_point(q, iso_mm):
                    if own[i] != k:
                        near.add(int(own[i]))
            if not near:
                p.layer = "ARC-DETAIL"; n += 1
    return n


def drop_odd_door_strokes(polys):
    """Un tracé ARC-PORTE de ≥ 3 sommets qui n'est pas un arc de battant (pas de cercle de 0,4 à 1,4 m de rayon, écart > 12 %
    du rayon) est un trait parasite : → ARC-DETAIL. Les segments d'ouverture à 2 sommets ne sont jamais touchés."""
    n = 0
    for p in polys:
        P = np.asarray(p.pts, float)
        if p.layer != "ARC-PORTE" or len(P) < 3 or p.closed:
            continue
        ok = False
        for i in range(len(P) - 2):                      # un sous-arc de ≥ 3 sommets (l'arc, hors vantail) suffit à garder le tracé
            for j in range(i + 2, len(P)):
                c = _fit_circle(P[i:j + 1])
                if c is None or c[3] > 0.12 * c[2] or not (400.0 <= c[2] <= 1400.0):
                    break
                if float(np.hypot(*(P[j] - P[i]))) >= 0.45 * np.ptp(P, 0).max():
                    ok = True
            if ok:
                break
        if not ok:
            p.layer = "ARC-DETAIL"; n += 1
    return n


def drop_irregular(polys, layers=("ARC-MOBILIER",), straight_tol_mm: float = 60.0, circle_rel: float = 0.06,
                   axis_tol_deg: float = 4.0, min_seg_mm: float = 150.0):
    """Écarte les tracés qui ne sont ni droits ni arrondis, donc des artefacts de numérisation : un tracé ouvert de `layers`
    est conservé s'il est (a) quasi droit (écart à sa corde ≤ `straight_tol_mm`), (b) un arc de cercle (écart ≤ `circle_rel`·r),
    ou (c) rectiligne (tous les côtés de plus de `min_seg_mm` à ≤ `axis_tol_deg` des axes, ou sur une même direction dominante).
    Sinon → ARC-DETAIL (jamais effacé : le calque reste récupérable). Renvoie le nombre de tracés écartés."""
    n = 0
    for p in polys:
        P = np.asarray(p.pts, float)
        if p.layer not in layers or p.closed or len(P) < 3:
            continue
        chord = P[-1] - P[0]
        Lc = float(np.hypot(*chord))
        if Lc > 1e-6:
            u = chord / Lc
            dev = float(np.abs((P - P[0]) @ np.array([-u[1], u[0]])).max())
        else:
            dev = float(np.ptp(P, 0).max())
        if dev <= straight_tol_mm:
            continue
        c = _fit_circle(P)
        if c is not None and 150.0 <= c[2] <= 9000.0 and c[3] <= circle_rel * c[2]:
            continue
        d = P[1:] - P[:-1]
        L = np.hypot(*d.T)
        long_ = L >= min_seg_mm
        if long_.sum() >= 1:
            ang = np.degrees(np.arctan2(np.abs(d[long_, 1]), np.abs(d[long_, 0])))
            if np.all((ang <= axis_tol_deg) | (ang >= 90.0 - axis_tol_deg)) and L[~long_].sum() <= 0.25 * L.sum():
                continue
        p.layer = "ARC-DETAIL"; n += 1
    return n


def join_chains(polys, layers, tol_mm: float = 80.0, max_turn_deg: float = 50.0):
    """Recolle bout à bout les tracés ouverts d'un même calque dont les extrémités coïncident (à `tol_mm`) et dont la jonction est
    douce (virage ≤ `max_turn_deg`) : un coin arrondi découpé en plusieurs morceaux redevient une seule chaîne, sur laquelle on
    peut ajuster un arc. Au moins un des deux morceaux doit avoir ≥ 3 sommets (deux murs droits ne sont jamais recollés).
    Renvoie (liste, nb de jonctions)."""
    def turn(a, b, c):
        u, v = b - a, c - b
        nu, nv = np.hypot(*u), np.hypot(*v)
        if nu < 1e-6 or nv < 1e-6:
            return 0.0
        return abs(np.degrees(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v)))

    items = [(p, np.asarray(p.pts, float)) for p in polys]
    cand = [k for k, (p, P) in enumerate(items) if p.layer in layers and not p.closed and len(P) >= 2]
    used, n_join, newp = set(), 0, {}
    chains = {k: items[k][1] for k in cand}
    ends_changed = True
    while ends_changed:
        ends_changed = False
        keys = [k for k in chains if k not in used]
        for ka in keys:
            if ka in used:
                continue
            A = chains[ka]
            for kb in keys:
                if kb == ka or kb in used:
                    continue
                B = chains[kb]
                if len(A) < 3 and len(B) < 3:
                    continue
                if items[ka][0].layer != items[kb][0].layer:
                    continue
                for ra, rb in ((False, False), (False, True), (True, False), (True, True)):
                    a = A[::-1] if ra else A
                    b = B[::-1] if rb else B
                    if np.hypot(*(a[-1] - b[0])) <= tol_mm and len(a) >= 2 and len(b) >= 2 and turn(a[-2], a[-1], b[1]) <= max_turn_deg:
                        chains[ka] = np.vstack([a, b[1:]])
                        used.add(kb)
                        n_join += 1
                        ends_changed = True
                        break
                if ends_changed:
                    break
            if ends_changed:
                break
    out = []
    for k, (p, P) in enumerate(items):
        if k in used:
            continue
        if k in chains and len(chains[k]) != len(P):
            out.append(Poly(chains[k], p.layer, False, p.width, p.disc))
        else:
            out.append(p)
    return out, n_join
