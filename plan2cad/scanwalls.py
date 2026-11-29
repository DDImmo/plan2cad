"""Trame des murs d'un SCAN : longs traits droits (horizontaux / verticaux) de l'image, au centre des murs à double trait.

La vectorisation par squelette fragmente les murs d'un scan (traits irréguliers, bouts manquants) : les pièces ne se
ferment pas et les métrés en trouvent trop peu. Les longs traits droits de l'image, eux, sont continus. On les ajoute
comme calque à part (ARC-MURS-TRAME) ; ils servent aux métrés et se masquent d'un clic dans le logiciel de CAO."""
from __future__ import annotations

import cv2
import numpy as np

LAYER = "ARC-MURS-TRAME"


def long_wall_segments(ink: np.ndarray, mm_px: float, min_mm: float = 6.0, pair_mm: float = 4.5):
    """Segments (x0, y0, x1, y1) en px : un par trait long. Les deux traits d'un mur à double trait (écart ≤ pair_mm)
    sont fondus en un seul segment central."""
    L = max(15, int(round(min_mm / mm_px)))
    g = max(3, int(round(pair_mm / mm_px)) | 1)
    segs = []
    for horiz in (True, False):
        ker = cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1) if horiz else (1, L))
        m = cv2.morphologyEx(ink, cv2.MORPH_OPEN, ker)
        fuse = cv2.getStructuringElement(cv2.MORPH_RECT, (1, g) if horiz else (g, 1))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, fuse)                 # fond les deux traits d'un double trait
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            x, y, w, h = st[i, :4]
            if horiz and w >= L and w >= 2 * h:
                segs.append((x, y + h / 2.0, x + w, y + h / 2.0))
            elif not horiz and h >= L and h >= 2 * w:
                segs.append((x + w / 2.0, y, x + w / 2.0, y + h))
    return segs


def extend_to_neighbours(segs, max_px: float, tol_px: float = 6.0):
    """Recrée un bord absent : un bout de mur libre (aucun autre mur ne le touche) est prolongé, dans sa direction, jusqu'au
    premier mur perpendiculaire rencontré à moins de `max_px`. Ne relie pas deux murs alignés (ça fermerait les portes)."""
    segs = [list(map(float, s)) for s in segs]
    H = [s for s in segs if abs(s[1] - s[3]) < 1e-6]
    V = [s for s in segs if abs(s[0] - s[2]) < 1e-6]

    def touched(px, py, own):
        for s in segs:
            if s is own:
                continue
            if min(s[0], s[2]) - tol_px <= px <= max(s[0], s[2]) + tol_px and min(s[1], s[3]) - tol_px <= py <= max(s[1], s[3]) + tol_px:
                return True
        return False

    for s in H:
        y = s[1]
        for end, sign in ((0, -1), (2, 1)):
            x = s[end]
            if touched(x, y, s):
                continue
            best = None
            for v in V:
                vx = v[0]
                if min(v[1], v[3]) - tol_px <= y <= max(v[1], v[3]) + tol_px and 0 < sign * (vx - x) <= max_px:
                    if best is None or abs(vx - x) < abs(best - x):
                        best = vx
            if best is not None:
                s[end] = best
    for s in V:
        x = s[0]
        for end, sign in ((1, -1), (3, 1)):
            y = s[end]
            if touched(x, y, s):
                continue
            best = None
            for h in H:
                hy = h[1]
                if min(h[0], h[2]) - tol_px <= x <= max(h[0], h[2]) + tol_px and 0 < sign * (hy - y) <= max_px:
                    if best is None or abs(hy - y) < abs(best - y):
                        best = hy
            if best is not None:
                s[end] = best
    return [tuple(s) for s in segs]


def snap_walls(polys, segs_mm, tol_mm: float):
    """Redresse les murs tremblants du scan : chaque sommet d'un mur proche (≤ tol) d'un segment de la trame est ramené
    sur ce segment ; les sommets alignés qui en résultent sont supprimés. Renvoie le nombre de murs modifiés."""
    import numpy as np
    S = np.asarray(segs_mm, float)
    if not len(S):
        return 0
    horiz = np.abs(S[:, 1] - S[:, 3]) < 1e-6
    n = 0
    for p in polys:
        if p.layer not in ("ARC-MURS-INT", "ARC-MURS-EXT") or len(p.pts) < 2:
            continue
        pts = np.asarray(p.pts, float).copy()
        moved = False
        for i, (x, y) in enumerate(pts):
            best, bd = None, tol_mm
            for s, hz in zip(S, horiz):
                if hz:
                    if min(s[0], s[2]) - tol_mm <= x <= max(s[0], s[2]) + tol_mm and abs(y - s[1]) < bd:
                        best, bd = (x, s[1]), abs(y - s[1])
                else:
                    if min(s[1], s[3]) - tol_mm <= y <= max(s[1], s[3]) + tol_mm and abs(x - s[0]) < bd:
                        best, bd = (s[0], y), abs(x - s[0])
            if best is not None:
                pts[i] = best
                moved = True
        if not moved:
            continue
        keep = [0]
        for i in range(1, len(pts) - 1):
            a, b, c = pts[keep[-1]], pts[i], pts[i + 1]
            if np.hypot(*(b - a)) < 1e-6:
                continue
            cr = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            if cr > 1e-6 * max(1.0, np.hypot(*(c - a)) ** 2) and cr / max(np.hypot(*(c - a)), 1e-9) > 1.0:
                keep.append(i)
        keep.append(len(pts) - 1)
        newp = pts[keep]
        if len(newp) >= 2:
            p.pts = newp
            n += 1
    return n


def _reversals(P) -> int:
    """Nombre d'inversions du sens de rotation le long du tracé : 0 pour un arc (il tourne toujours du même côté), ≥ 2 pour un
    zigzag. Évite de prendre un coin de façade arrondi pour du bruit."""
    import numpy as np
    d = np.diff(np.asarray(P, float), axis=0)
    cr = d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0]
    sg = np.sign(cr[np.abs(cr) > 1e-6 * max(1.0, np.abs(cr).max())])
    return int((np.diff(sg) != 0).sum()) if len(sg) > 1 else 0


def demote_non_walls(polys, segs_mm, tol_mm: float, swing_mm=(), min_share: float = 0.5):
    """Sépare mobilier et murs sur un scan : un « mur intérieur » qui ne suit pas la trame des longs traits droits (moins de
    `min_share` de sa longueur à moins de `tol_mm` d'un segment) n'est pas un mur. S'il se trouve dans le disque de
    balayage d'une porte détectée (cx, cy, r en mm) c'est un arc de battant -> ARC-PORTE, sinon ARC-MOBILIER.
    Les murs extérieurs ne sont pas touchés (façades arrondies). Renvoie (nb mobilier, nb arcs de porte)."""
    import numpy as np
    from scipy.spatial import cKDTree
    S = np.asarray(segs_mm, float)
    if not len(S):
        return 0, 0
    pts = []
    for x0, y0, x1, y1 in S:
        n = max(2, int(np.hypot(x1 - x0, y1 - y0) / (tol_mm / 2.0)))
        t = np.linspace(0, 1, n + 1)
        pts.append(np.stack([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t], axis=1))
    tree = cKDTree(np.vstack(pts))
    nm = nd = 0
    for p in polys:
        if p.layer != "ARC-MURS-INT" or len(p.pts) < 2:
            continue
        P = np.asarray(p.pts, float)
        dense = []
        for a, b in zip(P[:-1], P[1:]):
            L = float(np.hypot(*(b - a)))
            n = max(1, int(L / (tol_mm / 2.0)))
            t = np.linspace(0, 1, n + 1)[:-1]
            dense.append(np.stack([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t], axis=1))
        dense.append(P[-1:])
        D = np.vstack(dense)
        share = float((tree.query(D)[0] <= tol_mm).mean())
        seg_len = float(np.hypot(*np.diff(P, axis=0).T).sum())
        chord = float(np.ptp(P, axis=0).max())
        if share >= min_share:
            # tracé en zigzag collé à un mur (squelette d'un double trait mal résolu) : du bruit, pas un mur
            if len(P) >= 6 and chord < 3000.0 and seg_len > 1.35 * max(chord, 1.0) and _reversals(P) >= 2:
                p.layer = "ARC-DETAIL"
                nm += 1
            continue
        in_door = False
        for cx, cy, r in swing_mm:
            if (np.hypot(D[:, 0] - cx, D[:, 1] - cy) <= 1.2 * r).mean() >= 0.7:
                in_door = True
                break
        if in_door:
            p.layer = "ARC-PORTE"
            nd += 1
        else:
            p.layer = "ARC-MOBILIER"
            nm += 1
    return nm, nd


def keep_networks(segs, min_len_px: float, tol_px: float = 8.0):
    """Ne garde que les blocs de segments connectés dont la longueur totale ≥ min_len_px : les murs forment un réseau, une
    table ou une armoire (quelques traits isolés) non."""
    n = len(segs)
    par = list(range(n))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for i in range(n):
        a = segs[i]
        for j in range(i + 1, n):
            b = segs[j]
            if (min(a[0], a[2]) - tol_px <= max(b[0], b[2]) and min(b[0], b[2]) - tol_px <= max(a[0], a[2])
                    and min(a[1], a[3]) - tol_px <= max(b[1], b[3]) and min(b[1], b[3]) - tol_px <= max(a[1], a[3])):
                par[f(i)] = f(j)
    tot = {}
    for i, s in enumerate(segs):
        tot[f(i)] = tot.get(f(i), 0.0) + abs(s[2] - s[0]) + abs(s[3] - s[1])
    return [s for i, s in enumerate(segs) if tot[f(i)] >= min_len_px]


def door_arc_polys(polys, scale: float, layers=("ARC-MURS-INT", "ARC-MOBILIER", "ARC-DETAIL"), segs_mm=None, hinge_tol_mm: float = 400.0):
    """Passe en ARC-PORTE les tracés qui sont un arc de cercle de battant : rayon 0,5 à 1,3 m, ouverture ≤ 110°, ajustement
    serré (rms ≤ 6 % du rayon). Les tables rondes (360°) et les petits arcs de mobilier ne passent pas. Si `segs_mm` (trame
    des murs) est donné, le centre de l'arc (la charnière) doit être sur un mur : les arcs de chaises n'y sont pas."""
    import numpy as np
    from scipy.spatial import cKDTree
    tree = None
    if segs_mm is not None and len(segs_mm):
        pts_ = []
        for x0, y0, x1, y1 in segs_mm:
            m_ = max(2, int(np.hypot(x1 - x0, y1 - y0) / 100.0))
            t_ = np.linspace(0, 1, m_ + 1)
            pts_.append(np.stack([x0 + (x1 - x0) * t_, y0 + (y1 - y0) * t_], axis=1))
        tree = cKDTree(np.vstack(pts_))
    n = 0
    for p in polys:
        if p.layer not in layers or len(p.pts) < 4:
            continue
        P = np.asarray(p.pts, float)
        if np.ptp(P, axis=0).max() < 400:
            continue
        A = np.c_[2 * P, np.ones(len(P))]
        b = (P ** 2).sum(1)
        try:
            sol = np.linalg.lstsq(A, b, rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        c = sol[:2]
        r = float(np.sqrt(max(sol[2] + c @ c, 0.0)))
        if not (500.0 <= r <= 1300.0):
            continue
        res = np.hypot(*(P - c).T) - r
        if float(np.sqrt((res ** 2).mean())) > 0.06 * r:
            continue
        ang = np.unwrap(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))
        span = abs(float(np.degrees(ang[-1] - ang[0])))
        if tree is not None and tree.query(c)[0] > hinge_tol_mm:
            continue
        if 40.0 <= span <= 110.0 and abs(np.degrees(np.diff(ang))).max() < 60:
            p.layer = "ARC-PORTE"
            n += 1
    return n


def tag_envelope(polys, tol_mm: float = 450.0, share: float = 0.6, px_mm: float = 100.0):
    """Façade d'après la GÉOMÉTRIE : emprise du bâtiment (tous les murs, comblés puis vidés de l'extérieur) ; un mur dont
    au moins `share` des points est à moins de `tol_mm` du contour extérieur est ARC-MURS-EXT, même arrondi (coins en
    quart de cercle). Remplace la seule règle « tracé le plus épais ». Renvoie le nombre de murs passés en façade."""
    import cv2
    import numpy as np
    W_L = ("ARC-MURS-INT", "ARC-MURS-EXT", "ARC-MURS-TRAME")
    ws = [p for p in polys if p.layer in W_L and len(p.pts) >= 2]
    if len(ws) < 6:
        return 0
    allp = np.vstack([np.asarray(p.pts, float) for p in ws])
    lo = allp.min(0) - 2000.0
    hi = allp.max(0) + 2000.0
    Wp, Hp = (np.ceil((hi - lo) / px_mm)).astype(int)
    if Wp * Hp > 25_000_000:
        return 0
    img = np.zeros((Hp, Wp), np.uint8)
    tpx = lambda P: np.round((np.asarray(P, float) - lo) / px_mm).astype(np.int32)
    for p in ws:
        cv2.polylines(img, [tpx(p.pts)], bool(p.closed), 255, 3)
    k = int(round(2400.0 / px_mm)) | 1                 # comble les baies de façade (portes, fenêtres ≤ 2,4 m)
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cs, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 0
    foot = np.zeros_like(img)
    cv2.drawContours(foot, [max(cs, key=cv2.contourArea)], -1, 1, -1)     # emprise = contour EXTÉRIEUR de la plus grande masse
    e = int(round(tol_mm / px_mm)) * 2 + 1
    band = (foot > 0) & (cv2.erode(foot, np.ones((e, e), np.uint8)) == 0)
    n = 0
    for p in ws:
        if p.layer == "ARC-MURS-TRAME":
            continue
        P = np.asarray(p.pts, float)
        dense = [P[:1]]
        for a, b in zip(P[:-1], P[1:]):
            m = max(1, int(np.hypot(*(b - a)) / px_mm))
            t = np.linspace(0, 1, m + 1)[1:]
            dense.append(a + (b - a) * t[:, None])
        q = tpx(np.vstack(dense))
        q[:, 0] = np.clip(q[:, 0], 0, Wp - 1)
        q[:, 1] = np.clip(q[:, 1], 0, Hp - 1)
        if band[q[:, 1], q[:, 0]].mean() >= share and p.layer != "ARC-MURS-EXT":
            p.layer = "ARC-MURS-EXT"
            n += 1
    return n


def drop_stubs(polys, min_len_mm: float = 800.0):
    """Petits fragments de « mur intérieur » (moins de 0,8 m de tracé cumulé) : bruit du squelette -> ARC-DETAIL."""
    import numpy as np
    n = 0
    for p in polys:
        if p.layer == "ARC-MURS-INT" and len(p.pts) >= 2:
            P = np.asarray(p.pts, float)
            if float(np.hypot(*np.diff(P, axis=0).T).sum()) < min_len_mm:
                p.layer = "ARC-DETAIL"
                n += 1
    return n
