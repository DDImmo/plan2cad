"""Métrés : murs -> pièces -> surfaces, périmètres, ouvertures.

Entrée : un DXF produit par plan2cad (mm réels). Les murs sont les faces du calque ARC-MURS-INT (+ fenêtres) ; les
portes et passages fermés par les segments d'ouverture du calque ARC-PORTE ; le reste (mobilier, cotes) est ignoré.

Méthode (raster, sans dépendance) :
  1. les faces de murs sont tracées sur une grille (10 mm/px par défaut) puis « fermées » (fermeture morphologique) : l'épaisseur
     d'un mur en double trait devient pleine, sans qu'il faille connaître son épaisseur ;
  2. les segments d'ouverture des portes ferment les passages ;
  3. les composantes connexes de l'espace libre sont les pièces ; celles qui touchent le bord de la grille (extérieur) sont écartées ;
  4. surface nette (face intérieure des murs), périmètre, contour, nombre de portes / fenêtres, libellé lu dans la pièce ;
  5. si un libellé « 5,27 m² » figure sur le plan, il est comparé à la surface calculée : c'est le contrôle de justesse.

Limites assumées : la fermeture arrondit légèrement les angles rentrants des pièces (≈ 7 cm de périmètre en moins par angle droit,
< 0,02 m² de surface) ; un espace ouvert sans mur ni porte (open space qui communique largement avec un couloir) forme UNE pièce avec lui ;
la surface est celle de l'espace libre, mobilier compris (comme un métré de surface utile).
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np

WALL_LAYERS = ("ARC-MURS-INT", "ARC-MURS-EXT", "ARC-MURS-TRAME")
MIN_WALL_MM = 600.0
SMALL_UNLABELLED_M2 = 1.0     # sous ce seuil, une zone sans surface écrite n'est pas comptée comme pièce
FURNITURE_MAX_M2 = 3.5        # une zone fermée plus petite, sans porte et adossée à une seule pièce est du mobilier
CUT_LAYERS = ("ARC-MOBILIER", "ARC-DETAIL")      # traits pouvant être un mur manquant (découpe automatique d'une pièce trop grande)
MERGE_MAX_M2 = 8.0                                 # taille max d'une zone sans libellé rendue à la pièce voisine trop petite
WINDOW_LAYER = "ARC-FENETRE"
DOOR_LAYER = "ARC-PORTE"

_AREA_RE = re.compile(r"(\d{1,4}(?:[.,]\d{1,2})?)\s*m\s*[²2?^'’]", re.I)


def printed_area(s: str):
    """« 5,27 m² » -> 5.27 ; None si le texte n'est pas une surface."""
    m = _AREA_RE.search(s or "")
    return float(m.group(1).replace(",", ".")) if m else None


def _draw(img, pts, closed, px, org, thick=1):
    q = np.round((np.asarray(pts, float) - org) / px).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [q], closed, 255, thick, cv2.LINE_8)


def compute_rooms(ents, texts=(), px_mm: float = 10.0, wall_gap_mm: float = 320.0, min_room_m2: float = 0.4,
                  wall_layers=WALL_LAYERS, door_layer=DOOR_LAYER, window_layer=WINDOW_LAYER):
    """ents : sortie de dxf.read_dxf ; texts : [dict(s, pos, height, angle)].
    Renvoie (pièces, infos). Chaque pièce : id, surface_m2, perimetre_m, contour (mm), portes, fenetres, libelle, surface_lue_m2, ecart_pct."""
    walls = [e for e in ents if e["type"] == "poly" and (e["layer"] in wall_layers or e["layer"] == window_layer)]
    # petits tracés isolés dans les murs (vasques, cuvettes, poteaux de 30 cm) : appareils, pas des cloisons ; ils grignotaient
    # les petites pièces (WC de 5 m² mesurés 3 m²). Les poteaux structurels du calque EXT sont gardés.
    walls = [e for e in walls if e["layer"] != "ARC-MURS-INT" or float(np.ptp(np.asarray(e["pts"]), axis=0).max()) >= MIN_WALL_MM]
    doors = [e for e in ents if e["type"] == "poly" and e["layer"] == door_layer and len(e["pts"]) == 2]
    wins = [e for e in ents if e["type"] == "poly" and e["layer"] == window_layer]
    if not walls:
        return [], dict(erreur="aucun mur (calque %s) dans le DXF" % "/".join(wall_layers))
    allp = np.vstack([e["pts"] for e in walls])
    margin = 1500.0
    org = allp.min(0) - margin
    size = np.ceil((allp.max(0) + margin - org) / px_mm).astype(int)
    W, H = int(size[0]), int(size[1])

    wall = np.zeros((H, W), np.uint8)
    for e in walls:
        _draw(wall, e["pts"], e["closed"], px_mm, org)
    k = int(round(wall_gap_mm / px_mm)) | 1
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    wall_closed = cv2.morphologyEx(wall, cv2.MORPH_CLOSE, kern)
    sealed = wall_closed.copy()
    for e in doors:
        _draw(sealed, e["pts"], False, px_mm, org, thick=3)
    free = (sealed == 0).astype(np.uint8)
    r = max(1, int(round(100.0 / px_mm)))                                     # coupe les filets < 20 cm (fins de mur ouverts)
    free = cv2.morphologyEx(free, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)

    areas_txt = [(printed_area(t["s"]), np.asarray(t["pos"], float)) for t in texts if printed_area(t["s"]) is not None]

    # pièce trop grande par rapport à sa surface écrite : un mur manque (tracé pris pour du mobilier ou du détail). On essaie, comme
    # cloison, chaque trait droit H/V de ces calques prolongé jusqu'aux murs ; on garde celui qui rapproche le plus la pièce de sa
    # surface écrite, seulement si l'écart tombe sous 30 %.
    n_cuts = 0
    cut_txt = []
    if areas_txt:
        cands = []
        for e in ents:
            if e["type"] == "poly" and e["layer"] in CUT_LAYERS:
                P = np.asarray(e["pts"], float)
                for p0, p1 in zip(P[:-1], P[1:]):
                    d = p1 - p0
                    L = float(np.hypot(*d))
                    if L >= 1000.0:
                        ang = np.degrees(np.arctan2(abs(d[1]), abs(d[0])))
                        if ang <= 6.0 or ang >= 84.0:
                            cands.append((p0, p1, ang <= 6.0))
        extra = []
        def _px(p):
            return np.array([(p[0] - org[0]) / px_mm, (p[1] - org[1]) / px_mm])
        def _reach(pt, step, hit, lim=int(15000 / px_mm)):
            q = pt.copy()
            for _ in range(lim):
                q = q + step
                xi, yi = int(round(q[0])), int(round(q[1]))
                if not (0 <= xi < W and 0 <= yi < H) or sealed[yi, xi] != 0:
                    return q
            return q
        cut_txt = []
        done_lbl = set()
        for _it in range(3):
            changed = False
            for i in range(1, n):
                x, y, w, h, npx = stats[i]
                if i in done_lbl or x == 0 or y == 0 or x + w >= W or y + h >= H:
                    continue
                A = npx * px_mm * px_mm / 1e6
                inside_txt = [(a_, p) for a_, p in areas_txt if 0 <= int(round(_px(p)[1])) < H and 0 <= int(round(_px(p)[0])) < W
                              and lab[int(round(_px(p)[1])), int(round(_px(p)[0]))] == i]
                if len(inside_txt) != 1:
                    continue
                P_, tp = inside_txt[0]
                if A < 1.6 * P_ or A - P_ < 6.0:
                    continue
                mask = (lab == i).astype(np.uint8)
                tpx = _px(tp)
                best = None
                for p0, p1, horiz in cands:
                    a0, a1 = _px(p0), _px(p1)
                    mid = (a0 + a1) / 2
                    xm, ym = int(round(mid[0])), int(round(mid[1]))
                    if not (0 <= xm < W and 0 <= ym < H) or lab[ym, xm] != i:
                        continue
                    d = np.array([1.0, 0.0]) if horiz else np.array([0.0, 1.0])
                    e0, e1 = _reach(mid, -d, True), _reach(mid, d, True)
                    m2 = mask.copy()
                    cv2.line(m2, (int(round(e0[0])), int(round(e0[1]))), (int(round(e1[0])), int(round(e1[1]))), 0, 3)
                    nn, l2, st2, _c = cv2.connectedComponentsWithStats(m2, connectivity=4)
                    tl = l2[int(round(tpx[1])), int(round(tpx[0]))]
                    if tl == 0:
                        continue
                    A2 = st2[tl][4] * px_mm * px_mm / 1e6
                    err = abs(A2 - P_) / P_
                    if A2 < 0.9 * A and (best is None or err < best[0]):
                        best = (err, e0, e1)
                if best is not None and best[0] <= 0.30:
                    extra.append((best[1], best[2]))
                    cut_txt.append(np.asarray(tp, float))
                    changed = True
                    done_lbl.add(i)
                    cv2.line(sealed, (int(round(best[1][0])), int(round(best[1][1]))), (int(round(best[2][0])), int(round(best[2][1]))), 255, 3)
            if not changed:
                break
            free = (sealed == 0).astype(np.uint8)
            free = cv2.morphologyEx(free, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
            n, lab, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
            done_lbl = set()
        n_cuts = len(extra)

    rooms = []
    for i in range(1, n):
        x, y, w, h, npx = stats[i]
        if x == 0 or y == 0 or x + w >= W or y + h >= H:                      # touche le bord : extérieur
            continue
        mask = (lab == i).astype(np.uint8)
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        per_px = cv2.arcLength(c, True)
        # la ligne de mur (1 px) mord d'un demi-pixel dans la pièce : on le rend à la surface
        area_m2 = (npx + 0.5 * per_px) * px_mm * px_mm / 1e6
        if area_m2 < min_room_m2:
            continue
        ap = cv2.approxPolyDP(c, 0.6, True).reshape(-1, 2).astype(float)
        poly_mm = ap * px_mm + org
        rooms.append(dict(label=i, area=area_m2, per=per_px * px_mm / 1000.0, poly=poly_mm, mask=mask, bbox=(x, y, w, h)))

    # mobilier pris pour une pièce (table dont le contour est fermé par des traits) : petite zone SANS porte dont tous les
    # voisins sont une seule et même pièce -> elle est rendue à cette pièce (surface ajoutée), au lieu de compter à part
    by_label = {rm["label"]: rm for rm in rooms}
    dpts = [np.asarray(e["pts"]).mean(0) for e in doors]
    reach0 = int(round(250.0 / px_mm))
    def _has_door(rm, ring, x0, y0):
        for c_ in dpts:
            px_ = int(round((c_[0] - org[0]) / px_mm)) - x0
            py_ = int(round((c_[1] - org[1]) / px_mm)) - y0
            if 0 <= px_ < ring.shape[1] and 0 <= py_ < ring.shape[0] and ring[py_, px_] > 0:
                return True
        return False

    info_nb = {}
    for rm in rooms:
        x, y, w, h = rm["bbox"]
        pad = reach0 + 2
        x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), min(x + w + pad, W), min(y + h + pad, H)
        ring = cv2.dilate(rm["mask"][y0:y1, x0:x1], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach0 + 1, 2 * reach0 + 1)))
        ids = {int(v) for v in np.unique(lab[y0:y1, x0:x1][ring > 0])} - {0, rm["label"]}
        info_nb[rm["label"]] = (ids, rm["area"] < FURNITURE_MAX_M2 and not _has_door(rm, ring, x0, y0))
    cand = {l for l, (_i, c) in info_nb.items() if c}
    merged = set()
    for l in sorted(cand, key=lambda l: by_label[l]["area"]):
        ids = info_nb[l][0]
        if any(i not in by_label for i in ids):          # touche l'extérieur ou un résidu : pas du mobilier
            continue
        bigs = [i for i in ids if i not in cand]
        if len(bigs) == 1:
            by_label[bigs[0]]["area"] += by_label[l]["area"]
            merged.add(l)
    rooms = [rm for rm in rooms if rm["label"] not in merged]

    # pièce plus PETITE que sa surface écrite : un faux mur (trait de façade, allège) la sépare d'une zone voisine sans libellé.
    # On lui rend ce voisin (un ou deux, de moins de MERGE_MAX_M2 chacun) si la somme tombe à moins de 15 % de la surface écrite
    # et améliore l'écart d'au moins 10 points.
    def _stated_of(rm):
        v = []
        for a_, p in areas_txt:
            xi = int(round((p[0] - org[0]) / px_mm)); yi = int(round((p[1] - org[1]) / px_mm))
            if 0 <= xi < W and 0 <= yi < H and lab[yi, xi] == rm["label"]:
                v.append(a_)
        return v
    n_fus = 0
    if areas_txt:
        import itertools
        by_label = {rm["label"]: rm for rm in rooms}
        stated_by = {rm["label"]: _stated_of(rm) for rm in rooms}
        gone = set()
        for rm in sorted(rooms, key=lambda r: r["area"]):
            st_ = stated_by[rm["label"]]
            if len(st_) != 1 or rm["label"] in gone or rm["area"] >= 0.75 * st_[0]:
                continue
            P_ = st_[0]
            x, y, w, h = rm["bbox"]
            pad = reach0 + 2
            x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), min(x + w + pad, W), min(y + h + pad, H)
            ring = cv2.dilate(rm["mask"][y0:y1, x0:x1], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach0 + 1, 2 * reach0 + 1)))
            ids = [int(v) for v in np.unique(lab[y0:y1, x0:x1][ring > 0]) if int(v) in by_label and int(v) not in (rm["label"],) and int(v) not in gone]
            ids = [i for i in ids if not stated_by[i] and by_label[i]["area"] <= MERGE_MAX_M2]
            err0 = abs(rm["area"] - P_) / P_
            best = None
            for k in (1, 2):
                for sub in itertools.combinations(ids, k):
                    A2 = rm["area"] + sum(by_label[i]["area"] for i in sub)
                    e2 = abs(A2 - P_) / P_
                    if e2 <= 0.15 and err0 - e2 >= 0.10 and (best is None or e2 < best[0]):
                        best = (e2, sub)
            if best is None:
                continue
            rm["auto"] = "fusionnée avec %d zone(s) voisine(s) sans libellé" % len(best[1])
            for i in best[1]:
                rm["area"] += by_label[i]["area"]
                rm["mask"] = cv2.bitwise_or(rm["mask"], by_label[i]["mask"])
                gone.add(i)
            cm = cv2.morphologyEx(rm["mask"], cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach0 + 1, 2 * reach0 + 1)))
            cs, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cs:
                c = max(cs, key=cv2.contourArea)
                rm["poly"] = cv2.approxPolyDP(c, 0.6, True).reshape(-1, 2).astype(float) * px_mm + org
                rm["per"] = cv2.arcLength(c, True) * px_mm / 1000.0
            n_fus += 1
        rooms = [rm for rm in rooms if rm["label"] not in gone]

    out = []
    dm = [(np.asarray(e["pts"]).mean(0), float(np.hypot(*(e["pts"][1] - e["pts"][0])))) for e in doors]
    wm = [np.asarray(e["pts"]).mean(0) for e in wins]
    reach = int(round(250.0 / px_mm))
    for rm in sorted(rooms, key=lambda r: (-r["poly"][:, 1].mean() // 1000, r["poly"][:, 0].mean())):
        x, y, w, h = rm["bbox"]
        pad = reach + 2
        x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), min(x + w + pad, W), min(y + h + pad, H)
        near = cv2.dilate(rm["mask"][y0:y1, x0:x1], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1)))

        def touches(p):
            px_ = int(round((p[0] - org[0]) / px_mm)) - x0
            py_ = int(round((p[1] - org[1]) / px_mm)) - y0
            return 0 <= px_ < near.shape[1] and 0 <= py_ < near.shape[0] and near[py_, px_] > 0

        def inside(p):
            px_ = int(round((p[0] - org[0]) / px_mm))
            py_ = int(round((p[1] - org[1]) / px_mm))
            return 0 <= px_ < W and 0 <= py_ < H and lab[py_, px_] == rm["label"]

        nd = sum(1 for c_, _w in dm if touches(c_))
        nw = sum(1 for c_ in wm if touches(c_))
        stated = [a for a, p in areas_txt if inside(p)]
        words = [t for t in texts if inside(np.asarray(t["pos"], float)) and printed_area(t["s"]) is None
                 and abs(float(t.get("angle", 0.0))) < 1e-6 and float(t.get("height", 0)) >= 150
                 and not re.fullmatch(r"[\d.,\s]+", t["s"].strip())]
        words.sort(key=lambda t: (-round(float(t["pos"][1]) / 400.0), float(t["pos"][0])))
        r_ = dict(id=len(out) + 1, surface_m2=round(rm["area"], 2), perimetre_m=round(rm["per"], 2), portes=nd, fenetres=nw,
                  libelle=" / ".join(t["s"].strip() for t in words)[:90], surface_lue_m2=None, ecart_pct=None,
                  centre_mm=[round(float(rm["poly"][:, 0].mean())), round(float(rm["poly"][:, 1].mean()))],
                  contour_mm=np.round(rm["poly"]).astype(int).tolist())
        auto_ = rm.get("auto") or ("découpée automatiquement d'après la surface écrite" if any(inside(p_) for p_ in cut_txt) else None)
        if auto_:
            r_["modification_auto"] = auto_
        if len(stated) == 1:
            r_["surface_lue_m2"] = stated[0]
            r_["ecart_pct"] = round(100.0 * (rm["area"] - stated[0]) / stated[0], 1)
        elif len(stated) > 1:
            r_["surface_lue_m2"] = stated
        if r_["surface_lue_m2"] is None and r_["surface_m2"] < SMALL_UNLABELLED_M2:
            continue                                   # débris < 1 m² sans surface écrite (quarts de porte, mobilier, bouts de mur)
        out.append(r_)
    info = dict(px_mm=px_mm, grille=[W, H], decoupes_auto=n_cuts, fusions_auto=n_fus, pieces=len(out), portes_fermees=len(doors), fenetres=len(wins), origine_mm=org.tolist())
    return out, info


def summarize(rooms):
    ok = [r for r in rooms if isinstance(r["surface_lue_m2"], float)]
    s = dict(pieces=len(rooms), surface_totale_m2=round(sum(r["surface_m2"] for r in rooms), 1),
             portes=sum(r["portes"] for r in rooms), fenetres=sum(r["fenetres"] for r in rooms), controlees=len(ok),
             modifiees_auto=sum(1 for r in rooms if r.get("modification_auto")))
    if ok:
        e = np.array([abs(r["ecart_pct"]) for r in ok])
        s.update(ecart_moyen_pct=round(float(e.mean()), 1), ecart_median_pct=round(float(np.median(e)), 1),
                 ecart_max_pct=round(float(e.max()), 1), dans_3pct=int((e <= 3).sum()), dans_10pct=int((e <= 10).sum()))
    big = [r for r in ok if r["surface_lue_m2"] >= 4.0 and r["surface_m2"] > 0]
    if len(big) >= 5:
        f = np.array([np.sqrt(r["surface_lue_m2"] / r["surface_m2"]) for r in big])
        med = float(np.median(f))
        spread = float(np.median(np.abs(f - med)) / med)
        s["facteur_echelle"] = round(med, 3)
        s["dispersion_pct"] = round(100 * spread, 1)
        # écart CONSTANT quelle que soit la taille de la pièce = erreur d'échelle (un biais d'épaisseur de mur,
        # lui, décroît avec la taille de la pièce)
        s["echelle_douteuse"] = bool(abs(med - 1) > 0.04 and spread < 0.05)
    return s


def write_outputs(rooms, info, outdir, stem, layer_colors=None):
    """JSON + CSV (+ DXF des contours et PNG de contrôle si possible). Renvoie les chemins."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    p = out / f"{stem}_metres.json"
    p.write_text(json.dumps(dict(resume=summarize(rooms), info=info, pieces=rooms), ensure_ascii=False, indent=1), encoding="utf-8")
    paths["json"] = str(p)
    p = out / f"{stem}_metres.csv"
    with open(p, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh, delimiter=";")
        wr.writerow(["id", "libelle", "surface_m2", "perimetre_m", "portes", "fenetres", "surface_lue_m2", "ecart_pct", "modification_auto"])
        for r in rooms:
            wr.writerow([r["id"], r["libelle"], str(r["surface_m2"]).replace(".", ","), str(r["perimetre_m"]).replace(".", ","),
                         r["portes"], r["fenetres"], "" if r["surface_lue_m2"] is None else str(r["surface_lue_m2"]).replace(".", ","),
                         "" if r["ecart_pct"] is None else str(r["ecart_pct"]).replace(".", ","), r.get("modification_auto", "")])
    paths["csv"] = str(p)
    from .dxf import write_dxf
    ents = []
    for r in rooms:
        ents.append(("polyline", "ARC-PIECES", np.asarray(r["contour_mm"], float), True))
    p = out / f"{stem}_pieces.dxf"
    write_dxf(str(p), ents, dict(layer_colors or {}, **{"ARC-PIECES": 3}))
    paths["dxf"] = str(p)
    return paths


def render_png(rooms, ents, path, px_mm=40.0):
    """Image de contrôle : pièces colorées, surface calculée (et lue) écrite dedans."""
    allp = np.vstack([np.asarray(r["contour_mm"], float) for r in rooms])
    org = allp.min(0) - 800
    W, H = np.ceil((allp.max(0) + 800 - org) / px_mm).astype(int)
    im = np.full((H, W, 3), 255, np.uint8)
    rng = np.random.default_rng(3)

    def to_img(p):                                   # mm monde (y vers le haut) -> pixels image (y vers le bas)
        q = (np.asarray(p, float) - org) / px_mm
        q[..., 1] = H - 1 - q[..., 1]
        return q

    for r in rooms:
        q = np.round(to_img(r["contour_mm"])).astype(np.int32).reshape(-1, 1, 2)
        col = tuple(int(v) for v in rng.integers(150, 235, 3))
        cv2.fillPoly(im, [q], col)
    for e in ents:
        if e["type"] == "poly" and e["layer"] in WALL_LAYERS:
            q = np.round(to_img(e["pts"])).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(im, [q], e["closed"], (60, 60, 60), 1, cv2.LINE_AA)
    for r in rooms:
        cx, cy = to_img(r["centre_mm"])
        txt = f"{r['surface_m2']:.2f}" + ("*" if r.get("modification_auto") else "")
        ok = r["surface_lue_m2"] is not None and isinstance(r["surface_lue_m2"], float)
        col = (0, 120, 0) if ok and abs(r["ecart_pct"]) <= 3 else ((0, 0, 200) if ok else (90, 90, 90))
        cv2.putText(im, txt, (int(cx) - 28, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        if ok:
            cv2.putText(im, f"({r['surface_lue_m2']})", (int(cx) - 28, int(cy) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    if any(r.get("modification_auto") for r in rooms):
        cv2.putText(im, "* = piece modifiee automatiquement (decoupe / fusion d'apres la surface ecrite)", (10, H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), im)
    return str(path)


def run_on_dxf(path, outdir=None, px_mm: float = 10.0, png: bool = True, write: bool = True):
    """Métrés d'un DXF plan2cad. Écrit JSON / CSV / DXF des pièces (+ PNG de contrôle) à côté du DXF ou dans outdir."""
    from .dxf import read_dxf, read_dxf_texts
    ents, colors, _ = read_dxf(path)
    texts = read_dxf_texts(path)
    rooms, info = compute_rooms(ents, texts, px_mm=px_mm)
    if not rooms or not write:
        return rooms, info, {}
    stem = Path(path).stem
    paths = write_outputs(rooms, info, outdir or Path(path).parent, stem, colors)
    if png:
        paths["png"] = render_png(rooms, ents, Path(outdir or Path(path).parent) / f"{stem}_metres.png")
    return rooms, info, paths
