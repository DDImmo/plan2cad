"""Mode scan : murs en double trait, portes à battant, échelle d'après les portes, surfaces lues par l'OCR."""
import unittest

import cv2
import numpy as np

from plan2cad import dimensions as dm
from plan2cad import doors, vectorize as vz

MM = 0.1            # mm papier par pixel


def _room(img, x0, y0, x1, y1, gap_px, t=2):
    """Pièce en double trait : deux rectangles concentriques espacés de gap_px."""
    cv2.rectangle(img, (x0, y0), (x1, y1), 255, t)
    cv2.rectangle(img, (x0 + gap_px, y0 + gap_px), (x1 - gap_px, y1 - gap_px), 255, t)


class WallGap(unittest.TestCase):
    def test_double_line_walls_measured(self):
        img = np.zeros((700, 900), np.uint8)
        _room(img, 50, 50, 850, 650, 9)                     # 0,9 mm entre les deux traits
        gaps, diag = vz.detect_wall_gaps(img, MM)
        self.assertTrue(gaps, diag)
        self.assertTrue(any(0.8 <= g <= 1.3 for g in gaps), gaps)

    def test_single_line_plan_is_not_double(self):
        img = np.zeros((700, 900), np.uint8)
        cv2.rectangle(img, (50, 50), (850, 650), 255, 2)
        cv2.line(img, (450, 50), (450, 650), 255, 2)
        gaps, _ = vz.detect_wall_gaps(img, MM)
        self.assertEqual(gaps, [])

    def test_furniture_does_not_hide_the_peak(self):
        img = np.zeros((700, 900), np.uint8)
        _room(img, 50, 50, 850, 650, 9)
        rng = np.random.default_rng(1)
        for _ in range(150):                                # mobilier : petits traits parallèles à 3 px
            x, y = int(rng.integers(100, 780)), int(rng.integers(100, 580))
            cv2.line(img, (x, y), (x + 40, y), 255, 1)
            cv2.line(img, (x, y + 3), (x + 40, y + 3), 255, 1)
        gaps, _ = vz.detect_wall_gaps(img, MM)
        self.assertTrue(any(0.8 <= g <= 1.3 for g in gaps), gaps)


def _door_image(r=40, mm=MM):
    """Mur horizontal en double trait interrompu par une porte : vantail vertical + quart de cercle."""
    img = np.zeros((500, 700), np.uint8)
    y = 200
    for yy in (y, y + 8):
        cv2.line(img, (20, yy), (300, yy), 255, 2)
        cv2.line(img, (300 + r, yy), (680, yy), 255, 2)
    hx = 300                                                  # charnière à gauche, battant ouvert vers le bas
    cv2.line(img, (hx, y + 8), (hx, y + 8 + r), 255, 2)
    cv2.ellipse(img, (hx, y + 8), (r, r), 0, 0, 90, 255, 2)
    return img


class SwingDoors(unittest.TestCase):
    def test_door_found_with_its_radius(self):
        img = _door_image(40)
        found = doors.detect_swing_doors(img, MM, rmin_mm=2.0, rmax_mm=8.0)
        self.assertEqual(len(found), 1, found)
        self.assertAlmostEqual(found[0]["r_mm"], 40 * MM, delta=0.5)

    def test_chair_arc_without_wall_is_ignored(self):
        img = np.zeros((500, 700), np.uint8)
        cv2.line(img, (300, 250), (300, 290), 255, 2)
        cv2.ellipse(img, (300, 250), (40, 40), 0, 0, 90, 255, 2)
        self.assertEqual(doors.detect_swing_doors(img, MM, rmin_mm=2.0, rmax_mm=8.0), [])

    def test_scale_from_single_doors(self):
        ds = [dict(r_mm=3.7 + 0.05 * i, cx=400 * i, cy=0, r_px=40, double=False) for i in range(5)]
        est = doors.scale_from_doors(ds)
        self.assertIsNotNone(est)
        self.assertAlmostEqual(est["scale"], 750 / 3.8, delta=0.1 * 750 / 3.8)
        self.assertTrue(est["approx"])

    def test_no_scale_from_two_doors(self):
        ds = [dict(r_mm=3.7, cx=0, cy=0, r_px=40, double=False), dict(r_mm=3.7, cx=300, cy=0, r_px=40, double=False)]
        self.assertIsNone(doors.scale_from_doors(ds))

    def test_double_doors_do_not_set_the_scale(self):
        ds = [dict(r_mm=2.9, cx=100 * i, cy=0, r_px=30, double=False) for i in (0, 1)]
        ds[0]["cx"], ds[1]["cx"] = 0, 60                      # deux battants face à face (2 r)
        ds += [dict(r_mm=3.9, cx=1000 + 500 * i, cy=0, r_px=45, double=False) for i in range(3)]
        est = doors.scale_from_doors(ds)
        self.assertAlmostEqual(est["largeur_mm_papier"], 3.9, delta=0.05)


class PrintedArea(unittest.TestCase):
    def test_ocr_variants_of_square_metres(self):
        for t in ("13 m²", "13m2", "13m?", "52 m^"):
            self.assertEqual(dm.parse_room_label(t)["kind"], "area", t)


if __name__ == "__main__":
    unittest.main()


class ScaleCrossCheck(unittest.TestCase):
    def _rooms(self, factor):
        return [dict(surface_m2=a / factor ** 2, surface_lue_m2=float(a), portes=0, fenetres=0, ecart_pct=0.0)
                for a in (6, 9, 12, 15, 20, 30)]

    def test_constant_area_ratio_flags_scale(self):
        from plan2cad import metres as mt
        s = mt.summarize(self._rooms(0.93))
        self.assertTrue(s["echelle_douteuse"])
        self.assertAlmostEqual(s["facteur_echelle"], 0.93, places=2)

    def test_correct_scale_not_flagged(self):
        from plan2cad import metres as mt
        self.assertFalse(mt.summarize(self._rooms(1.0))["echelle_douteuse"])


class Recalage(unittest.TestCase):
    def test_rescale_dxf_scales_lengths_not_angles(self):
        import tempfile
        from pathlib import Path
        from plan2cad import recalage as rc
        from plan2cad.dxf import write_dxf, read_dxf_texts
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d, "a.dxf"), Path(d, "b.dxf")
            write_dxf(str(src), [("polyline", "ARC-MURS-INT", np.array([[0, 0], [1000, 0], [1000, 2000.0]]), False),
                                 ("arc", "ARC-PORTE", (500.0, 500.0), 400.0, 0.0, 90.0)], {})
            rc.rescale_dxf(src, dst, 0.5)
            txt = dst.read_text()
            self.assertIn("500", txt); self.assertIn("200", txt)           # rayon 400 -> 200, sommet 1000 -> 500
            self.assertIn("90", txt)                                       # l'angle ne change pas


class CotesEtCalques(unittest.TestCase):
    def test_height_label_is_not_a_dimension_of_a_long_line(self):
        # « 7,50 » posé près d'un trait de 3,7 m (à l'échelle) : pas une cote de ce trait ; « 1,00 » près d'un trait de 1 m : oui
        mm_px, scale = 0.3528, 229.5
        px = lambda m: m * 1000 / (mm_px * scale)
        dims = [dict(L_px=px(3.74), cands=[7500.0]), dict(L_px=px(1.0), cands=[1000.0]), dict(L_px=px(1.1), cands=[1000.0, 10.0])]
        kept = dm.consistent_dims(dims, mm_px, scale)
        self.assertEqual([d["cands"][0] for d in kept], [1000.0, 1000.0])

    def test_wall_classes_relative_threshold(self):
        from plan2cad import vectorpdf as vp
        # murs 0,57 (0,99) et 0,42 (0,8) ; mobilier 0,72 (0,25) et 0,36 (0,3)
        got = vp.pick_wall_classes({0.36: 0.3, 0.42: 0.8, 0.57: 0.99, 0.72: 0.25})
        self.assertEqual(got, [0.42, 0.57])
        self.assertEqual(vp.pick_wall_classes({0.5: 0.1}), [])
        self.assertEqual(vp.pick_wall_classes({}), [])


class ConcordanceStricte(unittest.TestCase):
    def test_half_agreement_rejected(self):
        from plan2cad import dimensions as dm
        import inspect
        src = inspect.getsource(dm.estimate_scale)
        self.assertIn("-(-6 * len(props) // 10)", src)   # 60 % arrondi au-dessus : 3 sur 6 ne suffit plus


class RoomScaleLongWalls(unittest.TestCase):
    def test_furniture_does_not_cut_rooms(self):
        import cv2
        from plan2cad import dimensions as dm
        mm = 0.1                                                  # 0,1 mm papier / px ; plan au 1:100
        ink = np.zeros((1000, 1100), np.uint8)
        for (x0, y0) in ((50, 50), (560, 50), (50, 500), (560, 500)):   # 4 pièces de 5 m x 4 m = 20 m²
            cv2.rectangle(ink, (x0, y0), (x0 + 500, y0 + 400), 255, 4)
            cv2.rectangle(ink, (x0 + 100, y0 + 100), (x0 + 160, y0 + 140), 255, 2)   # meuble (trait court)
        ph = [dict(text="20 m²", x=x + 200, y=y + 200, w=60, h=20, th=20) for x, y in ((50, 50), (560, 50), (50, 500), (560, 500))]
        est = dm.room_scale(ph, ink, mm, 4.0)
        self.assertIsNotNone(est)
        self.assertAlmostEqual(est["scale"], 100.0, delta=8.0)


class TrameMurs(unittest.TestCase):
    def test_double_line_wall_gives_one_segment_and_furniture_ignored(self):
        from plan2cad import scanwalls
        mm = 0.1
        ink = np.zeros((600, 900), np.uint8)
        cv2.line(ink, (50, 100), (850, 100), 255, 3)                  # mur à double trait, écart 1 mm
        cv2.line(ink, (50, 110), (850, 110), 255, 3)
        cv2.rectangle(ink, (300, 300), (340, 330), 255, 2)            # meuble : traits de 4 mm
        segs = scanwalls.long_wall_segments(ink, mm)
        self.assertEqual(len(segs), 1)
        x0, y0, x1, y1 = segs[0]
        self.assertAlmostEqual(y0, 105, delta=3)
        self.assertGreater(x1 - x0, 780)


class TrameRedressee(unittest.TestCase):
    def test_extend_free_end_to_perpendicular_wall(self):
        from plan2cad import scanwalls
        segs = [(0, 100, 400, 100), (500, 0, 500, 300)]       # le mur H s'arrête 100 px avant le mur V
        out = scanwalls.extend_to_neighbours(segs, 150)
        self.assertEqual(out[0][2], 500)
        self.assertEqual(out[1][1], 0)                          # le mur V n'a pas bougé

    def test_do_not_join_aligned_walls(self):
        from plan2cad import scanwalls
        segs = [(0, 100, 200, 100), (260, 100, 500, 100)]      # deux murs alignés avec une baie : on ne la ferme pas
        out = scanwalls.extend_to_neighbours(segs, 150)
        self.assertEqual(out[0][2], 200)

    def test_snap_straightens_wobbly_wall(self):
        from plan2cad import scanwalls
        from plan2cad.model import Poly
        p = Poly(np.array([[0, 0], [1000, 12], [2000, -9], [3000, 5]], float), "ARC-MURS-INT", False, 0.0, "arc")
        n = scanwalls.snap_walls([p], [(0, 0, 3000, 0)], 50.0)
        self.assertEqual(n, 1)
        self.assertEqual(len(p.pts), 2)
        self.assertTrue(np.allclose(p.pts[:, 1], 0))


class ScanSeparation(unittest.TestCase):
    def test_networks_and_door_arcs(self):
        from plan2cad import scanwalls
        from plan2cad.model import Poly
        big = [(0, 0, 5000, 0), (5000, 0, 5000, 4000), (5000, 4000, 0, 4000), (0, 4000, 0, 0)]
        table = [(100, 100, 220, 100), (220, 100, 220, 160)]
        kept = scanwalls.keep_networks(big + table + [(9000, 9000, 9300, 9000)], 1500.0, tol_px=8.0)
        self.assertEqual(len(kept), 4)                                   # la table et le trait isolé sont écartés
        t = np.linspace(0, np.pi / 2, 12)                                 # arc de battant : r = 800, 90°
        arc = Poly(np.c_[800 * np.cos(t), 800 * np.sin(t)], "ARC-MURS-INT", False, 0.0, "arc")
        wall = Poly(np.array([[0, 0], [3000, 0]], float), "ARC-MURS-INT", False, 0.0, "arc")
        self.assertEqual(scanwalls.door_arc_polys([arc, wall], 100.0), 1)
        self.assertEqual(arc.layer, "ARC-PORTE")
        self.assertEqual(wall.layer, "ARC-MURS-INT")


class FacadeGeometrique(unittest.TestCase):
    def test_outer_ring_is_facade_interior_is_not(self):
        from plan2cad import scanwalls
        from plan2cad.model import Poly
        mk = lambda pts, lay="ARC-MURS-INT": Poly(np.array(pts, float), lay, False, 0.0, "arc")
        outer = [mk([[0, 0], [12000, 0]]), mk([[12000, 0], [12000, 9000]]), mk([[12000, 9000], [0, 9000]]), mk([[0, 9000], [0, 0]])]
        inner = [mk([[6000, 0], [6000, 9000]]), mk([[0, 4500], [12000, 4500]]), mk([[3000, 4500], [3000, 9000]]),
                 mk([[9000, 0], [9000, 4500]])]
        for q in outer + inner:
            q.layer = "ARC-MURS-INT"
        n = scanwalls.tag_envelope(outer + inner)
        self.assertEqual(n, 4)
        self.assertTrue(all(q.layer == "ARC-MURS-EXT" for q in outer))
        self.assertTrue(all(q.layer == "ARC-MURS-INT" for q in inner))

    def test_stubs(self):
        from plan2cad import scanwalls
        from plan2cad.model import Poly
        a = Poly(np.array([[0, 0], [300, 0]], float), "ARC-MURS-INT", False, 0.0, "arc")
        b = Poly(np.array([[0, 0], [3000, 0]], float), "ARC-MURS-INT", False, 0.0, "arc")
        self.assertEqual(scanwalls.drop_stubs([a, b]), 1)
        self.assertEqual((a.layer, b.layer), ("ARC-DETAIL", "ARC-MURS-INT"))


class ArcsDePorteSurMur(unittest.TestCase):
    def test_free_arc_is_furniture_wall_arc_is_door(self):
        from plan2cad import scanwalls
        from plan2cad.model import Poly
        t = np.linspace(0, np.pi / 2, 12)
        mk = lambda cx, cy: Poly(np.c_[cx + 800 * np.cos(t), cy + 800 * np.sin(t)], "ARC-MOBILIER", False, 0.0, "arc")
        on_wall, free = mk(0, 0), mk(5000, 5000)
        n = scanwalls.door_arc_polys([on_wall, free], 100.0, segs_mm=[(-3000, 0, 3000, 0)])
        self.assertEqual(n, 1)
        self.assertEqual((on_wall.layer, free.layer), ("ARC-PORTE", "ARC-MOBILIER"))


class NettoyageScan(unittest.TestCase):
    def test_double_line_wall_becomes_one_straight_segment(self):
        from plan2cad import scanclean
        from plan2cad.model import Poly
        a = Poly(np.array([[0, 0], [2000, 30], [4000, -20], [6000, 10]], float), "ARC-MURS-EXT", False, 0.0, "arc")
        b = Poly(np.array([[0, 120], [3000, 100], [6200, 130]], float), "ARC-MURS-EXT", False, 0.0, "arc")
        c = Poly(np.array([[0, 5000], [4000, 5000]], float), "ARC-MURS-EXT", False, 0.0, "arc")
        out, nfix, nmrg = scanclean.straighten_merge([a, b, c], ("ARC-MURS-EXT",), 400.0)
        self.assertEqual(len(out), 2)
        self.assertEqual(nmrg, 1)
        top = [p for p in out if p.pts[0][1] < 1000][0]
        self.assertTrue(np.allclose(top.pts[:, 1], top.pts[0, 1]))
        self.assertGreaterEqual(top.pts[:, 0].max() - top.pts[:, 0].min(), 6000)

    def test_table_fragments_become_one_rectangle(self):
        from plan2cad import scanclean
        from plan2cad.model import Poly
        mk = lambda pts: Poly(np.array(pts, float), "ARC-MOBILIER", False, 0.0, "arc")
        frags = [mk([[0, 0], [1600, 0]]), mk([[1640, 0], [1640, 800]]), mk([[1640, 840], [0, 840]]), mk([[0, 800], [0, 40]])]
        far = mk([[9000, 9000], [9400, 9000]])
        out, n, ab = scanclean.group_furniture(frags + [far])
        self.assertEqual((n, ab), (1, 4))
        closed = [p for p in out if p.closed]
        self.assertEqual(len(closed), 1)
        self.assertEqual(len([p for p in out if p.layer == "ARC-MOBILIER"]), 2)    # le meuble + le fragment isolé


class Doublons(unittest.TestCase):
    def test_overlapping_lines_removed_by_priority(self):
        from plan2cad import scanclean
        from plan2cad.model import Poly
        mk = lambda pts, lay: Poly(np.array(pts, float), lay, False, 0.0, "arc")
        wall = mk([[0, 0], [4000, 0]], "ARC-MURS-INT")
        wall_dup = mk([[0, 30], [3900, 25]], "ARC-MURS-INT")               # même calque : le plus court part
        door_leaf = mk([[500, 10], [1300, 10]], "ARC-PORTE")               # porte > mur : le morceau de mur recouvert part
        table = mk([[0, 3000], [2000, 3000]], "ARC-MOBILIER")
        trame = mk([[0, 0], [4000, 0]], "ARC-MURS-TRAME")                  # jamais touchée
        out, n = scanclean.dedupe_polys([wall, wall_dup, door_leaf, table, trame])
        has = lambda q: any(o is q for o in out)
        self.assertTrue(has(trame) and has(table) and has(wall) and has(door_leaf))
        self.assertFalse(has(wall_dup))
        self.assertEqual(n, 1)

    def test_trame_written_hidden(self):
        import tempfile, os
        from plan2cad import dxf
        d = tempfile.mkdtemp()
        f = os.path.join(d, "t.dxf")
        dxf.write_dxf(f, [], {"ARC-MURS-TRAME": 8, "ARC-MURS-INT": 7})
        txt = open(f).read().split("\n")
        i = txt.index("ARC-MURS-TRAME")
        self.assertIn("-8", [t.strip() for t in txt[i:i + 8]])


class FacadeArcsEtDroits(unittest.TestCase):
    def test_arc_is_not_zigzag(self):
        from plan2cad import scanwalls
        from plan2cad.model import Poly
        t = np.linspace(0, np.pi / 2, 10)
        arc = Poly(np.c_[2500 * np.cos(t), 2500 * np.sin(t)], "ARC-MURS-INT", False, 0.0, "arc")
        zig = Poly(np.array([[0, 0], [500, 300], [1000, -300], [1500, 300], [2000, -300], [2500, 0]], float),
                   "ARC-MURS-INT", False, 0.0, "arc")
        seg = [(-5000, 0, 5000, 0)]
        scanwalls.demote_non_walls([arc, zig], seg, 5000.0)       # tous deux « près de la trame » : seul le zigzag est du bruit
        self.assertEqual(arc.layer, "ARC-MURS-INT")
        self.assertEqual(zig.layer, "ARC-DETAIL")

    def test_split_runs_separates_wall_and_corner_arc(self):
        from plan2cad import scanclean
        from plan2cad.model import Poly
        run = np.c_[np.linspace(0, 8000, 9), 20 * np.sin(np.arange(9))]                 # mur horizontal irrégulier
        t = np.linspace(0, np.pi / 2, 8)
        arc = np.c_[8000 + 2000 * np.sin(t), -2000 + 2000 * np.cos(t)]                  # puis un coin arrondi
        p = Poly(np.vstack([run, arc[1:]]), "ARC-MURS-EXT", False, 0.0, "arc")
        out, n = scanclean.split_runs([p], ("ARC-MURS-EXT",), 250.0)
        self.assertEqual(n, 1)
        self.assertGreaterEqual(len(out), 2)
        longest = max(out, key=lambda q: np.ptp(q.pts[:, 0]))
        self.assertGreaterEqual(np.ptp(longest.pts[:, 0]), 7500)


class ArcsEtParalleles(unittest.TestCase):
    def test_fit_arcs_replaces_polygon_chain(self):
        from plan2cad import scanclean
        from plan2cad.model import Poly
        t = np.linspace(0, np.pi / 2, 7)
        p = Poly(np.c_[3000 * np.cos(t), 3000 * np.sin(t)], "ARC-MURS-EXT", False, 0.0, "arc")
        out, n = scanclean.fit_arcs([p], ("ARC-MURS-EXT",), 100.0)
        self.assertEqual(n, 1)
        P = out[0].pts
        self.assertGreater(len(P), 7)
        self.assertLess(np.abs(np.hypot(P[:, 0], P[:, 1]) - 3000).max(), 5)
        self.assertTrue(np.allclose(P[0], p.pts[0]) and np.allclose(P[-1], p.pts[-1]))

    def test_fit_arcs_ignores_straight_and_full_circles(self):
        from plan2cad import scanclean
        from plan2cad.model import Poly
        line = Poly(np.c_[np.linspace(0, 5000, 6), np.zeros(6)], "ARC-MURS-EXT", False, 0.0, "arc")
        _, n = scanclean.fit_arcs([line], ("ARC-MURS-EXT",), 100.0)
        self.assertEqual(n, 0)

    def test_merge_parallel_keeps_longest(self):
        from plan2cad import scanclean
        from plan2cad.model import Poly
        a = Poly(np.array([[0, 0], [6000, 0]], float), "ARC-MURS-INT", False, 0.0, "arc")
        b = Poly(np.array([[500, 250], [5500, 250]], float), "ARC-MURS-INT", False, 0.0, "arc")
        c = Poly(np.array([[0, 1500], [6000, 1500]], float), "ARC-MURS-INT", False, 0.0, "arc")
        out, n = scanclean.merge_parallel([a, b, c], ("ARC-MURS-INT",))
        self.assertEqual(n, 1)
        self.assertEqual([id(q) for q in out], [id(a), id(c)])


class MobilierPropre(unittest.TestCase):
    def test_tidy_furniture(self):
        from plan2cad import scanclean
        from plan2cad.model import Poly
        wall = Poly(np.array([[0, 0], [10000, 0]], float), "ARC-MURS-EXT", False, 0.0, "arc")
        tilted = Poly(np.array([[2000, 3000], [3500, 3040], [3500, 4500]], float), "ARC-MOBILIER", False, 0.0, "arc")
        speck = Poly(np.array([[5000, 5000], [5100, 5050]], float), "ARC-MOBILIER", False, 0.0, "arc")
        along = Poly(np.array([[1000, 300], [3000, 310], [5000, 290]], float), "ARC-MOBILIER", False, 0.0, "arc")
        n_det, n_fix = scanclean.tidy_furniture([wall, tilted, speck, along], 100.0)
        self.assertEqual(speck.layer, "ARC-DETAIL")
        self.assertEqual(along.layer, "ARC-DETAIL")
        self.assertEqual(tilted.layer, "ARC-MOBILIER")
        self.assertAlmostEqual(tilted.pts[0][1], tilted.pts[1][1])
        self.assertAlmostEqual(tilted.pts[1][0], tilted.pts[2][0])


class SiegesRonds(unittest.TestCase):
    def test_split_chairs_makes_circle_and_keeps_table(self):
        from plan2cad import scanclean
        from plan2cad.model import Poly
        table = np.array([[0, 0], [3000, 0], [3000, 1000]], float)
        t = np.linspace(0, 2 * np.pi * 0.95, 14)
        chair = np.c_[3000 + 300 * np.cos(t), 1000 + 300 * np.sin(t) + 300]
        p = Poly(np.vstack([table, chair]), "ARC-MOBILIER", False, 0.0, "arc")
        out, n = scanclean.split_chairs([p], circle_layer="_SIEGE")
        self.assertEqual(n, 1)
        self.assertEqual([q.layer for q in out].count("_SIEGE"), 1)
        self.assertTrue(any(q.layer == "ARC-MOBILIER" and np.ptp(q.pts[:, 0]) >= 2900 for q in out))


class PetitsMursEtFacade(unittest.TestCase):
    def test_reclassify(self):
        from plan2cad import scanclean
        from plan2cad.model import Poly
        t = np.linspace(0, np.pi / 2, 8)
        arc = np.c_[900 * np.cos(t), 900 * np.sin(t)]
        door = Poly(np.vstack([[[0, -800]], arc]), "ARC-MURS-INT", False, 0.0, "arc")
        scrib = Poly(np.array([[0, 0], [300, 120], [150, 400], [500, 300], [400, 700], [800, 650], [700, 900], [900, 1000]], float), "ARC-MURS-INT", False, 0.0, "arc")
        tilt = Poly(np.array([[0, 0], [5000, -300]], float), "ARC-MURS-EXT", False, 0.0, "arc")
        hook = Poly(np.array([[0, 0], [100, 420]], float), "ARC-MURS-EXT", False, 0.0, "arc")
        _, d, m, e = scanclean.reclassify_small_int([door, scrib, tilt, hook])
        self.assertEqual((d, m), (1, 1))
        self.assertEqual((scrib.layer, hook.layer), ("ARC-MOBILIER", "ARC-DETAIL"))
        self.assertAlmostEqual(tilt.pts[0][1], tilt.pts[1][1])


class PortesEnMobilier(unittest.TestCase):
    def test_door_arc_near_wall_is_recovered(self):
        from plan2cad import scanclean
        from plan2cad.model import Poly
        wall = Poly(np.array([[-3000, 0], [3000, 0]], float), "ARC-MURS-INT", False, 0.0, "arc")
        t = np.linspace(0, np.pi / 2, 8)
        arc = np.c_[900 * np.cos(t), 900 * np.sin(t)]
        door = Poly(arc, "ARC-MOBILIER", False, 0.0, "arc")
        far = Poly(arc + np.array([0, 6000.0]), "ARC-MOBILIER", False, 0.0, "arc")       # même forme, loin de tout mur : un meuble
        out, n = scanclean.furniture_door_arcs([wall, door, far])
        self.assertEqual(n, 1)
        self.assertEqual(sorted(p.layer for p in out), ["ARC-MOBILIER", "ARC-MURS-INT", "ARC-PORTE"])


class SiegesCarres(unittest.TestCase):
    def test_u_shaped_chair_becomes_rectangle(self):
        from plan2cad import scanclean
        from plan2cad.model import Poly
        pts = np.array([[0, 0], [2000, 0], [2000, 300], [2450, 300], [2450, -150], [2900, -150], [4000, -150]], float)
        # table (0→2000), puis siège en U : (2000,300) (2450,300) (2450,-150) (2000,-150)… construit explicitement :
        chair = np.array([[2000, 0], [2000, 450], [2450, 450], [2450, 0]], float)
        p = Poly(np.vstack([[[0, 0]], chair, [[4000, 0]]]), "ARC-MOBILIER", False, 0.0, "arc")
        out, n = scanclean.split_square_chairs([p], circle_layer="_SIEGE")
        self.assertEqual(n, 1)
        ch = [q for q in out if q.layer == "_SIEGE"]
        self.assertEqual(len(ch), 1)
        self.assertTrue(ch[0].closed)


class PetitsTraits(unittest.TestCase):
    def test_specks_and_odd_door_strokes(self):
        from plan2cad import scanclean
        from plan2cad.model import Poly
        wall = Poly(np.array([[0, 0], [8000, 0]], float), "ARC-MURS-INT", False, 0.0, "arc")
        speck = Poly(np.array([[4000, 4000], [4250, 4100], [4400, 4000]], float), "ARC-MOBILIER", False, 0.0, "arc")
        touching = Poly(np.array([[1000, 100], [1500, 400], [1900, 300]], float), "ARC-MOBILIER", False, 0.0, "arc")
        t = np.linspace(0, np.pi / 2, 8)
        door = Poly(np.c_[900 * np.cos(t), 900 * np.sin(t)], "ARC-PORTE", False, 0.0, "arc")
        odd = Poly(np.array([[0, 3000], [500, 3300], [200, 3600], [800, 3900]], float), "ARC-PORTE", False, 0.0, "arc")
        opening = Poly(np.array([[0, 0], [900, 0]], float), "ARC-PORTE", False, 0.0, "arc")
        n = scanclean.drop_specks([wall, speck, touching])
        d = scanclean.drop_odd_door_strokes([door, odd, opening])
        self.assertEqual((speck.layer, touching.layer), ("ARC-DETAIL", "ARC-MOBILIER"))
        self.assertEqual((door.layer, odd.layer, opening.layer), ("ARC-PORTE", "ARC-DETAIL", "ARC-PORTE"))


class TraitsIrreguliers(unittest.TestCase):
    def test_drop_irregular_keeps_straight_arc_rectilinear(self):
        from plan2cad import scanclean
        from plan2cad.model import Poly
        mk = lambda P: Poly(np.array(P, float), "ARC-MOBILIER", False, 0.0, "arc")
        straight = mk([[0, 0], [1000, 20], [2000, -10], [3000, 0]])
        t = np.linspace(0, np.pi / 2, 9)
        arc = mk(np.c_[1500 * np.cos(t), 1500 * np.sin(t)])
        ell = mk([[0, 0], [1500, 0], [1500, 900], [400, 900]])
        wob = mk([[0, 0], [400, 250], [700, -100], [1100, 300], [1500, 0], [1800, 350]])
        n = scanclean.drop_irregular([straight, arc, ell, wob])
        self.assertEqual(n, 1)
        self.assertEqual([p.layer for p in (straight, arc, ell, wob)], ["ARC-MOBILIER"] * 3 + ["ARC-DETAIL"])


class LongueurConnue(unittest.TestCase):
    def test_known_length_rescales_to_exterior_side(self):
        import tempfile
        from pathlib import Path
        from plan2cad import recalage as rc
        from plan2cad.dxf import write_dxf, read_dxf
        with tempfile.TemporaryDirectory() as d:
            lvl = Path(d, "B")
            lvl.mkdir()
            arc = lvl / "N_ARC.dxf"
            box = np.array([[0, 0], [20000, 0], [20000, 12000], [0, 12000], [0, 0.0]])
            write_dxf(str(arc), [("polyline", "ARC-MURS-EXT", box, False)], {"ARC-MURS-EXT": 7})
            rc.recale_known_length(d, 25000.0, log=lambda *a: None)       # 20 m mesurés, 25 m connus : × 1,25
            P = np.vstack([e["pts"] for e in read_dxf(str(arc))[0] if e["layer"] == "ARC-MURS-EXT"])
            self.assertAlmostEqual(float(np.ptp(P, 0).max()), 25000.0, delta=5)
            self.assertTrue((lvl / "N_ARC.dxf.avant-recalage").exists())
            rc.recale_known_length(d, 25000.0, log=lambda *a: None)       # idempotent : repart de l'original
            P = np.vstack([e["pts"] for e in read_dxf(str(arc))[0] if e["layer"] == "ARC-MURS-EXT"])
            self.assertAlmostEqual(float(np.ptp(P, 0).max()), 25000.0, delta=5)


class DecoupeAuto(unittest.TestCase):
    def _ents(self, with_line=True):
        box = np.array([[0, 0], [8000, 0], [8000, 6000], [0, 6000], [0, 0.0]])
        ents = [dict(type="poly", layer="ARC-MURS-EXT", pts=box, closed=False)]
        if with_line:
            ents.append(dict(type="poly", layer="ARC-MOBILIER", pts=np.array([[300, 3000], [7700, 3000.0]]), closed=False))
        return ents

    def test_oversized_room_is_cut_where_printed_area_says(self):
        from plan2cad import metres
        txt = [dict(s="24 m²", pos=(4000, 1500), height=200, angle=0.0)]
        rooms, info = metres.compute_rooms(self._ents(), txt, px_mm=20.0)
        self.assertEqual(info["decoupes_auto"], 1)
        r = [x for x in rooms if x["surface_lue_m2"] == 24.0][0]
        self.assertAlmostEqual(r["surface_m2"], 24.0, delta=1.5)

    def test_no_cut_when_area_is_consistent_or_unknown(self):
        from plan2cad import metres
        _, i1 = metres.compute_rooms(self._ents(), [dict(s="46 m²", pos=(4000, 1500), height=200, angle=0.0)], px_mm=20.0)
        _, i2 = metres.compute_rooms(self._ents(), [], px_mm=20.0)
        self.assertEqual((i1["decoupes_auto"], i2["decoupes_auto"]), (0, 0))


class FusionAuto(unittest.TestCase):
    def _ents(self):
        box = np.array([[0, 0], [8000, 0], [8000, 4000], [0, 4000], [0, 0.0]])
        return [dict(type="poly", layer="ARC-MURS-EXT", pts=box, closed=False),
                dict(type="poly", layer="ARC-MURS-INT", pts=np.array([[6000, 0], [6000, 4000.0]]), closed=False)]

    def test_small_room_takes_unlabelled_neighbour_when_it_matches_printed_area(self):
        from plan2cad import metres
        rooms, info = metres.compute_rooms(self._ents(), [dict(s="34 m²", pos=(3000, 2000), height=200, angle=0.0)], px_mm=20.0)
        self.assertEqual(info["fusions_auto"], 1)
        self.assertEqual(len(rooms), 1)
        self.assertAlmostEqual(rooms[0]["surface_m2"], 32.0, delta=1.0)

    def test_no_merge_when_area_already_fits(self):
        from plan2cad import metres
        rooms, info = metres.compute_rooms(self._ents(), [dict(s="24 m²", pos=(3000, 2000), height=200, angle=0.0)], px_mm=20.0)
        self.assertEqual(info["fusions_auto"], 0)
        self.assertEqual(len(rooms), 2)


class IndicateurAuto(unittest.TestCase):
    def test_modified_rooms_are_flagged(self):
        from plan2cad import metres
        box = np.array([[0, 0], [8000, 0], [8000, 4000], [0, 4000], [0, 0.0]])
        ents = [dict(type="poly", layer="ARC-MURS-EXT", pts=box, closed=False),
                dict(type="poly", layer="ARC-MURS-INT", pts=np.array([[6000, 0], [6000, 4000.0]]), closed=False)]
        rooms, _ = metres.compute_rooms(ents, [dict(s="34 m²", pos=(3000, 2000), height=200, angle=0.0)], px_mm=20.0)
        self.assertIn("fusion", rooms[0]["modification_auto"])
        self.assertEqual(metres.summarize(rooms)["modifiees_auto"], 1)
        ents2 = [ents[0], dict(type="poly", layer="ARC-MOBILIER", pts=np.array([[0, 2000], [8000, 2000.0]]), closed=False)]
        rooms2, _ = metres.compute_rooms([dict(type="poly", layer="ARC-MURS-EXT", pts=np.array([[0, 0], [8000, 0], [8000, 6000], [0, 6000], [0, 0.0]]), closed=False),
                                          dict(type="poly", layer="ARC-MOBILIER", pts=np.array([[300, 3000], [7700, 3000.0]]), closed=False)],
                                         [dict(s="24 m²", pos=(4000, 1500), height=200, angle=0.0)], px_mm=20.0)
        flagged = [r for r in rooms2 if r.get("modification_auto")]
        self.assertEqual(len(flagged), 1)
        self.assertIn("découpée", flagged[0]["modification_auto"])


class ChainesDeFacade(unittest.TestCase):
    def test_pieces_of_a_rounded_corner_are_joined_and_fitted(self):
        from plan2cad import scanclean
        from plan2cad.model import Poly
        t = np.linspace(0, np.pi / 2, 9)
        arc = np.c_[3000 * np.cos(t), 3000 * np.sin(t)]
        a = Poly(arc[:4], "ARC-MURS-EXT", False, 0.0, "arc")
        b = Poly(arc[3:7], "ARC-MURS-EXT", False, 0.0, "arc")
        c = Poly(arc[6:], "ARC-MURS-EXT", False, 0.0, "arc")
        out, n = scanclean.join_chains([a, b, c], ("ARC-MURS-EXT",))
        self.assertEqual((n, len(out)), (2, 1))
        out2, k = scanclean.fit_arcs(out, ("ARC-MURS-EXT",), 100.0)
        self.assertEqual(k, 1)

    def test_straight_walls_and_sharp_corners_are_not_joined(self):
        from plan2cad import scanclean
        from plan2cad.model import Poly
        w1 = Poly(np.array([[0, 0], [5000, 0.0]]), "ARC-MURS-EXT", False, 0.0, "arc")
        w2 = Poly(np.array([[5000, 0], [10000, 0.0]]), "ARC-MURS-EXT", False, 0.0, "arc")
        _, n = scanclean.join_chains([w1, w2], ("ARC-MURS-EXT",))
        self.assertEqual(n, 0)
        l1 = Poly(np.array([[0, 0], [3000, 0], [3000, 10.0]]), "ARC-MURS-EXT", False, 0.0, "arc")
        l2 = Poly(np.array([[3000, 10], [0, 3000], [0, 6000.0]]), "ARC-MURS-EXT", False, 0.0, "arc")
        _, n2 = scanclean.join_chains([l1, l2], ("ARC-MURS-EXT",), max_turn_deg=30.0)
        self.assertEqual(n2, 0)
