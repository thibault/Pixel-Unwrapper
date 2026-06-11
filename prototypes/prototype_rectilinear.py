# Regression harness for the rectilinear+45 layout solver.
#
# The solver itself lives in the addon (pixel_unwrapper.rectilinear); this
# script runs it on every seam island of every mesh object in the opened
# .blend file, verifies the result (orientation census, degenerate faces,
# overlaps, continuity, density extremes, direction coherence, vertex
# sums), and renders each layout to a PNG.
#
# Run headless on the test scene:
#   blender --background birch_adult.blend --python prototype_rectilinear.py
# Env vars:
#   OBJECT=TrunkAdultLOD0   sweep a single object (default: all meshes)
#   ONLY_ISLAND=island01    or just "1": restrict to one island
#   DEBUG_LAYOUT=1          per-face angle/direction/length dumps
#
# On TrunkAdultLOD0 every island is expected to pass with 0 failures.
import bpy
import bmesh
import os
import sys
from collections import defaultdict
from math import degrees

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uvdebug import UVCanvas

from pixel_unwrapper.rectilinear import (
    IslandLayout,
    edge_orientation,
    overlap_area,
    signed_area,
)


class VerifiedLayout(IslandLayout):
    """IslandLayout plus the verification suite and debug rendering."""

    def verify(self):
        print(f"\n===== [{self.name}] verification =====")
        fail = 0
        census = defaultdict(int)
        for f in self.faces:
            poly = self.polygon(f)
            for i in range(len(poly)):
                census[edge_orientation(poly[i], poly[(i + 1) % len(poly)])] += 1
        print(f"edge orientation census: {dict(census)}")
        if census.get("other", 0):
            fail += census["other"]

        for f in self.faces:
            poly = self.polygon(f)
            if abs(signed_area(poly)) < 0.5:
                print(f"FAIL f{f.index}: degenerate (area {signed_area(poly):.2f})")
                fail += 1

        overlaps = []
        for i, fa in enumerate(self.faces):
            for fb in self.faces[i + 1:]:
                inter = overlap_area(self.polygon(fa), self.polygon(fb))
                if inter > 0.01:
                    overlaps.append((fa.index, fb.index, inter))
        if overlaps:
            print(f"overlapping pairs: {[(a, b, round(x, 1)) for a, b, x in overlaps]}")
            fail += len(overlaps)
        else:
            print("no overlaps")

        # continuity across shared edges
        disc = []
        for f in self.faces:
            for e in f.edges:
                other = self.edge_partner(f, e)
                if other is None or other.index < f.index:
                    continue
                for v in e.verts:
                    pa = self.pos.get((f.index, v.index))
                    pb = self.pos.get((other.index, v.index))
                    if pa is not None and pb is not None and (pa - pb).length > 1e-6:
                        gap = pb - pa
                        disc.append((f.index, other.index, v.index, (round(gap.x, 1), round(gap.y, 1))))
        print(f"continuity violations: {len(disc)}")
        for fi, oi, vi, gap in disc:
            print(f"  f{fi}/f{oi} at v{vi}: gap {gap}")
        fail += len(disc)

        worst = []
        for f in self.faces:
            poly = self.polygon(f)
            loops = self.loops_of(f)
            for i in range(len(poly)):
                uv_len = (poly[i] - poly[(i + 1) % len(poly)]).length
                ideal = loops[i].edge.calc_length() * self.density
                worst.append((uv_len / ideal, f.index, loops[i].edge.index))
        worst.sort()
        lo = ", ".join(f"f{fi}/e{ei}:{r:.2f}" for r, fi, ei in worst[:3])
        hi = ", ".join(f"f{fi}/e{ei}:{r:.2f}" for r, fi, ei in worst[-3:])
        print(f"density ratio extremes: low [{lo}] high [{hi}]")

        # direction coherence on every shared edge (non-tree edges included)
        dir_bad = []
        for f in self.faces:
            for si, loop in enumerate(self.loops_of(f)):
                other = self.edge_partner(f, loop.edge)
                if other is None or other.index < f.index:
                    continue
                oslot = next(osi for osi, ol in enumerate(self.loops_of(other)) if ol.edge == loop.edge)
                df = self.edge_dir[(f.index, si)]
                dg = self.edge_dir[(other.index, oslot)]
                if (df + 4) % 8 != dg:
                    dir_bad.append((f.index, other.index, loop.edge.index, df, dg))
        if dir_bad:
            print(f"direction mismatches on shared edges: {dir_bad}")

        closed = self.closed_fan_verts()
        sums = defaultdict(int)
        for f in self.faces:
            for si, loop in enumerate(self.loops_of(f)):
                sums[loop.vert.index] += self.corner_angle[(f.index, si)]
        bad_sums = {vi: sums[vi] for vi in closed if sums[vi] != 360}
        if bad_sums:
            print(f"closed verts with sum != 360: {bad_sums}")

        for msg in self.failures:
            print(f"FAIL {msg}")
        fail += len(self.failures)
        print(f"TOTAL FAILURES: {fail}")
        return fail

    def render(self, path):
        canvas = UVCanvas()
        for f in self.faces:
            poly = self.polygon(f)
            color = {3: (1, 0.35, 0.35, 1), 4: (1, 1, 1, 1)}.get(len(poly), (0.4, 0.6, 1, 1))
            for i in range(len(poly)):
                canvas.add_segment(poly[i], poly[(i + 1) % len(poly)], color)
        canvas.save(path, texel_size=1.0)

    def dump_debug(self):
        print(f"\n[{self.name}] per-face corner angles (3d -> snapped) and edge dirs:")
        dir_names = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
        for f in self.faces:
            parts = []
            for si, loop in enumerate(self.loops_of(f)):
                a3d = degrees(loop.calc_angle())
                snapped = self.corner_angle[(f.index, si)]
                d = self.edge_dir.get((f.index, si))
                parts.append(f"v{loop.vert.index}:{a3d:.0f}->{snapped} "
                             f"e{loop.edge.index}:{dir_names[d] if d is not None else '?'}:"
                             f"{self.edge_len.get((f.index, si), '?')}")
            print(f"  f{f.index}[{len(f.loops)}] {' | '.join(parts)}")

    def run(self, path, debug=False):
        self.solve()
        if debug:
            self.dump_debug()
        fails = self.verify()
        self.render(path)
        return fails


def discover_islands(bm):
    """All seam islands of the mesh: faces connected via non-seam edges."""
    def connected(face):
        for e in face.edges:
            if not e.seam:
                for of in e.link_faces:
                    if of != face:
                        yield of

    remaining = set(bm.faces)
    islands = []
    while remaining:
        start = next(iter(remaining))
        comp = []
        stack = [start]
        while stack:
            f = stack.pop()
            if f in remaining:
                remaining.remove(f)
                comp.append(f)
                stack.extend(connected(f))
        islands.append(sorted(comp, key=lambda f: f.index))
    islands.sort(key=lambda comp: comp[0].index)
    return islands


def sweep_object(obj, only, debug, output_dir):
    """Run the layout on every seam island of one mesh object."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()

    summary = []
    for i, comp in enumerate(discover_islands(bm)):
        name = f"island{i:02d}"
        if only and name != only and only != str(i):
            continue
        layout = VerifiedLayout(comp, density=16.0, name=name, verbose=True)
        fails = layout.run(f"{output_dir}/rectilinear_{obj.name}_{name}.png", debug=debug)
        kinds = defaultdict(int)
        for f in comp:
            kinds[len(f.verts)] += 1
        shape = "+".join(f"{n}x{k}gon" for k, n in sorted(kinds.items()))
        summary.append((name, len(comp), shape, len(layout.virtual_cuts), fails))

    print(f"\n===== SWEEP SUMMARY: {obj.name} =====")
    print(f"{'island':10} {'faces':>5} {'composition':24} {'cuts':>4} {'failures':>8}")
    for name, nfaces, shape, cuts, fails in summary:
        flag = "" if fails == 0 else "  <-- ATTENTION"
        print(f"{name:10} {nfaces:>5} {shape:24} {cuts:>4} {fails:>8}{flag}")

    bm.free()
    return summary


only = os.environ.get("ONLY_ISLAND")
debug = bool(os.environ.get("DEBUG_LAYOUT"))
obj_filter = os.environ.get("OBJECT")
output_dir = "/tmp/pixunwrap"
os.makedirs(output_dir, exist_ok=True)

grand_total = []
for scene_obj in bpy.data.objects:
    if scene_obj.type != "MESH" or not scene_obj.data.polygons:
        continue
    if obj_filter and scene_obj.name != obj_filter:
        continue
    rows = sweep_object(scene_obj, only, debug, output_dir)
    grand_total.extend((scene_obj.name, *row) for row in rows)

print("\n===== GRAND TOTAL =====")
bad = [(o, n, fails) for o, n, _, _, _, fails in grand_total if fails]
print(f"objects: {len({o for o, *_ in grand_total})}, islands: {len(grand_total)}, "
      f"clean: {len(grand_total) - len(bad)}, with failures: {len(bad)}")
for o, n, fails in bad:
    print(f"  {o}/{n}: {fails} failures")
