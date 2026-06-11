# Generalized pixel-layout prototype: rectilinear-plus-45 embedding.
#
# General pipeline for any island made of quads / tris / small ngons,
# producing a pixel-coherent layout (quads = texel-aligned rectangles,
# triangles = 45-45-90 wedges, occasional chamfered quads):
#
#   Phase 0  Cut-to-disk: an island with b boundary loops has chi = 2-b;
#            connect boundary components with shortest cut paths until the
#            island is a disk. Existing internal seams count as connectors;
#            interior-terminating slits are darts and do not change chi.
#   Phase A  Snap every face-corner angle to {45, 90, 135, 180} degrees.
#            Quads are strongly biased to all-90 (3D fidelity only picks
#            WHICH corner deviates); tris are always 45-45-90. Constraints:
#            per-face sum = (n-2)*180, and 360 around every closed-fan vert
#            (including glued slit ends).
#   Phase B  Local search over +-45 corner pairs, then propagate edge
#            directions (multiples of 45) from the angles. Objective, in
#            order: shared-edge direction conflicts (holonomy), closure
#            feasibility (continuous least squares), estimated overlap
#            (float-length placement), diagonal edge count, 3D fidelity.
#   Phase C  Integer edge lengths: unify variables tied by equality rows,
#            iterative floor/ceil rounding (catches parity traps), greedy
#            global repair, seeded stochastic chain repair. Closure rows =
#            per-face closure + symbolic shared-edge equality (cycles) +
#            slit side-equality when both slit ends are glued.
#   Phase D  Place vertices by BFS over faces; verify continuity, overlap,
#            orientation census, density; render to PNG.
#
# Run headless on the test scene:
#   blender --background birch_adult.blend --python prototype_rectilinear.py
# Env vars: ONLY_ISLAND=stump|junction, DEBUG_LAYOUT=1.
# The stump island is the regression case (expects 0 failures); the
# 4-branch junction (chi = -3) is the hard case.
import bpy
import bmesh
import os
import random as pyrandom
import sys
from collections import defaultdict, deque
from math import degrees, sqrt

import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uvdebug import UVCanvas
from geom import signed_area, overlap_area, polygon_angles, edge_orientation

DENSITY = 16.0
ALLOWED = (45, 90, 135, 180)

# Directions: multiples of 45 degrees. Diagonal entries are NOT normalized:
# a diagonal edge with length-variable k spans (±k, ±k) texels.
DIR_VEC = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]


def is_diag(d):
    return d % 2 == 1


class IslandLayout:
    """Compute a rectilinear+45 pixel layout for one seam island."""

    def __init__(self, name, faces, island_set):
        self.name = name
        self.faces = faces
        self.island_set = island_set
        self.corner_angle = {}   # (face_idx, loop_slot) -> snapped degrees
        self.edge_dir = {}       # (face_idx, loop_slot) -> 0..7
        self.edge_len = {}       # (face_idx, loop_slot) -> int texels (axis steps for diagonals)
        self.pos = {}            # (face_idx, vert_idx) -> Vector
        self.failures = []
        self.cut_candidates = []
        self.virtual_cuts = set()  # edge indices treated as seams (auto cut-to-disk)

    # -- helpers ----------------------------------------------------------
    def loops_of(self, face):
        return list(face.loops)

    def in_island(self, face):
        return face.index in self.island_set

    def edge_partner(self, face, edge):
        if edge.seam or edge.index in self.virtual_cuts:
            return None
        for of in edge.link_faces:
            if of != face and self.in_island(of):
                return of
        return None

    def cut_to_disk(self):
        """Connect all outer boundary loops with shortest cut paths.

        An island with b boundary loops (genus 0) has chi = 2 - b; a rigid
        rectilinear layout needs a disk (chi = 1). Each cut arc joining two
        distinct boundary components raises chi by one. The cut edges are
        treated like seams for the rest of the pipeline.
        """
        import heapq

        outer_edges = []
        for f in self.faces:
            for e in f.edges:
                inside = [of for of in e.link_faces if self.in_island(of)]
                if len(inside) < 2 and e not in outer_edges:
                    outer_edges.append(e)

        # Boundary components as vert sets. Existing internal seams count as
        # connectors: a slit that links two boundary loops already cuts the
        # topology there (e.g. the stump's e69), so no extra cut is needed.
        adj = defaultdict(set)
        for e in outer_edges + self.internal_seams():
            a, b = e.verts
            adj[a.index].add(b.index)
            adj[b.index].add(a.index)
        comps = []
        remaining = set(adj.keys())
        while remaining:
            start = next(iter(remaining))
            comp = set()
            stack = [start]
            while stack:
                vi = stack.pop()
                if vi in comp:
                    continue
                comp.add(vi)
                stack.extend(adj[vi] - comp)
            remaining -= comp
            comps.append(comp)

        if len(comps) <= 1:
            return

        # Interior edge graph for Dijkstra. Weight = 3D length, heavily
        # penalized next to non-quads: cutting through a singularity
        # cluster folds its wedge triangles onto each other, so cuts should
        # route through clean quad strips.
        island_edges = {}
        vert_edges = defaultdict(list)
        edge_weight = {}
        for f in self.faces:
            for e in f.edges:
                if e.seam or e in outer_edges or e.index in island_edges:
                    continue
                island_edges[e.index] = e
                vert_edges[e.verts[0].index].append(e)
                vert_edges[e.verts[1].index].append(e)
                touches_nonquad = any(
                    len(of.verts) != 4 for v in e.verts for of in v.link_faces
                    if self.in_island(of))
                edge_weight[e.index] = e.calc_length() * (8.0 if touches_nonquad else 1.0)

        while len(comps) > 1:
            base = comps[0]
            target_of = {}
            for ci, comp in enumerate(comps[1:], start=1):
                for vi in comp:
                    target_of[vi] = ci
            dist = {vi: 0.0 for vi in base}
            prev_edge = {}
            heap = [(0.0, vi) for vi in base]
            heapq.heapify(heap)
            hit = None
            while heap:
                d, vi = heapq.heappop(heap)
                if d > dist.get(vi, float("inf")):
                    continue
                if vi in target_of and vi not in base:
                    hit = vi
                    break
                for e in vert_edges[vi]:
                    if e.index in self.virtual_cuts:
                        continue
                    other = e.verts[0].index if e.verts[1].index == vi else e.verts[1].index
                    nd = d + edge_weight[e.index]
                    if nd < dist.get(other, float("inf")):
                        dist[other] = nd
                        prev_edge[other] = (e, vi)
                        heapq.heappush(heap, (nd, other))
            if hit is None:
                self.failures.append("cut-to-disk: no path between boundary components")
                return
            path = []
            vi = hit
            while vi not in base:
                e, parent = prev_edge[vi]
                path.append(e)
                vi = parent
            for e in path:
                self.virtual_cuts.add(e.index)
            joined = comps.pop(target_of[hit])
            path_verts = {v.index for e in path for v in e.verts}
            comps[0] = base | joined | path_verts
            print(f"[{self.name}] cut-to-disk: cut along edges "
                  f"{[e.index for e in path]} (verts {sorted(path_verts)})")

    def internal_seams(self):
        """Seam edges whose both sides are island faces (slits in the UV map)."""
        result = []
        for f in self.faces:
            for e in f.edges:
                if e.seam and e not in result:
                    inside = [of for of in e.link_faces if self.in_island(of)]
                    if len(inside) == 2:
                        result.append(e)
        return result

    def outer_boundary_verts(self):
        """Verts on the island's outer boundary or on an auto-cut path."""
        outer = set()
        for f in self.faces:
            for e in f.edges:
                inside = [of for of in e.link_faces if self.in_island(of)]
                if len(inside) < 2 or e.index in self.virtual_cuts:
                    outer.add(e.verts[0].index)
                    outer.add(e.verts[1].index)
        return outer

    def slit_glued_verts(self):
        """Verts where a slit terminates AND stays glued.

        A slit's middle verts split into two UV copies. Its end vert is
        glued only when it touches no outer-boundary edge — a slit mouth
        that reaches the island boundary opens up freely.
        """
        count = defaultdict(int)
        for e in self.internal_seams():
            count[e.verts[0].index] += 1
            count[e.verts[1].index] += 1
        outer = self.outer_boundary_verts()
        return {vi for vi, c in count.items() if c == 1 and vi not in outer}

    def closed_fan_verts(self):
        """Verts whose island face-fan forms a closed cycle.

        These need their corner angles to sum to exactly 360. Fan links are
        shared non-seam edges, plus internal seam edges at the vert where
        their slit terminates (the slit is glued there).
        """
        faces_at = defaultdict(list)
        for f in self.faces:
            for v in f.verts:
                faces_at[v.index].append(f)
        glued = self.slit_glued_verts()
        internal = set(e.index for e in self.internal_seams())

        closed = set()
        for vi, vfaces in faces_at.items():
            if len(vfaces) < 3:
                continue
            neighbor_count = defaultdict(int)
            links = 0
            for f in vfaces:
                for e in f.edges:
                    if vi not in [vv.index for vv in e.verts]:
                        continue
                    other = self.edge_partner(f, e)
                    if other is None and e.index in internal and vi in glued:
                        other = next((of for of in e.link_faces if of != f and self.in_island(of)), None)
                    if other is not None and other in vfaces:
                        neighbor_count[f.index] += 1
                        links += 1
            is_cycle = (links == 2 * len(vfaces)
                        and all(neighbor_count[f.index] == 2 for f in vfaces))
            if is_cycle:
                closed.add(vi)
        return closed

    def slit_paths(self):
        """Maximal paths of internal seam edges. Returns lists of edges."""
        slits = self.internal_seams()
        edges_at = defaultdict(list)
        for e in slits:
            edges_at[e.verts[0].index].append(e)
            edges_at[e.verts[1].index].append(e)

        paths = []
        unused = set(e.index for e in slits)
        for e in slits:
            if e.index not in unused:
                continue
            path = deque([e])
            unused.discard(e.index)
            for end_vert, append in ((e.verts[0], path.appendleft), (e.verts[1], path.append)):
                v = end_vert
                while True:
                    nxt = [oe for oe in edges_at[v.index] if oe.index in unused]
                    if len(edges_at[v.index]) != 2 or not nxt:
                        break
                    oe = nxt[0]
                    unused.discard(oe.index)
                    append(oe)
                    v = oe.verts[0] if oe.verts[1].index == v.index else oe.verts[1]
            paths.append(list(path))
        return paths

    # -- Phase A ----------------------------------------------------------
    def corner_cost(self, key, value, actual):
        """Cost of assigning *value* to a corner.

        Rectangles are the strong prior: quads pay heavily for non-90
        corners, so 45/135 chamfers only appear where vertex constraints
        force them. 3D fidelity is a weak tie-breaker that decides WHICH
        corner deviates.
        """
        fi, si = key
        n = len(bm.faces[fi].loops)
        fidelity = abs(value - actual[key]) * 0.1
        if n == 3:
            shape = 0 if value in (45, 90) else 1000
        elif n == 4:
            shape = abs(value - 90) / 45 * 50
        else:
            shape = abs(value - 90) / 45 * 10
        return fidelity + shape

    def snap_angles(self):
        actual = {}
        for f in self.faces:
            for si, loop in enumerate(self.loops_of(f)):
                actual[(f.index, si)] = degrees(loop.calc_angle())

        # Initialize with the shape prior, not raw 3D snapping
        for f in self.faces:
            n = len(f.loops)
            keys = [(f.index, si) for si in range(n)]
            if n == 3:
                # always 45-45-90; the widest 3D corner takes the 90
                widest = max(keys, key=lambda k: actual[k])
                for k in keys:
                    self.corner_angle[k] = 90 if k == widest else 45
            elif n == 4:
                for k in keys:
                    self.corner_angle[k] = 90
            else:
                for k in keys:
                    self.corner_angle[k] = min(ALLOWED, key=lambda v: abs(v - actual[k]))

        def face_sum_repair(f):
            n = len(f.loops)
            target = (n - 2) * 180
            keys = [(f.index, si) for si in range(n)]
            guard = 0
            while sum(self.corner_angle[k] for k in keys) != target and guard < 50:
                guard += 1
                deficit = target - sum(self.corner_angle[k] for k in keys)
                step = 45 if deficit > 0 else -45
                best, best_cost = None, None
                for k in keys:
                    new = self.corner_angle[k] + step
                    if not (45 <= new <= 180):
                        continue
                    cost = (self.corner_cost(k, new, actual)
                            - self.corner_cost(k, self.corner_angle[k], actual))
                    if best_cost is None or cost < best_cost:
                        best, best_cost = k, cost
                self.corner_angle[best] += step

        for f in self.faces:
            face_sum_repair(f)

        # Closed-fan vertex sums: repair with paired +-45 inside one face
        closed = self.closed_fan_verts()
        corner_at_vert = defaultdict(list)
        for f in self.faces:
            for si, loop in enumerate(self.loops_of(f)):
                corner_at_vert[loop.vert.index].append((f.index, si))

        def vert_sum(vi):
            return sum(self.corner_angle[k] for k in corner_at_vert[vi])

        interior = [vi for vi in corner_at_vert if vi in closed]
        bverts = {vi for vi in corner_at_vert if vi not in closed}
        guard = 0
        while guard < 200:
            guard += 1
            bad = [(vi, vert_sum(vi) - 360) for vi in interior if vert_sum(vi) != 360]
            if not bad:
                break
            vi, surplus = bad[0]
            step = -45 if surplus > 0 else 45
            best = None
            best_cost = None
            for k in corner_at_vert[vi]:
                fi, si = k
                f = bm.faces[fi]
                n = len(f.loops)
                new = self.corner_angle[k] + step
                if not (45 <= new <= 180):
                    continue
                for sj in range(n):
                    if sj == si:
                        continue
                    k2 = (fi, sj)
                    partner_vert = self.loops_of(f)[sj].vert.index
                    new2 = self.corner_angle[k2] - step
                    if not (45 <= new2 <= 180):
                        continue
                    cost = (self.corner_cost(k, new, actual)
                            - self.corner_cost(k, self.corner_angle[k], actual)
                            + self.corner_cost(k2, new2, actual)
                            - self.corner_cost(k2, self.corner_angle[k2], actual))
                    # prefer dumping the compensation on a boundary vert or
                    # a vert that is off in the opposite direction
                    if partner_vert in bverts:
                        cost -= 10
                    elif (vert_sum(partner_vert) - 360) * step < 0:
                        cost -= 20
                    elif vert_sum(partner_vert) == 360:
                        cost += 100  # would break a satisfied vert
                    if best_cost is None or cost < best_cost:
                        best, best_cost = (k, k2), cost
            if best is None:
                self.cut_candidates.append(vi)
                interior.remove(vi)
                continue
            k, k2 = best
            self.corner_angle[k] += step
            self.corner_angle[k2] -= step

        leftover = [(vi, vert_sum(vi) - 360) for vi in interior if vert_sum(vi) != 360]
        for vi, surplus in leftover:
            self.cut_candidates.append(vi)
        if self.cut_candidates:
            print(f"[{self.name}] phase A: unresolved verts (cut candidates): {sorted(set(self.cut_candidates))}")
        return actual

    # -- Phase B ----------------------------------------------------------
    def compute_directions(self, corner_angle, seed_dir=0):
        """Propagate edge directions from the corner angles. Returns dirs dict."""
        edge_dir = {}

        def assign_face(f, slot, direction):
            n = len(f.loops)
            dirs = [None] * n
            dirs[slot] = direction
            for i in range(1, n):
                si = (slot + i) % n
                prev = dirs[(slot + i - 1) % n]
                interior = corner_angle[(f.index, si)]
                turn = (4 - interior // 45) % 8
                dirs[si] = (prev + turn) % 8
            for si in range(n):
                edge_dir[(f.index, si)] = dirs[si]

        seen = set()
        for seed in self.faces:
            if seed.index in seen:
                continue
            assign_face(seed, 0, seed_dir)
            seen.add(seed.index)
            queue = deque([seed])
            while queue:
                f = queue.popleft()
                for si, loop in enumerate(self.loops_of(f)):
                    other = self.edge_partner(f, loop.edge)
                    if other is None or other.index in seen:
                        continue
                    oslot = next(osi for osi, ol in enumerate(self.loops_of(other)) if ol.edge == loop.edge)
                    assign_face(other, oslot, (edge_dir[(f.index, si)] + 4) % 8)
                    seen.add(other.index)
                    queue.append(other)
        return edge_dir

    def count_diagonals(self, edge_dir):
        """Number of distinct edges laid out diagonally."""
        diag = set()
        for f in self.faces:
            for si, loop in enumerate(self.loops_of(f)):
                if is_diag(edge_dir[(f.index, si)]):
                    other = self.edge_partner(f, loop.edge)
                    key = loop.edge.index if other is not None else (loop.edge.index, f.index)
                    diag.add(key)
        return len(diag)

    def count_dir_conflicts(self, edge_dir):
        """Shared edges whose two sides disagree on direction (holonomy defects)."""
        conflicts = 0
        for f in self.faces:
            for si, loop in enumerate(self.loops_of(f)):
                other = self.edge_partner(f, loop.edge)
                if other is None or other.index < f.index:
                    continue
                oslot = next(osi for osi, ol in enumerate(self.loops_of(other)) if ol.edge == loop.edge)
                if (edge_dir[(f.index, si)] + 4) % 8 != edge_dir[(other.index, oslot)]:
                    conflicts += 1
        return conflicts

    def minimize_diagonals(self, actual):
        """Local search over corner-angle assignments to reduce diagonal edges.

        Moves are +-45 pairs inside one face (preserving the face sum) at
        vertices without a closed-fan constraint, plus the global 45-degree
        rotation of the whole island. Each move is evaluated by full
        direction propagation — cheap at island scale.
        """
        closed = self.closed_fan_verts()

        def fidelity():
            return sum(abs(self.corner_angle[k] - actual[k]) for k in self.corner_angle)

        def moves():
            for f in self.faces:
                n = len(f.loops)
                loops = self.loops_of(f)
                for si in range(n):
                    for sj in range(n):
                        if si == sj:
                            continue
                        vi = loops[si].vert.index
                        vj = loops[sj].vert.index
                        if vi in closed or vj in closed:
                            continue
                        ki, kj = (f.index, si), (f.index, sj)
                        hi, lo = self.corner_angle[ki] + 45, self.corner_angle[kj] - 45
                        if n == 3:
                            ok = {hi, lo} <= {45, 90}
                        else:
                            ok = 45 <= hi <= 180 and 45 <= lo <= 180
                        if ok:
                            yield (ki, kj)

        def evaluate():
            dirs = self.compute_directions(self.corner_angle)
            conflicts = self.count_dir_conflicts(dirs)
            if conflicts:
                return (conflicts, 9999, 9999, self.count_diagonals(dirs), fidelity())
            feas, overlap = self.closure_feasibility(dirs, with_overlap=True)
            return (conflicts, round(feas), round(overlap),
                    self.count_diagonals(dirs), fidelity())

        best_key = evaluate()
        for _round in range(100):
            best_move = None
            for ki, kj in moves():
                self.corner_angle[ki] += 45
                self.corner_angle[kj] -= 45
                key = evaluate()
                if key < best_key:
                    best_key = key
                    best_move = (ki, kj)
                self.corner_angle[ki] -= 45
                self.corner_angle[kj] += 45
            if best_move is None:
                break
            ki, kj = best_move
            self.corner_angle[ki] += 45
            self.corner_angle[kj] -= 45

        # Global frame: a fully rotated island would have fewer diagonals
        # with a diagonal seed.
        self.edge_dir = self.compute_directions(self.corner_angle, 0)
        rotated = self.compute_directions(self.corner_angle, 1)
        if self.count_diagonals(rotated) < self.count_diagonals(self.edge_dir):
            self.edge_dir = rotated
        print(f"[{self.name}] search result: dir-conflicts {best_key[0]}, "
              f"closure-residual {best_key[1]}, est-overlap {best_key[2]}, "
              f"diagonals {self.count_diagonals(self.edge_dir)}")

    # -- Phase C ----------------------------------------------------------
    def build_length_system(self, edge_dir):
        """Closure constraint system for integer edge lengths.

        One variable per shared (non-seam, in-island) edge; per-side
        variable for boundary/seam edges. Returns (closure_rows, priors,
        slot_var) where closure_rows holds {var: coef} dicts, two per face.
        """
        var_of = {}
        priors = []
        slot_var = {}

        def var_for(f, si, loop):
            edge = loop.edge
            other = self.edge_partner(f, edge)
            key = ("shared", edge.index) if other is not None else ("side", edge.index, f.index)
            if key not in var_of:
                var_of[key] = len(priors)
                length3d = edge.calc_length() * DENSITY
                if is_diag(edge_dir[(f.index, si)]):
                    length3d /= sqrt(2)
                priors.append(max(1.0, length3d))
            return var_of[key]

        closure_rows = []
        for f in self.faces:
            row_x = {}
            row_y = {}
            for si, loop in enumerate(self.loops_of(f)):
                v = var_for(f, si, loop)
                slot_var[(f.index, si)] = v
                dx, dy = DIR_VEC[edge_dir[(f.index, si)]]
                row_x[v] = row_x.get(v, 0) + dx
                row_y[v] = row_y.get(v, 0) + dy
            closure_rows.append(row_x)
            closure_rows.append(row_y)

        # Cycle closure: walk all faces symbolically (positions as linear
        # functions of the length variables) and require both sides of every
        # shared edge to agree. On non-disk islands (the junction has extra
        # boundary loops at each branch) per-face closure alone leaves
        # translational holonomy around the holes; these rows capture it.
        sym = {}

        def sym_add(base, v, dx, dy):
            out = dict(base)
            if dx or dy:
                cx, cy = out.get(v, (0, 0))
                out[v] = (cx + dx, cy + dy)
            return out

        placed = set()
        for seed in self.faces:
            if seed.index in placed:
                continue
            self.walk_symbolic(seed, 0, {}, sym, slot_var, edge_dir, sym_add)
            placed.add(seed.index)
            queue = deque([seed])
            while queue:
                f = queue.popleft()
                for si, loop in enumerate(self.loops_of(f)):
                    other = self.edge_partner(f, loop.edge)
                    if other is None or other.index in placed:
                        continue
                    oslot = next(osi for osi, ol in enumerate(self.loops_of(other)) if ol.edge == loop.edge)
                    start_vert = self.loops_of(other)[oslot].vert
                    self.walk_symbolic(other, oslot, sym[(f.index, start_vert.index)],
                                       sym, slot_var, edge_dir, sym_add)
                    placed.add(other.index)
                    queue.append(other)

        seen_rows = set()
        for f in self.faces:
            for e in f.edges:
                other = self.edge_partner(f, e)
                if other is None or other.index < f.index:
                    continue
                for vert in e.verts[:1]:
                    a = sym[(f.index, vert.index)]
                    b = sym[(other.index, vert.index)]
                    row_x = {}
                    row_y = {}
                    for v in set(a) | set(b):
                        ax, ay = a.get(v, (0, 0))
                        bx, by = b.get(v, (0, 0))
                        if ax != bx:
                            row_x[v] = ax - bx
                        if ay != by:
                            row_y[v] = ay - by
                    for row in (row_x, row_y):
                        if row:
                            sig = tuple(sorted(row.items()))
                            if sig not in seen_rows:
                                seen_rows.add(sig)
                                closure_rows.append(row)

        # Slit closure: both sides of an internal-seam path span the same
        # vector between its end verts — only when BOTH ends are glued
        # (an end at the outer boundary opens freely).
        glued = self.slit_glued_verts()
        for path in self.slit_paths():
            if len(path) == 1:
                start_vert = path[0].verts[0]
            else:
                start_vert = next(v for v in path[0].verts if v not in path[1].verts)
            end_vert = start_vert
            for edge in path:
                end_vert = edge.verts[0] if edge.verts[1].index == end_vert.index else edge.verts[1]
            if start_vert.index not in glued or end_vert.index not in glued:
                continue
            row_x = {}
            row_y = {}
            for edge in path:
                sides = [of for of in edge.link_faces if self.in_island(of)]
                for side_sign, f in zip((1, -1), sides):
                    si = next(si for si, l in enumerate(self.loops_of(f)) if l.edge == edge)
                    v = slot_var.get((f.index, si))
                    if v is None:
                        v = var_for(f, si, self.loops_of(f)[si])
                    walk_sign = 1 if self.loops_of(f)[si].vert.index == start_vert.index else -1
                    dx, dy = DIR_VEC[edge_dir[(f.index, si)]]
                    coef = side_sign * walk_sign
                    row_x[v] = row_x.get(v, 0) + coef * dx
                    row_y[v] = row_y.get(v, 0) + coef * dy
                start_vert = edge.verts[0] if edge.verts[1].index == start_vert.index else edge.verts[1]
            closure_rows.append(row_x)
            closure_rows.append(row_y)
        return closure_rows, priors, slot_var

    def walk_symbolic(self, f, slot, start, sym, slot_var, edge_dir, sym_add):
        """Assign symbolic positions to one face's verts from a start expression."""
        n = len(f.loops)
        loops = self.loops_of(f)
        cur = start
        for i in range(n):
            si = (slot + i) % n
            key = (f.index, loops[si].vert.index)
            if key not in sym:
                sym[key] = cur
            else:
                cur = sym[key] if i == 0 else cur
            dx, dy = DIR_VEC[edge_dir[(f.index, si)]]
            cur = sym_add(cur, slot_var[(f.index, si)], dx, dy)

    def closure_feasibility(self, edge_dir, with_overlap=False):
        """How well continuous lengths can satisfy closure near the priors.

        Returns (residual, overlap): the closure residual (texels) of the
        weighted least-squares solution plus a below-1 length penalty, and —
        when requested and the residual is small — the total pairwise
        overlap area of a quick float-length placement.
        """
        closure_rows, priors, slot_var = self.build_length_system(edge_dir)
        solution = self.solve_continuous(closure_rows, priors)
        residual = 0.0
        for row in closure_rows:
            residual += sum(solution[v] * coef for v, coef in row.items()) ** 2
        penalty = sum(max(0.0, 1.0 - x) for x in solution)
        feas = sqrt(residual) + penalty

        overlap = 0.0
        if with_overlap and feas < 1.0:
            lengths = {key: solution[v] for key, v in slot_var.items()}
            pos = self.compute_positions(edge_dir, lengths)
            polys = []
            for f in self.faces:
                polys.append([pos[(f.index, l.vert.index)] for l in f.loops])
            for i in range(len(polys)):
                for j in range(i + 1, len(polys)):
                    overlap += overlap_area(polys[i], polys[j])
        return feas, overlap

    @staticmethod
    def solve_continuous(closure_rows, priors, fixed=None):
        nvar = len(priors)
        closure_w = 200.0
        a_mat = np.zeros((len(closure_rows) + nvar, nvar))
        b_vec = np.zeros(len(closure_rows) + nvar)
        for ri, row in enumerate(closure_rows):
            for v, coef in row.items():
                a_mat[ri, v] = coef * closure_w
        for v in range(nvar):
            a_mat[len(closure_rows) + v, v] = 1.0
            b_vec[len(closure_rows) + v] = priors[v]
        if fixed:
            # substitute fixed values into the system
            for v, val in fixed.items():
                b_vec -= a_mat[:, v] * val
                a_mat[:, v] = 0
        solution = np.linalg.lstsq(a_mat, b_vec, rcond=None)[0]
        if fixed:
            for v, val in fixed.items():
                solution[v] = val
        return solution

    def solve_lengths(self):
        raw_rows, raw_priors, raw_slot_var = self.build_length_system(self.edge_dir)

        # Unify variables tied by equality rows (a - b = 0): opposite sides
        # of rectangles, triangle legs, cycle equalities. This removes the
        # cascade traps that defeat greedy integer repair.
        parent = list(range(len(raw_priors)))

        def find(v):
            while parent[v] != v:
                parent[v] = parent[parent[v]]
                v = parent[v]
            return v

        def reduce_row(row):
            out = {}
            for v, coef in row.items():
                r = find(v)
                out[r] = out.get(r, 0) + coef
            return {v: c for v, c in out.items() if c != 0}

        changed = True
        while changed:
            changed = False
            for row in raw_rows:
                red = reduce_row(row)
                if len(red) == 2:
                    (v1, c1), (v2, c2) = red.items()
                    if c1 == -c2:
                        parent[find(v1)] = find(v2)
                        changed = True

        groups = defaultdict(list)
        for v in range(len(raw_priors)):
            groups[find(v)].append(v)
        rep_index = {rep: i for i, rep in enumerate(sorted(groups))}
        nvar = len(rep_index)
        priors = [0.0] * nvar
        for rep, members in groups.items():
            priors[rep_index[rep]] = sum(raw_priors[m] for m in members) / len(members)

        closure_rows = []
        seen = set()
        for row in raw_rows:
            red = reduce_row(row)
            red = {rep_index[v]: c for v, c in red.items()}
            if not red:
                continue
            sig = tuple(sorted(red.items()))
            if sig not in seen:
                seen.add(sig)
                closure_rows.append(red)

        # expand slot_var to reduced variable indices
        slot_var = {key: rep_index[find(v)] for key, v in raw_slot_var.items()}

        var_rows = defaultdict(list)
        for ri, row in enumerate(closure_rows):
            for v in row:
                var_rows[v].append(ri)

        def row_error(lengths, ri):
            return abs(sum(lengths[v] * coef for v, coef in closure_rows[ri].items()))

        def total_error(lengths):
            return sum(row_error(lengths, ri) for ri in range(len(closure_rows)))

        def round_lengths(attempt_priors):
            """Iterative rounding with floor/ceil testing: fix the variable
            closest to an integer, choosing the side that keeps the remaining
            continuous system most feasible (catches parity traps)."""
            fixed = {}
            solution = self.solve_continuous(closure_rows, attempt_priors)

            def residual_with(fix):
                sol = self.solve_continuous(closure_rows, attempt_priors, fix)
                err = 0.0
                for row in closure_rows:
                    err += sum(sol[v] * c for v, c in row.items()) ** 2
                return err, sol

            for _ in range(nvar):
                free = [v for v in range(nvar) if v not in fixed]
                if not free:
                    break
                v = min(free, key=lambda v: abs(solution[v] - round(solution[v])))
                lo = max(1, int(np.floor(solution[v])))
                hi = max(1, int(np.ceil(solution[v])))
                if lo == hi:
                    fixed[v] = lo
                    if len(fixed) < nvar:
                        solution = self.solve_continuous(closure_rows, attempt_priors, fixed)
                    continue
                err_lo, sol_lo = residual_with({**fixed, v: lo})
                err_hi, sol_hi = residual_with({**fixed, v: hi})
                if err_lo <= err_hi:
                    fixed[v] = lo
                    solution = sol_lo
                else:
                    fixed[v] = hi
                    solution = sol_hi
            return [fixed[v] for v in range(nvar)]

        def repair(lengths, rng_seed):
            """Greedy globally-aware integer repair + stochastic backstop.

            Greedy: apply the +-1 bump that most reduces total closure error
            (a local per-face repair oscillates on shared edges). Backstop:
            closure errors sometimes need a CHAIN of bumps passing through
            zero-gain states before reaching a free boundary edge; a seeded
            biased random walk escapes those plateaus.
            """
            current = total_error(lengths)
            for _step in range(400):
                if current == 0:
                    return
                best = None
                best_gain = 0
                for v in range(nvar):
                    for step in (-1, 1):
                        if lengths[v] + step < 1:
                            continue
                        before = sum(row_error(lengths, ri) for ri in var_rows[v])
                        lengths[v] += step
                        after = sum(row_error(lengths, ri) for ri in var_rows[v])
                        lengths[v] -= step
                        gain = before - after
                        if gain > best_gain:
                            best_gain = gain
                            best = (v, step)
                if best is None:
                    break
                lengths[best[0]] += best[1]
                current -= best_gain

            if total_error(lengths) == 0:
                return
            rng = pyrandom.Random(rng_seed)

            def bump_gain(v, step):
                before = sum(row_error(lengths, ri) for ri in var_rows[v])
                lengths[v] += step
                after = sum(row_error(lengths, ri) for ri in var_rows[v])
                lengths[v] -= step
                return before - after

            def hot_vars():
                hot = set()
                for ri, row in enumerate(closure_rows):
                    if row_error(lengths, ri):
                        hot.update(row.keys())
                # one ring further: vars sharing a row with a hot var
                ring = set()
                for v in hot:
                    for ri in var_rows[v]:
                        ring.update(closure_rows[ri].keys())
                return list(hot | ring)

            best_state = list(lengths)
            best_err = total_error(lengths)
            for _attempt in range(120):
                lengths[:] = best_state
                err = best_err
                candidates = hot_vars()
                for _walk in range(150):
                    if candidates and rng.random() < 0.8:
                        v = rng.choice(candidates)
                    else:
                        v = rng.randrange(nvar)
                    step = rng.choice((-1, 1))
                    if lengths[v] + step < 1:
                        continue
                    gain = bump_gain(v, step)
                    accept = (gain > 0
                              or (gain >= -1 and rng.random() < 0.4)
                              or (gain >= -3 and rng.random() < 0.1))
                    if accept:
                        lengths[v] += step
                        err -= gain
                        if err < best_err:
                            best_err = err
                            best_state = list(lengths)
                            if best_err == 0:
                                break
                if best_err == 0:
                    break
            lengths[:] = best_state

        def lengths_overlap(lengths):
            """Total pairwise overlap area of the placement these lengths give."""
            edge_len_map = {key: lengths[v] for key, v in slot_var.items()}
            pos = self.compute_positions(self.edge_dir, edge_len_map)
            polys = [[pos[(f.index, l.vert.index)] for l in f.loops] for f in self.faces]
            total = 0.0
            for i in range(len(polys)):
                for j in range(i + 1, len(polys)):
                    total += overlap_area(polys[i], polys[j])
            return total

        # Integer rounding can nudge an overlap-free continuous solution
        # into overlapping faces. Retry with jittered priors and keep the
        # best (closure error, overlap, prior drift) outcome.
        jitter = pyrandom.Random(99)
        best_lengths = None
        best_key = None
        attempts_used = 0
        for attempt in range(24):
            attempts_used = attempt + 1
            if attempt == 0:
                pri = list(priors)
            else:
                spread = 0.5 + 0.15 * attempt
                pri = [max(1.0, p + jitter.uniform(-spread, spread)) for p in priors]
            lengths = round_lengths(pri)
            repair(lengths, 1234 + attempt)
            err = total_error(lengths)
            overlap = lengths_overlap(lengths) if err == 0 else float("inf")
            drift = sum(abs(l - p) for l, p in zip(lengths, priors))
            key = (err, overlap, drift)
            if best_key is None or key < best_key:
                best_key = key
                best_lengths = list(lengths)
            if err == 0 and overlap < 1e-6:
                break
        lengths = best_lengths
        overlap_str = "inf" if best_key[1] == float("inf") else f"{best_key[1]:.2f}"
        print(f"[{self.name}] integer solve: {attempts_used} attempt(s), "
              f"closure error {best_key[0]}, overlap {overlap_str}")
        if best_key[0] > 0:
            for ri in range(len(closure_rows)):
                if row_error(lengths, ri):
                    terms = {v: (coef, lengths[v]) for v, coef in closure_rows[ri].items()}
                    print(f"  violated row {ri}: err={row_error(lengths, ri)} terms(var:(coef,len))={terms}")

        def face_closure(f):
            ex = ey = 0
            for si in range(len(f.loops)):
                v = slot_var[(f.index, si)]
                dx, dy = DIR_VEC[self.edge_dir[(f.index, si)]]
                ex += lengths[v] * dx
                ey += lengths[v] * dy
            return ex, ey

        bad = [f.index for f in self.faces if face_closure(f) != (0, 0)]
        if bad:
            self.failures.append(f"unclosed faces after repair: {bad}")
        for key, v in slot_var.items():
            self.edge_len[key] = lengths[v]

    # -- Phase D ----------------------------------------------------------
    def compute_positions(self, edge_dir, edge_len):
        """BFS placement of all face-verts from directions and lengths."""
        pos = {}

        def place_face(f, slot, start_pos):
            n = len(f.loops)
            loops = self.loops_of(f)
            p = Vector(start_pos)
            for i in range(n):
                si = (slot + i) % n
                key = (f.index, loops[si].vert.index)
                pos[key] = Vector(p)
                dx, dy = DIR_VEC[edge_dir[(f.index, si)]]
                length = edge_len[(f.index, si)]
                p = p + Vector((dx * length, dy * length))

        placed = set()
        for seed in self.faces:
            if seed.index in placed:
                continue
            place_face(seed, 0, Vector((0, 0)))
            placed.add(seed.index)
            queue = deque([seed])
            while queue:
                f = queue.popleft()
                for si, loop in enumerate(self.loops_of(f)):
                    other = self.edge_partner(f, loop.edge)
                    if other is None or other.index in placed:
                        continue
                    oslot = next(osi for osi, ol in enumerate(self.loops_of(other)) if ol.edge == loop.edge)
                    # anchor: the other face walks its loop starting at oslot;
                    # its oslot edge starts at the vert shared with our edge end
                    start_vert = self.loops_of(other)[oslot].vert
                    place_face(other, oslot, pos[(f.index, start_vert.index)])
                    placed.add(other.index)
                    queue.append(other)
        return pos

    def place(self):
        self.pos = self.compute_positions(self.edge_dir, self.edge_len)

    # -- verification -----------------------------------------------------
    def polygon(self, f):
        return [self.pos[(f.index, l.vert.index)] for l in f.loops]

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
                ideal = loops[i].edge.calc_length() * DENSITY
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
        from math import degrees as deg
        print(f"\n[{self.name}] per-face corner angles (3d -> snapped) and edge dirs:")
        dir_names = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
        for f in self.faces:
            parts = []
            for si, loop in enumerate(self.loops_of(f)):
                a3d = deg(loop.calc_angle())
                snapped = self.corner_angle[(f.index, si)]
                d = self.edge_dir.get((f.index, si))
                parts.append(f"v{loop.vert.index}:{a3d:.0f}->{snapped} e{loop.edge.index}:{dir_names[d] if d is not None else '?'}:{self.edge_len.get((f.index, si), '?')}")
            print(f"  f{f.index}[{len(f.loops)}] {' | '.join(parts)}")

    def run(self, path, debug=False):
        verts = {v.index for f in self.faces for v in f.verts}
        edges = {e.index for f in self.faces for e in f.edges}
        chi = len(verts) - len(edges) + len(self.faces)
        print(f"[{self.name}] V={len(verts)} E={len(edges)} F={len(self.faces)} "
              f"chi={chi} ({'disk' if chi == 1 else 'NOT a disk'})")
        self.cut_to_disk()
        actual = self.snap_angles()
        self.minimize_diagonals(actual)
        self.solve_lengths()
        self.place()
        if debug:
            self.dump_debug()
        fails = self.verify()
        self.render(path)
        return fails


# --------------------------------------------------------------------------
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

    # The solver reads bm.faces via the module-global `bm` in corner_cost
    globals()["bm"] = bm

    summary = []
    for i, comp in enumerate(discover_islands(bm)):
        name = f"island{i:02d}"
        if only and name != only and only != str(i):
            continue
        iset = {f.index for f in comp}
        layout = IslandLayout(name, comp, iset)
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
