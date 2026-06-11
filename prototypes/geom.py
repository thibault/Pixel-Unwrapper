# Small 2D geometry helpers shared by the UV layout prototypes.
from math import acos, degrees


def signed_area(points):
    area = 0.0
    for i, p in enumerate(points):
        q = points[(i + 1) % len(points)]
        area += p.x * q.y - p.y * q.x
    return 0.5 * area


def ensure_ccw(points):
    if signed_area(points) < 0:
        return list(reversed(points))
    return points


def clip_polygon(subject, clip):
    """Sutherland-Hodgman clipping of *subject* against convex CCW *clip*."""
    output = list(subject)
    n = len(clip)
    eps = 1e-12
    for i in range(n):
        if not output:
            break
        a = clip[i]
        b = clip[(i + 1) % n]
        edge = b - a
        input_pts = output
        output = []
        for j, p in enumerate(input_pts):
            q = input_pts[(j + 1) % len(input_pts)]
            side_p = edge.x * (p.y - a.y) - edge.y * (p.x - a.x)
            side_q = edge.x * (q.y - a.y) - edge.y * (q.x - a.x)
            if side_p >= -eps:
                output.append(p)
            crosses = (side_p > eps and side_q < -eps) or (side_p < -eps and side_q > eps)
            if crosses:
                t = side_p / (side_p - side_q)
                output.append(p + (q - p) * t)
    return output


def overlap_area(poly_a, poly_b):
    """Intersection area of two convex polygons."""
    a = ensure_ccw(poly_a)
    b = ensure_ccw(poly_b)
    inter = clip_polygon(a, b)
    if len(inter) < 3:
        return 0.0
    return abs(signed_area(inter))


def polygon_angles(points):
    """Interior angles (degrees) at each vertex of a polygon."""
    angles = []
    n = len(points)
    for i in range(n):
        v0 = (points[(i - 1) % n] - points[i]).normalized()
        v1 = (points[(i + 1) % n] - points[i]).normalized()
        cos_a = max(-1.0, min(1.0, v0.dot(v1)))
        angles.append(degrees(acos(cos_a)))
    return angles


def edge_orientation(p, q, tol=1e-6):
    """Classify a segment as horizontal, vertical, 45-degree diagonal, or other."""
    dx = abs(q.x - p.x)
    dy = abs(q.y - p.y)
    if dy < tol:
        return "H"
    if dx < tol:
        return "V"
    if abs(dx - dy) < tol:
        return "45"
    return "other"
