# Shared helpers for UV debugging: dump topology and render UV wireframes to PNG.
#
# Pure-Python line rasterizer writing via bpy.data.images so the rendered
# PNG can be inspected outside Blender.
import bpy


class UVCanvas:
    """Rasterize UV-space line segments and labels into a PNG image.

    UV bounds are computed from the segments added, then mapped to pixels
    with a margin. Grid lines can be drawn at texel boundaries.
    """

    def __init__(self, width=900, height=900, margin=60):
        self.width = width
        self.height = height
        self.margin = margin
        self.segments = []  # (u0, v0, u1, v1, color)
        self.points = []    # (u, v, color)

    def add_segment(self, uv0, uv1, color=(1, 1, 1, 1)):
        self.segments.append((uv0[0], uv0[1], uv1[0], uv1[1], color))

    def add_point(self, uv, color=(1, 0, 0, 1)):
        self.points.append((uv[0], uv[1], color))

    def compute_bounds(self):
        us = [s[0] for s in self.segments] + [s[2] for s in self.segments]
        vs = [s[1] for s in self.segments] + [s[3] for s in self.segments]
        umin, umax = min(us), max(us)
        vmin, vmax = min(vs), max(vs)
        # uniform scale to keep aspect ratio square
        span = max(umax - umin, vmax - vmin, 1e-9)
        return umin, vmin, span

    def save(self, filepath, texel_size=None):
        umin, vmin, span = self.compute_bounds()
        scale = (min(self.width, self.height) - 2 * self.margin) / span

        def to_px(u, v):
            x = self.margin + (u - umin) * scale
            y = self.margin + (v - vmin) * scale
            return x, y

        # opaque dark background so light wireframe colors are visible
        px = [0.08, 0.08, 0.1, 1.0] * (self.width * self.height)

        def put(x, y, color):
            if 0 <= x < self.width and 0 <= y < self.height:
                i = (y * self.width + x) * 4
                px[i:i + 4] = list(color)

        def line(x0, y0, x1, y1, color):
            steps = int(max(abs(x1 - x0), abs(y1 - y0), 1)) * 2
            for i in range(steps + 1):
                t = i / steps
                x = round(x0 + (x1 - x0) * t)
                y = round(y0 + (y1 - y0) * t)
                put(x, y, color)

        # texel grid
        if texel_size is not None:
            grid_color = (0.18, 0.18, 0.22, 1)
            u = (int(umin / texel_size) - 1) * texel_size
            while u < umin + span + texel_size:
                x0, y0 = to_px(u, vmin)
                x1, y1 = to_px(u, vmin + span)
                line(x0, y0, x1, y1, grid_color)
                u += texel_size
            v = (int(vmin / texel_size) - 1) * texel_size
            while v < vmin + span + texel_size:
                x0, y0 = to_px(umin, v)
                x1, y1 = to_px(umin + span, v)
                line(x0, y0, x1, y1, grid_color)
                v += texel_size

        for u0, v0, u1, v1, color in self.segments:
            x0, y0 = to_px(u0, v0)
            x1, y1 = to_px(u1, v1)
            line(x0, y0, x1, y1, color)

        for u, v, color in self.points:
            x, y = to_px(u, v)
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    if dx * dx + dy * dy <= 9:
                        put(round(x + dx), round(y + dy), color)

        img = bpy.data.images.new("uvdebug", width=self.width, height=self.height, alpha=True)
        img.pixels = px
        img.filepath_raw = filepath
        img.file_format = "PNG"
        img.save()
        bpy.data.images.remove(img)
        print(f"saved {filepath}")


def draw_faces(canvas, faces, uv_layer, color_quad=(1, 1, 1, 1), color_tri=(1, 0.3, 0.3, 1), color_ngon=(0.3, 0.6, 1, 1)):
    """Add all face edges of the given bmesh faces to the canvas."""
    for f in faces:
        n = len(f.loops)
        color = color_quad if n == 4 else (color_tri if n == 3 else color_ngon)
        loops = list(f.loops)
        for i, loop in enumerate(loops):
            uv0 = loop[uv_layer].uv
            uv1 = loops[(i + 1) % n][uv_layer].uv
            canvas.add_segment(uv0, uv1, color)
