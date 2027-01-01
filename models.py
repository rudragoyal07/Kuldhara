"""Sandstone buildings and landmarks in Kuldhara."""

from functools import cache
from math import cos, pi, sin
from random import Random

import numpy as np
from LiquidRed import Mesh

STONE = (173, 127, 81)
TRIM = (220, 174, 108)
OCHRE = (131, 84, 48)
WOOD = (72, 42, 29)
IRON = (48, 52, 55)
GOLD = (224, 140, 43)
INK = (24, 25, 32)
RED = (162, 37, 23)


@cache
def primitive(kind):
    """Reuse unit meshes when assembling many pieces."""
    if kind == "box":
        return Mesh.box(1, 1, 1)
    if kind == "round":
        return Mesh.sphere(0.5, 8)
    if kind == "cone":
        return Mesh.cone(0.5, 1, 10)
    return Mesh.cylinder(0.5, 1, 10)


class Model:
    """Assemble coloured, indexed geometry in LiquidRed world coordinates."""

    def __init__(self):
        self.vertices, self.faces, self.colors = [], [], []
        self.count = 0

    def add(self, xyz, size, color, kind="box", yaw=0.0, basis=None):
        """Scale a primitive along its local axes, rotate it and place it."""
        mesh = primitive(kind)
        vertices = mesh.vertices * size
        if basis is not None:
            vertices = vertices @ basis
        if yaw:
            s, c = sin(yaw), cos(yaw)
            vertices = vertices @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        self.vertices.append(vertices + xyz)
        self.faces.append(mesh.faces + self.count)
        self.count += len(vertices)
        self.colors.extend([color] * len(mesh.faces))

    def block(self, x, z, bottom, w, h, d, color, yaw=0):
        """Place a box at a height above the ground."""
        self.add((x, -bottom - h / 2, z), (w, h, d), color, yaw=yaw)

    def post(self, x, z, bottom, width, height, color, kind="tube"):
        """Stand a column or finial upright."""
        self.add((x, -bottom - height / 2, z), (width, height, width), color, kind)

    def rod(self, start, end, width, color, kind="tube"):
        """Connect two 3D points with a beam or cylinder."""
        axis = np.subtract(end, start)
        length = np.linalg.norm(axis)
        axis /= length
        side = np.cross(axis, (0, 0, 1) if abs(axis[2]) < 0.88 else (0, 1, 0))
        side /= np.linalg.norm(side)
        self.add(
            (np.array(start) + end) / 2,
            (width, length, width),
            color,
            kind,
            basis=np.array([side, axis, np.cross(side, axis)]),
        )

    def mesh(self):
        """Bake the parts into one renderable batch."""
        return Mesh(
            np.concatenate(self.vertices),
            np.concatenate(self.faces),
            colors=np.array(self.colors),
        )


def pillar(model, x, z, width, height):
    """Build a stepped stone shaft with a carved capital."""
    model.block(x, z, 0, width, height, width, STONE)
    for level, factor, thick in (
        (0, 1.3, 0.3),
        (0.34, 1.16, 0.12),
        (height - 0.65, 1.15, 0.14),
        (height - 0.39, 1.32, 0.22),
        (height - 0.15, 1.48, 0.16),
    ):
        model.block(x, z, level, width * factor, thick, width * factor, TRIM)


def chhatri(model, x, z, base, width):
    """Crown a raised pavilion with an open canopy and pointed finial."""
    model.block(x, z, base, width, 0.18, width, TRIM)
    for dx in (-0.34, 0.34):
        for dz in (-0.34, 0.34):
            model.block(
                x + dx * width,
                z + dz * width,
                base + 0.1,
                0.14 * width,
                width * 0.6,
                0.14 * width,
                OCHRE,
            )
    model.block(x, z, base + width * 0.6, width * 1.07, 0.18, width * 1.07, TRIM)
    model.post(x, z, base + width * 0.62, width, 0.55 * width, STONE, "round")
    model.post(x, z, base + width * 1.12, 0.22 * width, 0.35 * width, TRIM, "cone")


def arch(model, x, z, height, span, depth, across=False):
    """Form the opening with pairs of progressively inset corbels."""

    def beam(offset, bottom, width, thick, breadth, color):
        if across:
            model.block(x, z + offset, bottom, breadth, thick, width, color)
        else:
            model.block(x + offset, z, bottom, width, thick, breadth, color)

    beam(0, height - 0.25, span + 1.45, 0.4, depth, STONE)
    beam(0, height + 0.18, span + 1.85, 0.14, depth + 0.4, TRIM)
    beam(0, height + 0.32, span + 1.2, 0.22, depth - 0.1, OCHRE)
    for side in (-1, 1):
        for i in range(5):
            width = 0.24 + 0.22 * i
            beam(
                side * (span / 2 - 0.18 - width / 2),
                height - 1.25 + i * 0.2,
                width,
                0.21,
                depth * 0.9,
                TRIM,
            )
    for i in range(-4, 5):
        beam(i * 0.46, height + 0.53, 0.28, 0.28, depth * 0.5, STONE)


def dead_tree(model, x, z, seed):
    """Add a dead tree with a repeatable branch layout."""
    rng = Random(seed)
    fork = (x + 0.2, -1.65, z)
    model.rod((x, 0.1, z), fork, 0.25, WOOD)
    for i in range(5):
        a = i * 1.3
        elbow = (x + cos(a), -rng.uniform(2.1, 3.0), z + sin(a))
        model.rod(fork, elbow, 0.12, WOOD, "box")
        for shift in (-0.5, 0.5):
            tip = (
                elbow[0] + cos(a + shift) * 0.7,
                elbow[1] - rng.uniform(0.4, 1.6),
                elbow[2] + sin(a + shift),
            )
            model.rod(elbow, tip, 0.048, WOOD, "box")


def ruins(village):
    """Build the walkable quarter and its distinct navigation landmarks."""
    scene = Model()
    rng = Random(47)
    for b in village.blocks:
        x, z, w, h, d = b.x, b.z, b.w, b.h, b.d
        if b.kind == "pillar":
            pillar(scene, x, z, w, h)
        elif b.kind == "well":
            scene.post(x, z, 0, 2.65, 0.9, STONE)
            scene.post(x, z, 0.9, 2.25, 0.05, INK)
            for i in range(14):
                a = i * pi / 7
                scene.block(
                    x + 1.21 * sin(a),
                    z + 1.21 * cos(a),
                    0.85,
                    0.53,
                    0.21,
                    0.32,
                    TRIM,
                    a,
                )
            for side in (-1, 1):
                scene.block(x + side * 1.08, z, 0.95, 0.15, 2.05, 0.22, WOOD)
            scene.block(x, z, 2.91, 2.65, 0.18, 0.2, WOOD)
            scene.post(x, z, 0.8, 0.036, 2.16, OCHRE)
        elif b.kind == "gate":
            for i in range(12):
                scene.block(x - 0.15, z + (i - 5.5) * 0.33, 0, 0.35, 4.8, 0.312, WOOD)
            for level in (0.46, 1.5, 2.64, 3.9):
                scene.block(x - 0.37, z, level, 0.12, 0.17, 4, IRON)
        else:
            shade = rng.choice((STONE, (155, 110, 69), (182, 139, 93), (161, 119, 84)))
            scene.block(x, z, 0, w, h, d, shade)
            if max(w, d) < 20:
                scene.block(x, z, 0.0, w + 0.14, 0.28, d + 0.14, OCHRE)
                for i in range(int(max(w, d) / 0.85)):
                    if rng.random() < 0.45:
                        continue
                    offset = 0.85 * i - max(w, d) / 2 + 0.45
                    scene.block(
                        x + (offset if w > d else 0),
                        z + (offset if w <= d else 0),
                        h,
                        0.82 if w > d else w,
                        rng.choice([0.16, 0.31, 0.49]),
                        d if w > d else 0.82,
                        shade,
                    )
    for x, z, h in village.doors:
        for side in (-1, 1):
            scene.block(x + 1.04 * side, z, 0, 0.29, 2.44, 0.84, TRIM)
            scene.block(x + side * 1.01, z, 2.08, 0.55, 0.23, 0.92, OCHRE)
        scene.block(x, z, 2.3, 2.42, h - 2.29, 0.51, STONE)
        scene.block(x, z, 2.32, 2.84, 0.16, 1.02, TRIM)
        scene.block(x, z, 2.57, 2.63, 0.10, 0.76, OCHRE)
    for x, z, north, width, h in village.houses:
        for side in (-1, 1):
            sx = x + side * (width / 2 - 0.83)
            scene.block(sx, z - 0.258, 1.38, 0.54, 0.74, 0.04, INK)
            for height in (1.27, 2.12):
                scene.block(sx, z - 0.31, height, 0.82, 0.115, 0.27, TRIM)
            scene.block(sx, z - 0.3, 1.38, 0.055, 0.76, 0.08, OCHRE)
        if rng.random() > 0.5:
            scene.block(x, north - 1.6, h - 0.44, width, 0.27, 3.4, STONE)
    arch(scene, 0, 4, 4.4, 5.3, 1.4)
    arch(scene, 27.35, 64, 5, 4.8, 1.38, True)
    for side in (-1, 1):
        column = side * 2.65
        for strand in (-1, 1):
            scene.post(column + strand * 0.51, 3.28, 0.41, 0.16, 3.32, TRIM)
            for level in (0.65, 2.88, 3.43):
                scene.post(column + strand * 0.51, 3.28, level, 0.23, 0.12, OCHRE)
        for level in (1.34, 2.21, 3.08):
            scene.block(column, 3.26, level - 0.28, 0.54, 0.65, 0.07, OCHRE)
            scene.add((column, -level, 3.215), (0.34, 0.34, 0.09), TRIM, "round")
        chhatri(scene, side * 2.65, 4, 4.8, 1.95)
        chhatri(scene, 27.35, 64 + side * 2.45, 5.4, 2.0)
        scene.block(side * 1.87, 3.55, 1.3, 0.18, 1.9, 0.18, RED)
    chhatri(scene, 14, 37, 3.5, 5)
    scene.block(0, 48.4, 3.6, 5.65, 0.3, 2.95, TRIM)
    scene.block(0, 49.26, 0, 1.96, 3.0, 0.11, WOOD)
    for i in range(7):
        scene.block(
            0,
            52,
            4.25 + i * 0.64,
            5.85 - i * 0.66,
            0.65,
            5.85 - i * 0.66,
            STONE if i % 2 else TRIM,
        )
    for side in (-1, 1):
        for dx in (0.71, 1.51, 2.25):
            for i in range(6):
                scene.post(
                    side * dx * (1 - i * 0.1),
                    49.04 + i * 0.34,
                    4.32 + 0.64 * i,
                    0.38,
                    0.62,
                    TRIM,
                )
        scene.block(side * 1.07, 49.13, 0, 0.18, 3.3, 0.27, TRIM)
        for level in (1.5, 3.0):
            scene.block(27.58, 64 + side * 1.1, level, 0.11, 0.19, 1.31, IRON)
    for i in range(3):
        scene.block(0, 49.09, 2.49 + i * 0.3, 2.51 - i * 0.51, 0.16, 0.35, TRIM)
    scene.post(0, 52, 8.68, 1.62, 1.7, GOLD, "cone")
    scene.post(0, 52, 10, 0.08, 1.75, WOOD)
    scene.block(0.67, 52, 11.1, 1.34, 0.55, 0.05, RED)
    for i in range(6):
        scene.block(-18, 55.0 + i * 0.5, 0, 4, 0.19 * (i + 1), 0.5, TRIM)
    for i, (x, z) in enumerate(
        ((-4, 11), (11, 18), (-12, 31), (18, 48), (-5, 57), (13, 70), (-17, 78))
    ):
        dead_tree(scene, x, z, i)
    for _ in range(240):
        x, z = rng.uniform(-27, 27), rng.uniform(5, 83)
        size = rng.uniform(0.08, 0.42)
        scene.block(
            x, z, -0.03, size, size * 0.36, size * 0.7, OCHRE, rng.random() * pi
        )
    for x, z in (
        (-2.13, 5),
        (1.9, 8),
        (-1.1, 20),
        (13, 36),
        (-20, 56),
        (2.15, 47),
        (26.6, 62),
    ):
        scene.post(x, z, 0, 0.25, 1.35, WOOD)
        scene.post(x, z, 1.31, 0.36, 0.10, IRON)
        scene.post(x, z, 1.41, 0.18, 0.41, INK)
        scene.post(x, z, 1.82, 0.36, 0.18, IRON, "cone")
    return scene.mesh()
