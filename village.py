"""Village layout and collision geometry."""

from dataclasses import dataclass
from math import cos, hypot, sin
from random import Random

import numpy as np

WALK_SPEED = 2.8
TORCH = (1.25, 8.0)
BATTERIES = ((-5, 19), (14, 28), (-21, 38), (7, 46), (-14, 62), (18, 79), (23, 56))


@dataclass(frozen=True)
class Block:
    """A solid footprint in metres, with a height and surface type."""

    x: float
    z: float
    w: float
    d: float
    h: float
    kind: str = "wall"


class Village:
    """Lay out three northbound streets, broken courtyards and cross lanes."""

    def __init__(self):
        self.blocks = []
        self.doors = []
        self.houses = []
        rng = Random(1291)
        add = self.add
        add(0, -6, 57, 0.7, 3.4)
        for side in (-1, 1):
            add(side * 6, -1.0, 0.7, 10.0, 1.1)
        add(0, 84, 57, 0.7, 3.4)
        add(-28, 42, 0.7, 84, 2.9)
        add(28, 31, 0.7, 62, 3)
        add(28, 75, 0.7, 18, 3)
        add(28, 64, 0.45, 4, 3.9, "gate")
        for side in (-1, 1):
            add(side * 2.65, 4, 1.35, 1.4, 4.4, "pillar")
            add(side * 15.4, 4, 24, 0.52, 2.6)
            add(27.35, 64 + side * 2.4, 1.35, 1.1, 5, "pillar")
        add(*TORCH, 0.94, 0.8, 0.86, "plinth")
        add(0, 21, 2.6, 2.6, 1, "well")
        add(0, 52, 5.0, 5.4, 4.3, "temple")
        for x in (-2.1, 2.1):
            add(x, 47.6, 0.55, 0.55, 3.7, "pillar")
        for x in (12.2, 15.8):
            for z in (35, 39):
                add(x, z, 0.45, 0.45, 3.5, "pillar")
        for i, (south, north) in enumerate(
            ((8, 16), (23, 30), (36, 45), (51, 60), (68, 77))
        ):
            for j, x in enumerate((-21, -7, 7, 21)):
                if (i, j) in ((2, 3), (3, 0)):
                    continue
                w = rng.choice([8.0, 9.0, 9.5])
                if i == 3:
                    w = 7.0
                left, right = x - w / 2, x + w / 2
                h = rng.uniform(2.65, 4.1)
                z = (south + north) / 2
                self.houses.append((x, south, north, w, h))
                door = x + rng.choice([-1.2, 0, 1.2])
                self.doors.append((door, south, h))
                add((left + door - 1) / 2, south, door - 1 - left, 0.5, h)
                add((right + door + 1) / 2, south, right - door - 1, 0.5, h)
                side = -1 if (i + j) % 2 else 1
                add(x - side * w / 2, z, 0.48, north - south, h * 0.84)
                add(x + side * w / 2, z - 1.45, 0.48, north - south - 2.9, h * 0.65)
                add(x, north, w, 0.48, rng.uniform(1.25, 3.1))
                add(x - side * (w / 2 - 1.55), z + 0.5, 3.1, 0.5, 1.8)
        for x, z, w, d in (
            (-17, 54, 6, 1),
            (-21, 57, 1, 7),
            (-23, 60, 4, 1),
            (5, 33, 5, 0.6),
            (-10, 48, 5, 0.7),
            (19, 42, 5, 0.6),
            (22, 62, 0.6, 6),
            (-5, 65, 6, 0.65),
            (0, 72, 0.7, 6),
        ):
            add(x, z, w, d, 2.3)
        self.boxes = np.array([(b.x, b.z, b.w / 2, b.d / 2) for b in self.blocks])

    def add(self, x, z, w, d, h, kind="wall"):
        """Register a solid architectural element."""
        self.blocks.append(Block(x, z, w, d, h, kind))

    def blocked(self, x, z, radius=0.32):
        """Check the player footprint against the building rectangles."""
        dx, dz, w, d = self.boxes.T
        return np.any((np.abs(dx - x) < w + radius) & (np.abs(dz - z) < d + radius))

    def sight(self, start, end):
        """Check the open segment, leaving room for an item on its pedestal."""
        x, z = start
        dx, dz = end[0] - x, end[1] - z
        length = hypot(dx, dz)
        steps = np.arange(0.0, length - 0.65, 0.18) / max(length, 0.01)
        cx, cz, w, d = self.boxes.T
        return not np.any(
            (np.abs(x + dx * steps[:, None] - cx) < w)
            & (np.abs(z + dz * steps[:, None] - cz) < d)
        )


class Journey:
    """Track a first-person walk through the village."""

    def __init__(self, village):
        self.village = village
        self.x, self.z = 0.0, -3.8
        self.yaw, self.pitch = 0.0, -0.075
        self.clock = self.step = self.charge = self.reach = 0.0
        self.lit = self.torch = False
        self.picked_cell = False
        self.batteries = set(BATTERIES)

    def distance(self, point):
        """Measure horizontal distance in metres."""
        return hypot(point[0] - self.x, point[1] - self.z)

    def nearby(self, point, limit):
        """Require proximity and a clear approach."""
        return self.distance(point) <= limit and self.village.sight(
            (self.x, self.z), point
        )

    def target(self):
        """Return the available interaction within reach."""
        if not self.torch and self.nearby(TORCH, 2.45):
            return "TAKE TORCH", TORCH
        for point in self.batteries:
            if self.nearby(point, 2.0):
                return "TAKE BATTERY", point
        return "", None

    def interact(self):
        """Collect the torch or fit a battery when the torch needs charge."""
        action, point = self.target()
        if not action or self.reach > 0:
            return
        if point == TORCH:
            self.torch = self.lit = True
            self.charge = 100.0
        elif not self.torch or self.charge >= 99.5:
            return
        else:
            self.batteries.remove(point)
            self.charge = min(100.0, self.charge + 45.0)
            self.lit = True
        self.picked_cell = point != TORCH
        self.reach = 0.7

    def update(self, dt, forward=0, strafe=0):
        """Move relative to the player's heading, sliding along solid walls.

        Parameters
        ----------
        dt : float
            Elapsed seconds for one simulation step.
        forward, strafe : float
            Signed movement along the viewing direction and to the right.
        """
        self.clock += dt
        self.reach = max(0, self.reach - dt)
        if self.lit:
            self.charge = max(0, self.charge - dt * 0.72)
            if self.charge == 0:
                self.lit = False
        distance = WALK_SPEED * dt
        speed = distance / max(1, hypot(forward, strafe))
        dx = speed * (sin(self.yaw) * forward + cos(self.yaw) * strafe)
        dz = speed * (cos(self.yaw) * forward - sin(self.yaw) * strafe)
        old = self.x, self.z
        if not self.village.blocked(self.x + dx, self.z):
            self.x += dx
        if not self.village.blocked(self.x, self.z + dz):
            self.z += dz
        moved = self.distance(old)
        self.step += moved
