"""First-person rendering of the village."""

from math import cos, pi, radians, sin, tan

import numpy as np
from LiquidRed import Camera, Light, Mesh, Renderer, Transform

import models
from night import FOV, ground_shade, night
from village import TORCH

W, H = 512, 288
GOLD = (246, 193, 106)
TEAL = (119, 221, 206)
DARK = (11, 14, 19)


class Scene:
    """Render the village from the player's eye level."""

    def __init__(self, village):
        self.renderer = Renderer(
            Camera(position=(0, -1.6, 0), fov=FOV),
            Light((-0.46, -0.8, -0.32), ambient=0.41),
            W,
            H,
            near=0.06,
        )
        self.stone = models.ruins(village)
        self.shadows = ground_shade(village)
        self.props = [models.pickup(False), models.pickup(True)]
        self.hands = [models.hands(False), models.hands(True)]
        triangles = self.stone.vertices[self.stone.faces]
        self.centres = triangles.mean(axis=1)
        self.radius = np.linalg.norm(triangles - self.centres[:, None], axis=2).max(
            axis=1
        )
        self.facing = np.sum(self.stone.face_normals * self.centres, axis=1)

    def scenery(self, game, eye):
        """Submit only forward-facing triangles inside the local viewing cone."""
        x, y, z = self.centres.T
        dx, dz = x - game.x, z - game.z
        c, s = cos(game.yaw), sin(game.yaw)
        ahead = dx * s + dz * c
        reach = 1.6 * self.radius
        side = dx * c - dz * s
        margin = abs(sin(game.pitch)) * (abs(eye - y) + self.radius)
        keep = (
            (ahead + reach + margin > 0)
            & (abs(side) < ahead + reach + margin)
            & (ahead < 41 + reach)
            & (self.stone.face_normals @ np.array([game.x, eye, game.z]) > self.facing)
        )
        faces = self.stone.faces[keep]
        if len(faces):
            indices, remap = np.unique(faces.ravel(), return_inverse=True)
            mesh = Mesh(
                self.stone.vertices[indices],
                remap.reshape(-1, 3),
                colors=self.stone.colors[keep],
            )
            self.renderer.draw_mesh(mesh)

    def draw(self, game):
        """Draw a first-person frame.

        Parameters
        ----------
        game : Journey
            Current position, orientation and distance walked.
        """
        r = self.renderer
        r.clear_grid(background=DARK)
        eye = -1.59 + 0.028 * sin(game.step * 4.3)
        r.camera.position = (game.x, eye, game.z)
        r.camera.yaw_angle = game.yaw
        r.camera.pitch_angle = game.pitch
        self.scenery(game, eye)
        if not game.torch:
            r.draw_mesh(self.props[1], position=(TORCH[0], 0, TORCH[1]))
        for point in game.batteries:
            if game.distance(point) < 21:
                r.draw_mesh(
                    self.props[0],
                    position=(point[0], -0.08 - 0.04 * sin(game.clock * 3), point[1]),
                )
        strength = float(game.lit)
        if game.charge < 15:
            strength *= 0.65 + 0.35 * sin(game.clock * 19)
        night(
            r.color,
            r.z_buffer,
            float(game.x),
            float(eye),
            float(game.z),
            float(game.yaw),
            float(game.pitch),
            float(strength),
            float(game.clock),
            self.shadows,
        )
        if not game.torch:
            self.spark(game, eye, TORCH, 1.32, GOLD)
        for battery in game.batteries:
            if game.distance(battery) < 12:
                self.spark(game, eye, battery, 0.91, TEAL)

        self.foreground(game)

    def project(self, game, eye, point, height):
        """Locate an unobstructed world point on the player's screen."""
        dx, dz = point[0] - game.x, point[1] - game.z
        depth = dx * sin(game.yaw) + dz * cos(game.yaw)
        side = dx * cos(game.yaw) - dz * sin(game.yaw)
        y = -height - eye
        up = y * cos(game.pitch) - depth * sin(game.pitch)
        depth = depth * cos(game.pitch) + y * sin(game.pitch)
        if depth < 0.1:
            return
        f = W / 2 / tan(radians(FOV / 2))
        col, row = round(W / 2 + f * side / depth), round(H / 2 + f * up / depth)
        r = self.renderer
        if 6 < col < W - 6 and 6 < row < H - 6 and depth < r.z_buffer[row, col] + 0.2:
            return col, row

    def spark(self, game, eye, point, height, color):
        """Draw a pickup glint only when it is visible through the scene depth."""
        pixel = self.project(game, eye, point, height)
        if pixel:
            col, row = pixel
            r = self.renderer
            arm = int(3.8 + 1.7 * sin(4 * game.clock))
            r.color[row - arm : row + arm + 1, col] = color
            r.color[row, col - arm : col + arm + 1] = color
            r.color[row - 1 : row + 2, col - 1 : col + 2] = (255, 255, 226)

    def foreground(self, game):
        """Animate a reaching arm during interactions and sway the torch with gait."""
        r = self.renderer
        r.z_buffer.fill(np.inf)
        r.camera.position = (0, 0, 0)
        r.camera.yaw_angle = r.camera.pitch_angle = 0
        sway = 0.009 * sin(game.step * 2.15)
        lift = sin(pi * game.reach / 0.7)
        breath = 0.004 * cos(game.clock * 1.9)
        if game.torch:
            r.draw_mesh(
                self.hands[1],
                position=(sway, 0.033 + breath + 0.094 * lift, 0.012),
                cull="back",
            )
        if game.reach or not game.torch:
            r.draw_mesh(
                self.hands[0],
                position=(
                    -0.07 + sway + 0.16 * lift,
                    0.102 + breath - 0.189 * lift,
                    -0.03 + 0.16 * lift,
                ),
                cull="back",
            )
        if game.picked_cell and game.reach > 0:
            r.draw_mesh(
                self.props[0],
                transform=Transform(
                    position=(
                        -0.245 + 0.16 * lift,
                        0.218 - 0.189 * lift,
                        0.565 + 0.15 * lift,
                    ),
                    rotation=(0.3, 0.5, -0.5),
                    scale=0.245,
                ),
            )
        hand = np.isfinite(r.z_buffer)
        r.color[hand] = r.color[hand] * (
            [0.85, 0.76, 0.63] if game.lit else [0.14, 0.19, 0.24]
        )
