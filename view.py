"""First-person rendering of the village."""

from math import cos, sin

import numpy as np
from LiquidRed import Camera, Light, Mesh, Renderer

import models

W, H = 512, 288
FOV = 83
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
        self.ground = Mesh.box(57, 0.08, 90)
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
        r.draw_mesh(self.ground, position=(0, 0.04, 39), color=(145, 111, 84))
        self.scenery(game, eye)
