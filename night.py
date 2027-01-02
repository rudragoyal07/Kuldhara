"""Depth-aware moonlight, torchlight and procedural sandstone for LiquidRed."""

from math import cos, exp, floor, isfinite, radians, sin, sqrt, tan

import numpy as np
from numba import njit, prange

FOV = 83


@njit(cache=True)
def grain(x, y):
    """Return deterministic variation for a pair of integer coordinates."""
    n = (x * 374761393 + y * 668265263) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return (n ^ (n >> 16)) / 4294967296.0


@njit(cache=True, parallel=True)
def night(rgb, depths, x, eye, z, yaw, pitch, power, time, shadows):
    """Light visible surfaces by reconstructing their positions from depth.

    Parameters
    ----------
    rgb, depths : ndarray
        LiquidRed scene colour and camera-space depth.
    x, eye, z, yaw, pitch : float
        Camera transform in metres and radians.
    power, time : float
        Torch brightness and elapsed play time.
    shadows : ndarray
        Baked ground occlusion.
    """
    height, width = depths.shape
    focal = width / (2 * tan(radians(FOV) * 0.5))
    cy, sy, cp, sp = cos(yaw), sin(yaw), cos(pitch), sin(pitch)
    for row in prange(height):
        v = (row - height / 2) / focal
        dy = v * cp + sp
        ahead = cp - v * sp
        for col in range(width):
            u = (col - width / 2) / focal
            dx, dz = u * cy + ahead * sy, ahead * cy - u * sy
            lens = max(0.16, 1.0 - 0.83 * (u * u + v * v))
            depth = depths[row, col]
            if not isfinite(depth) and dy > 0.0001:
                depth = -eye / dy
            if not isfinite(depth):
                altitude = min(1.0, -dy * 1.9)
                dust = (1.0 - altitude) ** 3
                haze = (
                    0.45
                    + 0.34 * sin(dx * 13 + dz * 6 + dy * 44 + time * 0.05)
                    + 0.21 * sin(dx * 5 + dy * 113)
                )
                r = 3 + 12 * dust + haze * 3
                g = 6 + 17 * dust + haze * 5
                b = 13 + 21 * dust + haze * 8
                norm = sqrt(1 + u * u + v * v)
                moon = (
                    (dx / norm + 0.521) ** 2
                    + (dy / norm + 0.272) ** 2
                    + (dz / norm - 0.809) ** 2
                )
                glow = 0.52 / (1 + moon * 165)
                if moon < 0.0034:
                    glow = 1.72 - 0.26 * grain(floor(dx * 100), floor(dy * 100))
                star = grain(
                    floor(dx / norm * 370 + dz / norm * 108), floor(dy / norm * 370)
                )
                light = 43 if star > 0.998 and altitude > 0.16 else 0
                r += 67 * glow + light
                g += 70 * glow + light
                b += 66 * glow + light
            else:
                wx, wy, wz = x + dx * depth, eye + dy * depth, z + dz * depth
                dist = depth * sqrt(1 + u * u + v * v)
                ground = wy > -0.012
                fleck = grain(floor(wx * 42 + wy * 11), floor(wz * 46 + wy * 37)) - 0.5
                if ground:
                    ripples = sin(wx * 4.9 + wz * 3.4 + sin(wz * 1.9) + sin(wx * 2.3))
                    sand = grain(floor(wx * 5), floor(wz * 5))
                    shade = 0.89 + ripples * 0.04 + (sand - 0.5) * 0.11 + fleck * 0.22
                    if sand > 0.982:
                        shade *= 0.58
                    r, g, b = 145.0, 111.0, 84.0
                    if abs(wx) < 29 and -8 < wz < 85:
                        shade *= shadows[int((wz + 8) * 4), int((wx + 29) * 4)]
                else:
                    r, g, b = (
                        float(rgb[row, col, 0]),
                        float(rgb[row, col, 1]),
                        float(rgb[row, col, 2]),
                    )
                    shade = 1.0 + fleck * 0.10
                    if r > g * 1.11 and g > b * 1.1 and g > 48 and b > 31:
                        band = -wy * 3.9 + 0.011 * sin(wx * 4 + wz * 5)
                        level = floor(band)
                        joint = (wx + wz) * 1.49 + grain(level, 13) * 4
                        seam = min((band - level) * 0.63, joint - floor(joint))
                        shade *= 0.87 + grain(floor(joint), level) * 0.25
                        if seam < 0.037 and dist < 20:
                            shade *= 0.55 + dist * 0.019
                        elif seam < 0.073:
                            shade *= 1.12
                        shade *= 0.64 + 0.36 * min(1.0, abs(wy) * 1.6)
                cone = (u - 0.012) ** 2 + (v - 0.02) ** 2
                hotspot = 1.29 / (1 + (cone * 16) ** 3)
                spill = 0.25 / (1 + cone * 24)
                beam = power * (hotspot + spill) / (1 + 0.013 * dist * dist)
                ambient = 0.046 + 0.069 / (1 + dist * dist * 0.07)
                r *= shade * (0.64 * ambient + beam)
                g *= shade * (1.18 * ambient + beam * 0.92)
                b *= shade * (2.62 * ambient + beam * 0.75)
                fog = 1 - exp(-0.0026 * dist * dist)
                r, g, b = r + (6 - r) * fog, g + (11 - g) * fog, b + (19 - b) * fog
            rgb[row, col, 0] = min(255, max(0, r * lens))
            rgb[row, col, 1] = min(255, max(0, g * lens))
            rgb[row, col, 2] = min(255, max(0, b * lens))


def ground_shade(village):
    """Bake door and wall contact shadows onto a quarter-metre grid."""
    z, x = np.mgrid[-8:85:0.25, -29:29:0.25]
    shade = np.ones_like(x)
    for block in village.blocks:
        depth = np.maximum(abs(z - block.z) - block.d / 2, 0)
        width = np.maximum(abs(x - block.x) - block.w / 2, 0)
        shade = np.minimum(shade, 1 - 0.6 * np.exp(-2.8 * (depth + width)))
        shadow = (abs(x - block.x - 0.6) < block.w / 2 + 0.38) & (
            abs(z - block.z + 0.92) < block.d / 2 + 0.9
        )
        shade[shadow] *= 0.76
    return shade
