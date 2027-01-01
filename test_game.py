from collections import deque

import numpy as np
import pytest

from models import ruins
from village import Village


@pytest.fixture(scope="module")
def village():
    return Village()


def test_reachable_map(village):
    x, z = np.meshgrid(np.arange(-28, 28.1, 0.5), np.arange(-6, 84.1, 0.5))
    walkable = np.ones(x.shape, bool)
    for cx, cz, w, d in village.boxes:
        walkable &= (abs(x - cx) >= w + 0.32) | (abs(z - cz) >= d + 0.32)
    queue = deque([(4, 56)])
    visited = np.zeros_like(walkable)
    while queue:
        row, col = queue.popleft()
        if not (0 <= row < visited.shape[0] and 0 <= col < visited.shape[1]):
            continue
        if visited[row, col] or not walkable[row, col]:
            continue
        visited[row, col] = True
        queue.extend(((row + 1, col), (row - 1, col), (row, col + 1), (row, col - 1)))
    for cx, south, north, _, _ in village.houses:
        assert visited[round((south + 7) * 2), round((cx + 28) * 2)]
    assert visited[(z == 64) & (x == 26)].all()


def test_walls_and_doorways(village):
    assert village.blocked(0, 21)
    assert village.blocked(28, 64)
    assert not village.blocked(0, 4)
    for x, z, _ in village.doors:
        assert not village.blocked(x, z)
        assert village.blocked(x + 1.3, z)


def test_collision_accounts_for_player_radius(village):
    assert not village.blocked(5.5, -3, radius=0)
    assert village.blocked(5.5, -3)
    assert not village.blocked(5.2, -3)


def test_village_mesh(village):
    mesh = ruins(village)
    assert np.isfinite(mesh.vertices).all()
    assert len(mesh.faces) == len(mesh.colors) > 0
    assert 0 <= mesh.faces.min() <= mesh.faces.max() < len(mesh.vertices)
