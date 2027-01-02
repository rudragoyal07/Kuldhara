import os
from collections import deque
from math import pi
from unittest.mock import Mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pytest

import main
from models import ruins
from view import Scene
from village import BATTERIES, TORCH, WALK_SPEED, Journey, Village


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


@pytest.fixture
def game(village):
    return Journey(village)


def test_walk_relative_to_heading(game):
    game.yaw = pi / 2
    start = game.x, game.z
    for _ in range(30):
        game.update(1 / 30, 1)
    assert game.x == pytest.approx(start[0] + WALK_SPEED)
    assert game.z == pytest.approx(start[1])
    game.update(0.05, 0, 1)
    assert game.z == pytest.approx(start[1] - 0.05 * WALK_SPEED)


def test_diagonal_speed(game):
    for _ in range(60):
        game.update(1 / 60, 1, 1)
    assert game.step == pytest.approx(WALK_SPEED)
    assert game.distance((0, -3.8)) == pytest.approx(WALK_SPEED)


def test_slide_along_wall(game):
    game.x = 5.32
    game.update(0.08, 1, 1)
    assert game.x == 5.32
    assert game.z > -3.8
    assert game.step == pytest.approx(game.z + 3.8)


def test_camera_input_and_frame_limit():
    controller = main.Game()
    window = Mock()
    window.just_pressed.return_value = False
    window.mouse.delta = (10, 1200)
    window.held.side_effect = {"w", "right"}.__contains__
    controller.update(1.0, window)
    player = controller.player
    assert player.pitch == 1.15
    assert player.yaw == pytest.approx(0.026 + 0.08 * 1.85)
    assert player.step == pytest.approx(0.08 * WALK_SPEED)


def test_turn_changes_rendered_view(game, village):
    scene = Scene(village)
    scene.draw(game)
    first = scene.renderer.to_image().copy()
    game.yaw = pi / 2
    scene.draw(game)
    assert first.shape == (288, 512, 3)
    assert 2 < first.std() and first.mean() < 20
    assert np.count_nonzero(first != scene.renderer.to_image()) > 1000


def test_desktop_loop_with_sdl_input(monkeypatch):
    import sdl2

    original_poll = main.Window.poll
    events = iter((sdl2.SDLK_w, sdl2.SDLK_ESCAPE))
    original_draw = Scene.draw
    positions = []

    def poll(window):
        event = sdl2.SDL_Event()
        event.type = sdl2.SDL_KEYDOWN
        event.key.keysym.sym = next(events)
        sdl2.SDL_PushEvent(event)
        return original_poll(window)

    def draw(scene, player):
        positions.append(player.z)
        original_draw(scene, player)

    monkeypatch.setattr(main.Window, "poll", poll)
    monkeypatch.setattr(Scene, "draw", draw)
    main.main()
    assert len(positions) == 1 and positions[0] > -3.8


def test_first_walk_reaches_torch_in_seconds(game):
    assert not game.torch
    for _ in range(115):
        game.update(1 / 30, 1)
    assert game.target()[1] == TORCH
    game.interact()
    assert game.lit and game.torch and game.reach > 0
    assert game.charge == 100


def test_battery_is_separate_and_not_wasted(game):
    game.x, game.z = BATTERIES[0]
    game.interact()
    assert len(game.batteries) == 7
    game.torch = game.lit = True
    game.charge = 100
    game.interact()
    assert len(game.batteries) == 7
    game.charge = 0.02
    game.update(0.05)
    assert not game.lit and game.charge == 0
    game.interact()
    assert game.charge == 45 and game.lit
    game.interact()
    assert len(game.batteries) == 6


def test_torch_is_primary_light_and_glint_marks_pickup(village, game):
    scene = Scene(village)
    game.x, game.z, game.pitch = 0.0, 6.0, 0.16
    scene.draw(game)
    off = scene.renderer.to_image().copy()
    assert off[60:220, 90:420].mean() < 16
    assert np.any(np.all(off[120:160, 420:450] == (255, 255, 226), axis=2))
    game.interact()
    scene.draw(game)
    on = scene.renderer.to_image()
    assert on[80:208, 192:320].mean() > off[80:208, 192:320].mean() * 3
    game.charge = 0.005
    game.update(0.03)
    scene.draw(game)
    discharged = scene.renderer.to_image()
    assert not game.lit and discharged[80:208, 192:320].mean() < 16


def test_flashlight_controls_and_drain():
    controller = main.Game()
    player = controller.player
    player.x, player.z = 0.0, 6.0
    window = Mock()
    window.mouse.delta = (0, 0)
    window.held.return_value = False
    window.just_pressed.side_effect = lambda key: key == "take"
    controller.update(0.05, window)
    assert player.lit and player.charge == pytest.approx(100 - 0.72 * 0.05)
    window.just_pressed.side_effect = lambda key: key == "light"
    charge = player.charge
    controller.update(0.05, window)
    assert not player.lit and player.charge == charge
    player.charge = 0
    controller.update(0.05, window)
    assert not player.lit


def test_battery_in_hand(game, village):
    game.x, game.z = BATTERIES[0]
    game.torch = True
    game.interact()
    assert game.picked_cell
    scene = Scene(village)
    game.reach = 0.35
    scene.draw(game)
    cell = scene.renderer.to_image().copy()
    game.picked_cell = False
    scene.draw(game)
    assert np.count_nonzero(scene.renderer.to_image() != cell) > 50


def test_pickup_animation_and_recovery(game, village):
    game.x, game.z, game.pitch = 0.0, 6.0, 0.18
    scene = Scene(village)
    game.interact()
    assert game.reach == pytest.approx(0.7) and not game.picked_cell
    game.update(0.35)
    scene.draw(game)
    reaching = scene.renderer.to_image().copy()
    game.update(0.35)
    assert game.reach == 0
    scene.draw(game)
    relaxed = scene.renderer.to_image()
    assert (
        np.count_nonzero(reaching[150:270, 100:260] != relaxed[150:270, 100:260]) > 500
    )


def test_pickup_cannot_interrupt_reaching(game):
    game.x, game.z = BATTERIES[0]
    game.torch = True
    game.interact()
    game.x, game.z = BATTERIES[1]
    game.interact()
    assert game.charge == 45 and BATTERIES[1] in game.batteries
    game.update(0.7)
    game.interact()
    assert BATTERIES[1] not in game.batteries
