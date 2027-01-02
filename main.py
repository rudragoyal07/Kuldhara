"""Kuldhara: The Silent Gate. A fictional first-person village exploration game."""

import os

os.environ.setdefault("NUMBA_NUM_THREADS", str(min(6, os.cpu_count() or 1)))

import sdl2
from LiquidRed.gui import Window

from view import Scene
from village import Journey, Village


class Game:
    """Translate keyboard and mouse input into camera and movement updates."""

    def __init__(self):
        self.village = Village()
        self.player = Journey(self.village)

    def update(self, dt, window):
        """Apply one frame of player input.

        Parameters
        ----------
        dt : float
            Elapsed seconds, capped to keep steps smaller than a wall.
        window : Window
            LiquidRed keyboard and mouse input.
        """
        dt = min(dt, 0.08)
        held = window.held
        game = self.player
        dx, dy = window.mouse.delta
        game.yaw += dx * 0.0026 + dt * 1.85 * (held("right") - held("left"))
        game.pitch += dy * 0.0026 + dt * 1.5 * (held("down") - held("up"))
        game.pitch = max(-1.12, min(1.15, game.pitch))
        if window.just_pressed("take"):
            game.interact()
        if window.just_pressed("light") and game.torch and game.charge > 0:
            game.lit = not game.lit
        game.update(dt, held("w") - held("s"), held("d") - held("a"))


def main():
    """Start the desktop game and release mouse capture when leaving."""
    game = Game()
    scene = Scene(game.village)
    window = Window(scene.renderer, title="Kuldhara | The Silent Gate", scale=2, fps=60)
    window.bind(sdl2.SDLK_e, "take")
    window.bind(sdl2.SDLK_f, "light")
    try:
        window.set_relative_mouse(True)
        while window.poll():
            game.update(window.tick(), window)
            scene.draw(game.player)
            window.present()
    finally:
        window.set_relative_mouse(False)
        window.close()


if __name__ == "__main__":
    main()
