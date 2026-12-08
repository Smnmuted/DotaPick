"""Safe mouse input controllers (Desktop + Dry-Run for tests/headless mode)."""

from __future__ import annotations

import random
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Protocol

from dotapick.config import DetectorConfig


class InputController(Protocol):
    def click(self, x: int, y: int) -> tuple[int, int, float]:
        """Click near (x, y) and return (actual_x, actual_y, delay_ms)."""
        ...


@dataclass
class DryRunInputController:
    """Records simulated clicks without touching the OS mouse."""

    config: DetectorConfig
    clicks: list[tuple[int, int, float]] = field(default_factory=list)

    def click(self, x: int, y: int) -> tuple[int, int, float]:
        jitter = self.config.click_jitter_px
        tx = x + random.randint(-jitter, jitter)
        ty = y + random.randint(-jitter, jitter)
        delay_ms = float(
            random.randint(
                self.config.click_delay_ms_min,
                max(self.config.click_delay_ms_min, self.config.click_delay_ms_max),
            )
        )
        self.clicks.append((tx, ty, delay_ms))
        return tx, ty, delay_ms


class DesktopInputController:
    """Human-like mouse clicker with lazy imports (safe on headless/Wayland systems)."""

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config

    def click(self, x: int, y: int) -> tuple[int, int, float]:
        jitter = self.config.click_jitter_px
        tx = max(0, x + random.randint(-jitter, jitter))
        ty = max(0, y + random.randint(-jitter, jitter))
        delay_ms = float(
            random.randint(
                self.config.click_delay_ms_min,
                max(self.config.click_delay_ms_min, self.config.click_delay_ms_max),
            )
        )
        time.sleep(delay_ms / 1000.0)

        # 1. Try pyautogui (Windows, macOS, X11)
        try:
            import pyautogui  # type: ignore

            pyautogui.moveTo(tx, ty, duration=random.uniform(0.06, 0.16))
            pyautogui.click(tx, ty)
            return tx, ty, delay_ms
        except Exception:
            pass

        # 2. Linux X11 fallback: xdotool
        if shutil.which("xdotool"):
            subprocess.run(
                ["xdotool", "mousemove", str(tx), str(ty), "click", "1"],
                check=True,
                timeout=3,
            )
            return tx, ty, delay_ms

        # 3. Linux Wayland fallback: ydotool
        if shutil.which("ydotool"):
            subprocess.run(
                ["ydotool", "mousemove", "--absolute", "-x", str(tx), "-y", str(ty)],
                check=True,
                timeout=3,
            )
            subprocess.run(["ydotool", "click", "0xC0"], check=True, timeout=3)
            return tx, ty, delay_ms

        raise RuntimeError(
            "No desktop input backend available. Install pyautogui (X11/Win/Mac) "
            "or xdotool/ydotool (Linux), or run with --dry-run."
        )
