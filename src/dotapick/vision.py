"""VAC-safe Computer Vision detector for the Dota 2 Match Ready / ACCEPT button.

Supports:
1. Optional OpenCV multi-scale template matching when opencv-python is installed
   and a template image is configured.
2. Zero-OpenCV NumPy + Pillow HSV color-band & rectangular geometry detector
   that works across resolutions (1080p, 1440p, 4K) and UI languages (EN/RU/etc.).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional, Protocol

import numpy as np
from PIL import Image, ImageDraw

from dotapick.config import DetectorConfig
from dotapick.models import BoundingBox, DetectionResult


class ScreenCapture(Protocol):
    """Protocol for capturing the current screen as a PIL RGB Image."""

    def capture(self) -> Image.Image: ...


class StaticFrameCapture:
    """Deterministic frame source for tests, replay, and dry-run demos."""

    def __init__(self, frames: list[Image.Image]) -> None:
        if not frames:
            raise ValueError("StaticFrameCapture requires at least one frame")
        self._frames = frames
        self._idx = 0

    def capture(self) -> Image.Image:
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return frame


class DesktopScreenCapture:
    """Cross-platform screen capture with automatic backend fallback & caching.

    Supports:
    - KDE Plasma Wayland: `spectacle -b -n -f -o <file>`
    - GNOME Wayland: `gnome-screenshot -f <file>`
    - wlroots Wayland (Sway/Hyprland): `grim <file>`
    - X11 / Windows / macOS: `mss` and `PIL.ImageGrab`
    """

    def __init__(self, monitor_index: int = 1) -> None:
        self.monitor_index = monitor_index
        self._disabled: set[str] = set()

    def _run_cli_capture(self, name: str, cmd_builder) -> Optional[Image.Image]:
        if name in self._disabled or not shutil.which(name):
            return None
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            subprocess.run(
                cmd_builder(str(tmp_path)),
                check=True,
                timeout=8,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if tmp_path.exists() and tmp_path.stat().st_size > 0:
                with Image.open(tmp_path) as img:
                    return img.convert("RGB")
        except Exception:
            self._disabled.add(name)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return None

    def capture(self) -> Image.Image:
        is_wayland = os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
        desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").upper()

        # 1. On X11 / Windows / macOS prefer mss (fastest)
        if not is_wayland and "mss" not in self._disabled:
            try:
                import mss  # type: ignore

                with mss.mss() as sct:
                    idx = min(self.monitor_index, len(sct.monitors) - 1)
                    raw = sct.grab(sct.monitors[idx])
                    return Image.frombytes("RGB", raw.size, raw.rgb)
            except Exception:
                self._disabled.add("mss")

        # 2. KDE Plasma Wayland: spectacle (background, silent, fullscreen)
        if "KDE" in desktop or shutil.which("spectacle"):
            img = self._run_cli_capture(
                "spectacle", lambda p: ["spectacle", "-b", "-n", "-f", "-o", p]
            )
            if img is not None:
                return img

        # 3. GNOME Wayland: gnome-screenshot
        img = self._run_cli_capture("gnome-screenshot", lambda p: ["gnome-screenshot", "-f", p])
        if img is not None:
            return img

        # 4. wlroots Wayland (Sway / Hyprland): grim
        img = self._run_cli_capture("grim", lambda p: ["grim", p])
        if img is not None:
            return img

        # 5. X11 fallback: mss / PIL.ImageGrab
        if "mss" not in self._disabled:
            try:
                import mss  # type: ignore

                with mss.mss() as sct:
                    idx = min(self.monitor_index, len(sct.monitors) - 1)
                    raw = sct.grab(sct.monitors[idx])
                    return Image.frombytes("RGB", raw.size, raw.rgb)
            except Exception:
                self._disabled.add("mss")

        if "imagegrab" not in self._disabled:
            try:
                from PIL import ImageGrab

                return ImageGrab.grab().convert("RGB")
            except Exception:
                self._disabled.add("imagegrab")

        raise RuntimeError(
            "No working screen capture backend found. "
            "On KDE Wayland install `spectacle`; on GNOME install `gnome-screenshot`; "
            "on Sway/Hyprland install `grim`; on X11/Win/Mac install `mss`."
        )


def _rgb_to_hsv_np(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0..255] -> H [0..360), S [0..1], V [0..1]."""
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nz = delta > 1e-6

    mask_r = nz & (cmax == r)
    mask_g = nz & (cmax == g)
    mask_b = nz & (cmax == b)

    h[mask_r] = (60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0))
    h[mask_g] = (60.0 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0))
    h[mask_b] = (60.0 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0))

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax
    return h, s, v


def _longest_true_run(mask_1d: np.ndarray) -> Optional[tuple[int, int]]:
    """Return (start, end_exclusive) of the longest contiguous True run."""
    if not np.any(mask_1d):
        return None
    padded = np.concatenate(([False], mask_1d, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    lengths = ends - starts
    best = int(np.argmax(lengths))
    return int(starts[best]), int(ends[best])


class AcceptButtonDetector:
    """Hybrid CV detector for the Dota 2 green ACCEPT / ПРИНЯТЬ button."""

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self._template_rgb: Optional[np.ndarray] = None
        if config.template_path:
            tpl_path = Path(config.template_path)
            if tpl_path.exists():
                self._template_rgb = np.asarray(Image.open(tpl_path).convert("RGB"))

    def crop_roi(self, frame: Image.Image) -> tuple[Image.Image, int, int]:
        w, h = frame.size
        x1_f, y1_f, x2_f, y2_f = self.config.roi
        x1 = max(0, int(w * x1_f))
        y1 = max(0, int(h * y1_f))
        x2 = min(w, int(w * x2_f))
        y2 = min(h, int(h * y2_f))
        return frame.crop((x1, y1, x2, y2)), x1, y1

    def _detect_template(
        self, roi_rgb: np.ndarray, offset_x: int, offset_y: int
    ) -> Optional[DetectionResult]:
        if self._template_rgb is None:
            return None
        try:
            import cv2  # type: ignore

            roi_gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
            tpl_gray = cv2.cvtColor(self._template_rgb, cv2.COLOR_RGB2GRAY)
            th, tw = tpl_gray.shape[:2]
            rh, rw = roi_gray.shape[:2]
            if th > rh or tw > rw:
                return None

            res = cv2.matchTemplate(roi_gray, tpl_gray, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            conf = float(max(0.0, min(1.0, max_val)))
            bbox = BoundingBox(
                x=offset_x + int(max_loc[0]),
                y=offset_y + int(max_loc[1]),
                width=int(tw),
                height=int(th),
            )
            return DetectionResult(
                found=conf >= self.config.confidence_threshold,
                confidence=conf,
                method="template",
                bbox=bbox,
            )
        except ImportError:
            return None

    def _detect_hsv_geometry(
        self, roi_rgb: np.ndarray, offset_x: int, offset_y: int
    ) -> DetectionResult:
        rh, rw = roi_rgb.shape[:2]
        if rh < 20 or rw < 20:
            return DetectionResult(found=False, confidence=0.0, method="hsv_geometry")

        h, s, v = _rgb_to_hsv_np(roi_rgb)
        # Dota 2 Accept button is a saturated emerald/forest green bar
        green_mask = (h >= 95.0) & (h <= 160.0) & (s >= 0.30) & (v >= 0.20) & (v <= 0.88)

        row_density = green_mask.mean(axis=1)
        y_run = _longest_true_run(row_density >= 0.14)
        if y_run is None:
            return DetectionResult(found=False, confidence=0.0, method="hsv_geometry")

        y1, y2 = y_run
        band = green_mask[y1:y2, :]
        col_density = band.mean(axis=0)
        x_run = _longest_true_run(col_density >= 0.35)
        if x_run is None:
            return DetectionResult(found=False, confidence=0.0, method="hsv_geometry")

        x1, x2 = x_run
        bw = x2 - x1
        bh = y2 - y1
        if bw < 30 or bh < 14:
            return DetectionResult(found=False, confidence=0.0, method="hsv_geometry")

        aspect = bw / max(bh, 1)
        area_frac = (bw * bh) / float(rw * rh)
        fill_ratio = float(green_mask[y1:y2, x1:x2].mean())

        # Geometry scoring: Accept button is wide (aspect ~2.2..5.5), solid green fill, centered
        aspect_score = 1.0 if 1.8 <= aspect <= 6.0 else max(0.0, 1.0 - abs(aspect - 3.5) / 4.0)
        area_score = 1.0 if 0.02 <= area_frac <= 0.45 else 0.25
        fill_score = min(1.0, fill_ratio / 0.72)

        # Centering bonus: Accept button sits near horizontal center of ROI
        cx_norm = ((x1 + x2) / 2.0) / rw
        center_score = max(0.0, 1.0 - abs(cx_norm - 0.5) * 2.5)

        confidence = float(
            0.45 * fill_score + 0.25 * aspect_score + 0.15 * area_score + 0.15 * center_score
        )
        found = (
            confidence >= self.config.confidence_threshold
            and fill_ratio >= 0.50
            and 1.6 <= aspect <= 6.5
        )
        return DetectionResult(
            found=found,
            confidence=round(confidence, 4),
            method="hsv_geometry",
            bbox=BoundingBox(x=offset_x + x1, y=offset_y + y1, width=bw, height=bh),
            notes=f"aspect={aspect:.2f}, fill={fill_ratio:.2f}, area={area_frac:.3f}",
        )

    def detect(self, frame: Image.Image) -> DetectionResult:
        t0 = time.perf_counter()
        roi_img, ox, oy = self.crop_roi(frame)
        roi_rgb = np.asarray(roi_img.convert("RGB"))

        tpl_res = self._detect_template(roi_rgb, ox, oy)
        hsv_res = self._detect_hsv_geometry(roi_rgb, ox, oy)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if tpl_res is not None and tpl_res.confidence >= hsv_res.confidence:
            tpl_res.frame_time_ms = round(elapsed_ms, 2)
            return tpl_res

        hsv_res.frame_time_ms = round(elapsed_ms, 2)
        return hsv_res


def render_synthetic_accept_frame(
    width: int = 1920,
    height: int = 1080,
    show_button: bool = True,
) -> Image.Image:
    """Generate a synthetic Dota 2 lobby frame with or without the green ACCEPT modal.

    Useful for unit tests, calibration, and offline demo mode.
    """
    img = Image.new("RGB", (width, height), color=(18, 22, 28))
    draw = ImageDraw.Draw(img)

    # Subtle dark lobby UI panels
    draw.rectangle([0, 0, width, int(height * 0.07)], fill=(25, 30, 38))
    draw.rectangle([0, int(height * 0.90), width, height], fill=(22, 26, 33))

    if show_button:
        # Modal backdrop
        mx1, my1 = int(width * 0.34), int(height * 0.36)
        mx2, my2 = int(width * 0.66), int(height * 0.64)
        draw.rectangle([mx1, my1, mx2, my2], fill=(28, 34, 42), outline=(72, 84, 96), width=3)

        # Signature Dota 2 emerald green ACCEPT button
        bx1, by1 = int(width * 0.41), int(height * 0.47)
        bx2, by2 = int(width * 0.59), int(height * 0.55)
        draw.rectangle([bx1, by1, bx2, by2], fill=(42, 138, 74), outline=(88, 204, 120), width=3)

    return img
