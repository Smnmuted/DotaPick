"""Telegram Bot API client for real-time match alerts and remote control commands."""

from __future__ import annotations

import io
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

import httpx
from PIL import Image

from dotapick.config import TelegramConfig

logger = logging.getLogger(__name__)


class Notifier(Protocol):
    def send_text(self, text: str) -> bool: ...
    def send_image(self, image: Image.Image, caption: str) -> bool: ...


@dataclass
class MemoryNotifier:
    """In-memory notifier for dry-run mode and automated tests."""

    messages: list[str] = field(default_factory=list)
    photos: list[tuple[tuple[int, int], str]] = field(default_factory=list)

    def send_text(self, text: str) -> bool:
        self.messages.append(text)
        return True

    def send_image(self, image: Image.Image, caption: str) -> bool:
        self.photos.append((image.size, caption))
        return True


class TelegramBotClient:
    """Lightweight Telegram Bot API client using httpx (no webhook required)."""

    def __init__(self, config: TelegramConfig) -> None:
        self.config = config
        self._base_url = f"https://api.telegram.org/bot{config.bot_token}"
        self._client = httpx.Client(timeout=15.0)
        self._stop_event = threading.Event()
        self._poll_thread: Optional[threading.Thread] = None
        self._last_update_id: int = 0

    @property
    def is_configured(self) -> bool:
        return bool(self.config.enabled and self.config.bot_token and self.config.chat_id)

    def send_text(self, text: str) -> bool:
        if not self.is_configured:
            logger.debug("Telegram not configured; skipping text: %s", text)
            return False
        try:
            resp = self._client.post(
                f"{self._base_url}/sendMessage",
                json={
                    "chat_id": self.config.chat_id,
                    "text": text,
                    "parse_mode": "HTML",
                },
            )
            resp.raise_for_status()
            return True
        except Exception as exc:
            logger.warning("Telegram send_text failed: %s", exc)
            return False

    def send_image(self, image: Image.Image, caption: str) -> bool:
        if not self.is_configured:
            return False
        if not self.config.send_screenshot:
            return self.send_text(caption)
        try:
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            buf.seek(0)
            resp = self._client.post(
                f"{self._base_url}/sendPhoto",
                data={
                    "chat_id": self.config.chat_id,
                    "caption": caption,
                    "parse_mode": "HTML",
                },
                files={"photo": ("match_found.png", buf.getvalue(), "image/png")},
            )
            resp.raise_for_status()
            return True
        except Exception as exc:
            logger.warning("Telegram send_image failed, falling back to text: %s", exc)
            return self.send_text(caption)

    def start_command_polling(self, command_handler: Callable[[str], str]) -> None:
        """Start background getUpdates loop for /status, /pause, /resume, /stats."""
        if not (self.is_configured and self.config.poll_commands):
            return

        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.is_set():
                try:
                    resp = self._client.get(
                        f"{self._base_url}/getUpdates",
                        params={
                            "offset": self._last_update_id + 1,
                            "timeout": 10,
                            "allowed_updates": ["message"],
                        },
                        timeout=15.0,
                    )
                    resp.raise_for_status()
                    payload = resp.json()
                    for update in payload.get("result", []):
                        self._last_update_id = max(
                            self._last_update_id, int(update.get("update_id", 0))
                        )
                        msg = update.get("message") or {}
                        chat_id = str((msg.get("chat") or {}).get("id", ""))
                        text = str(msg.get("text", "")).strip()
                        # Security: ignore commands from unauthorized chats
                        if chat_id != str(self.config.chat_id) or not text.startswith("/"):
                            continue
                        reply = command_handler(text)
                        if reply:
                            self.send_text(reply)
                except Exception as exc:
                    logger.debug("Telegram polling error: %s", exc)
                    time.sleep(self.config.poll_interval_sec)

        self._poll_thread = threading.Thread(target=_loop, daemon=True)
        self._poll_thread.start()

    def close(self) -> None:
        self._stop_event.set()
        self._client.close()
