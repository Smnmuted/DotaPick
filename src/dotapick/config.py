"""Configuration loading and validation using Pydantic v2."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field


class AppConfig(BaseModel):
    db_path: str = "data/dotapick.db"
    dry_run: bool = False
    poll_interval_ms: int = Field(default=400, ge=50, le=5000)
    post_accept_cooldown_sec: float = Field(default=12.0, ge=1.0, le=60.0)
    dodge_timeout_sec: float = Field(default=45.0, ge=10.0, le=180.0)
    region: str = "EU West"
    game_mode: str = "All Pick Ranked"
    role_queue: str = "Core"
    party_size: int = Field(default=1, ge=1, le=5)


class DetectorConfig(BaseModel):
    # Normalized ROI: (x1, y1, x2, y2) in [0, 1]
    roi: tuple[float, float, float, float] = (0.30, 0.35, 0.70, 0.65)
    confidence_threshold: float = Field(default=0.72, ge=0.1, le=1.0)
    confirm_frames: int = Field(default=2, ge=1, le=10)
    template_path: Optional[str] = None
    click_delay_ms_min: int = Field(default=350, ge=0, le=5000)
    click_delay_ms_max: int = Field(default=900, ge=0, le=5000)
    click_jitter_px: int = Field(default=12, ge=0, le=50)


class GSIConfig(BaseModel):
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = Field(default=4000, ge=0, le=65535)
    auth_token: str = "dotapick_local_token"


class TelegramConfig(BaseModel):
    enabled: bool = True
    bot_token: str = ""
    chat_id: str = ""
    send_screenshot: bool = True
    poll_commands: bool = True
    poll_interval_sec: float = Field(default=2.0, ge=0.5, le=30.0)


class AnalyticsConfig(BaseModel):
    export_dir: str = "reports"
    opendota_account_id: Optional[int] = None


class DotaPickConfig(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    gsi: GSIConfig = Field(default_factory=GSIConfig)
    telegram: TelegramConfig = Field(default_factory=TelegramConfig)
    analytics: AnalyticsConfig = Field(default_factory=AnalyticsConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "DotaPickConfig":
        raw: dict = {}
        if path is not None:
            cfg_path = Path(path)
            if cfg_path.exists():
                with cfg_path.open("r", encoding="utf-8") as fh:
                    raw = yaml.safe_load(fh) or {}

        config = cls.model_validate(raw)

        # Environment variable overrides (secrets should live in env, not git)
        env_token = os.getenv("DOTAPICK_TELEGRAM_TOKEN")
        env_chat = os.getenv("DOTAPICK_TELEGRAM_CHAT_ID")
        env_db = os.getenv("DOTAPICK_DB_PATH")

        if env_token:
            config.telegram.bot_token = env_token
        if env_chat:
            config.telegram.chat_id = env_chat
        if env_db:
            config.app.db_path = env_db

        return config
