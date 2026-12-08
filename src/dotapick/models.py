"""Core domain models and finite state machine states."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class WatcherState(str, Enum):
    """Finite state machine states for the DotaPick watcher loop."""

    IDLE = "IDLE"
    PAUSED = "PAUSED"
    IN_QUEUE = "IN_QUEUE"
    MATCH_FOUND = "MATCH_FOUND"
    ACCEPTED_WAIT_LOAD = "ACCEPTED_WAIT_LOAD"
    HERO_SELECTION = "HERO_SELECTION"
    IN_GAME = "IN_GAME"
    POST_GAME = "POST_GAME"


@dataclass(slots=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)


@dataclass(slots=True)
class DetectionResult:
    found: bool
    confidence: float
    method: str  # "template", "hsv_geometry", "hybrid", "none"
    bbox: Optional[BoundingBox] = None
    frame_time_ms: float = 0.0
    notes: str = ""


@dataclass(slots=True)
class QueueSession:
    session_id: Optional[int] = None
    started_at: datetime = field(default_factory=utc_now)
    ended_at: Optional[datetime] = None
    region: str = "EU West"
    game_mode: str = "All Pick Ranked"
    role_queue: str = "Core"
    party_size: int = 1


@dataclass(slots=True)
class MatchEvent:
    event_id: Optional[int] = None
    session_id: Optional[int] = None
    found_at: datetime = field(default_factory=utc_now)
    accepted_at: Optional[datetime] = None
    queue_wait_sec: float = 0.0
    accept_latency_ms: float = 0.0
    detection_method: str = "hybrid"
    confidence_score: float = 0.0
    was_dodged: bool = False
    day_of_week: int = 0  # 0=Monday .. 6=Sunday
    hour_of_day: int = 0  # 0..23
    game_index_in_session: int = 1


@dataclass(slots=True)
class MatchOutcome:
    match_id: str
    event_id: Optional[int] = None
    recorded_at: datetime = field(default_factory=utc_now)
    hero_name: str = "unknown"
    role: str = "Core"
    result: str = "unknown"  # "win", "loss", "abandoned"
    duration_sec: int = 0
    kills: int = 0
    deaths: int = 0
    assists: int = 0
    gpm: int = 0
    xpm: int = 0
    last_hits: int = 0


@dataclass(slots=True)
class GSISnapshot:
    received_at: datetime = field(default_factory=utc_now)
    game_state: str = ""
    match_id: str = ""
    clock_time: int = 0
    hero_name: str = ""
    kills: int = 0
    deaths: int = 0
    assists: int = 0
    gpm: int = 0
    xpm: int = 0
    last_hits: int = 0
    team_name: str = ""
    win_team: str = ""
