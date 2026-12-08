"""SQLite telemetry repository for queue, accept, match outcome, and CV metrics."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

from dotapick.models import MatchEvent, MatchOutcome, QueueSession, utc_now

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS queue_sessions (
    session_id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    region TEXT NOT NULL,
    game_mode TEXT NOT NULL,
    role_queue TEXT NOT NULL,
    party_size INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS match_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER REFERENCES queue_sessions(session_id),
    found_at TEXT NOT NULL,
    accepted_at TEXT,
    queue_wait_sec REAL NOT NULL DEFAULT 0.0,
    accept_latency_ms REAL NOT NULL DEFAULT 0.0,
    detection_method TEXT NOT NULL,
    confidence_score REAL NOT NULL DEFAULT 0.0,
    was_dodged INTEGER NOT NULL DEFAULT 0,
    day_of_week INTEGER NOT NULL,
    hour_of_day INTEGER NOT NULL,
    game_index_in_session INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS match_outcomes (
    match_id TEXT PRIMARY KEY,
    event_id INTEGER REFERENCES match_events(event_id),
    recorded_at TEXT NOT NULL,
    hero_name TEXT NOT NULL,
    role TEXT NOT NULL,
    result TEXT NOT NULL,
    duration_sec INTEGER NOT NULL DEFAULT 0,
    kills INTEGER NOT NULL DEFAULT 0,
    deaths INTEGER NOT NULL DEFAULT 0,
    assists INTEGER NOT NULL DEFAULT 0,
    gpm INTEGER NOT NULL DEFAULT 0,
    xpm INTEGER NOT NULL DEFAULT 0,
    last_hits INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS detector_metrics (
    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at TEXT NOT NULL,
    frame_time_ms REAL NOT NULL,
    confidence_score REAL NOT NULL,
    method TEXT NOT NULL,
    detected INTEGER NOT NULL DEFAULT 0,
    watcher_state TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_found_at ON match_events(found_at);
CREATE INDEX IF NOT EXISTS idx_events_session ON match_events(session_id);
CREATE INDEX IF NOT EXISTS idx_outcomes_event ON match_outcomes(event_id);
"""


def _iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt is not None else None


class TelemetryStore:
    """Thread-safe SQLite store for DotaPick operational & research telemetry."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def start_session(self, session: QueueSession) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO queue_sessions (started_at, ended_at, region, game_mode, role_queue, party_size)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    _iso(session.started_at),
                    _iso(session.ended_at),
                    session.region,
                    session.game_mode,
                    session.role_queue,
                    session.party_size,
                ),
            )
            session_id = int(cur.lastrowid)
            session.session_id = session_id
            return session_id

    def end_session(self, session_id: int, ended_at: Optional[datetime] = None) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE queue_sessions SET ended_at = ? WHERE session_id = ?",
                (_iso(ended_at or utc_now()), session_id),
            )

    def record_match_event(self, event: MatchEvent) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO match_events (
                    session_id, found_at, accepted_at, queue_wait_sec,
                    accept_latency_ms, detection_method, confidence_score,
                    was_dodged, day_of_week, hour_of_day, game_index_in_session
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.session_id,
                    _iso(event.found_at),
                    _iso(event.accepted_at),
                    event.queue_wait_sec,
                    event.accept_latency_ms,
                    event.detection_method,
                    event.confidence_score,
                    int(event.was_dodged),
                    event.day_of_week,
                    event.hour_of_day,
                    event.game_index_in_session,
                ),
            )
            event_id = int(cur.lastrowid)
            event.event_id = event_id
            return event_id

    def mark_event_dodged(self, event_id: int, was_dodged: bool = True) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE match_events SET was_dodged = ? WHERE event_id = ?",
                (int(was_dodged), event_id),
            )

    def record_match_outcome(self, outcome: MatchOutcome) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO match_outcomes (
                    match_id, event_id, recorded_at, hero_name, role, result,
                    duration_sec, kills, deaths, assists, gpm, xpm, last_hits
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    outcome.match_id,
                    outcome.event_id,
                    _iso(outcome.recorded_at),
                    outcome.hero_name,
                    outcome.role,
                    outcome.result,
                    outcome.duration_sec,
                    outcome.kills,
                    outcome.deaths,
                    outcome.assists,
                    outcome.gpm,
                    outcome.xpm,
                    outcome.last_hits,
                ),
            )

    def record_detector_metric(
        self,
        frame_time_ms: float,
        confidence_score: float,
        method: str,
        detected: bool,
        watcher_state: str,
        recorded_at: Optional[datetime] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO detector_metrics (
                    recorded_at, frame_time_ms, confidence_score, method, detected, watcher_state
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    _iso(recorded_at or utc_now()),
                    frame_time_ms,
                    confidence_score,
                    method,
                    int(detected),
                    watcher_state,
                ),
            )

    def load_joined_df(self) -> pd.DataFrame:
        """Load match events joined with session metadata and match outcomes."""
        query = """
        SELECT
            e.event_id,
            e.session_id,
            e.found_at,
            e.accepted_at,
            e.queue_wait_sec,
            e.accept_latency_ms,
            e.detection_method,
            e.confidence_score,
            e.was_dodged,
            e.day_of_week,
            e.hour_of_day,
            e.game_index_in_session,
            s.region,
            s.game_mode,
            s.role_queue,
            s.party_size,
            o.match_id,
            o.hero_name,
            o.role AS outcome_role,
            o.result,
            o.duration_sec,
            o.kills,
            o.deaths,
            o.assists,
            o.gpm,
            o.xpm,
            o.last_hits
        FROM match_events e
        LEFT JOIN queue_sessions s ON e.session_id = s.session_id
        LEFT JOIN match_outcomes o ON o.event_id = e.event_id
        ORDER BY e.found_at ASC
        """
        with self._connect() as conn:
            return pd.read_sql_query(query, conn)

    def load_detector_metrics_df(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM detector_metrics ORDER BY recorded_at ASC", conn
            )

    def export_csv(self, output_dir: str | Path) -> dict[str, Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        joined_path = out / "dotapick_dataset.csv"
        metrics_path = out / "detector_metrics.csv"

        self.load_joined_df().to_csv(joined_path, index=False)
        self.load_detector_metrics_df().to_csv(metrics_path, index=False)
        return {"dataset": joined_path, "detector_metrics": metrics_path}

    def quick_counts(self) -> dict[str, int]:
        with self._connect() as conn:
            sessions = conn.execute("SELECT COUNT(*) FROM queue_sessions").fetchone()[0]
            events = conn.execute("SELECT COUNT(*) FROM match_events").fetchone()[0]
            outcomes = conn.execute("SELECT COUNT(*) FROM match_outcomes").fetchone()[0]
            dodges = conn.execute(
                "SELECT COUNT(*) FROM match_events WHERE was_dodged = 1"
            ).fetchone()[0]
        return {
            "sessions": int(sessions),
            "events": int(events),
            "outcomes": int(outcomes),
            "dodges": int(dodges),
        }
