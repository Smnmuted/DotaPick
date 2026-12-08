"""Synthetic Dota 2 telemetry generator & optional OpenDota API importer."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import numpy as np

from dotapick.models import MatchEvent, MatchOutcome, QueueSession
from dotapick.storage import TelemetryStore

HERO_POOL = {
    "Core": ["juggernaut", "phantom_assassin", "ember_spirit", "storm_spirit", "faceless_void", "mars"],
    "Support": ["crystal_maiden", "rubick", "lion", "witch_doctor", "tusk", "snapfire"],
    "All Roles": ["pudge", "windrunner", "hoodwink", "mirana", "spirit_breaker", "dawnbreaker"],
}


def seed_synthetic_dataset(
    store: TelemetryStore,
    n_sessions: int = 85,
    seed: int = 42,
) -> dict[str, int]:
    """Generate realistic multi-week Dota 2 queue, accept, dodge, and match telemetry.

    Models:
    - Diurnal queue-time curve (faster in prime time 18:00-23:00, slower 03:00-10:00)
    - Role queue multipliers (Core > All Roles > Support)
    - 9/10 dodge probability (~10-16%, slightly higher on long queues)
    - Session fatigue curve (winrate & KDA gradually decline on game #3, #4, #5)
    """
    rng = np.random.default_rng(seed)
    base_time = datetime.now(timezone.utc) - timedelta(days=60)

    roles = ["Core", "Support", "All Roles"]
    role_probs = [0.52, 0.30, 0.18]
    role_q_mult = {"Core": 1.35, "All Roles": 0.92, "Support": 0.65}

    match_seq = 8_100_000_000
    events_created = 0
    outcomes_created = 0

    for s_idx in range(n_sessions):
        day_offset = int(rng.integers(0, 60))
        # Realistic gaming hours weighted toward evening prime time
        hour_choices = [10, 12, 14, 16, 18, 19, 20, 21, 22, 23, 0, 1, 2]
        hour_weights = np.array([0.03, 0.04, 0.05, 0.06, 0.10, 0.14, 0.16, 0.14, 0.11, 0.07, 0.05, 0.03, 0.02])
        start_hour = int(rng.choice(hour_choices, p=hour_weights))
        session_start = (base_time + timedelta(days=day_offset)).replace(
            hour=start_hour, minute=int(rng.integers(0, 55)), second=0, microsecond=0
        )

        role = str(rng.choice(roles, p=role_probs))
        party_size = int(rng.choice([1, 2, 3], p=[0.68, 0.22, 0.10]))
        session = QueueSession(
            started_at=session_start,
            region="EU West",
            game_mode="All Pick Ranked",
            role_queue=role,
            party_size=party_size,
        )
        sid = store.start_session(session)

        n_games = int(rng.choice([1, 2, 3, 4, 5], p=[0.18, 0.30, 0.26, 0.16, 0.10]))
        cursor_time = session_start

        for game_idx in range(1, n_games + 1):
            cur_hour = cursor_time.hour
            is_prime = 18 <= cur_hour <= 23
            base_q = 105.0 if is_prime else 215.0
            mean_q = base_q * role_q_mult[role] * (1.0 + 0.12 * (party_size - 1))
            queue_wait = float(np.clip(rng.gamma(shape=3.2, scale=mean_q / 3.2), 18.0, 680.0))

            dodge_prob = min(0.28, 0.08 + (queue_wait / 1800.0))
            was_dodged = bool(rng.random() < dodge_prob)

            found_at = cursor_time + timedelta(seconds=queue_wait)
            accept_latency = float(rng.normal(loc=580.0, scale=110.0))
            accept_latency = max(220.0, accept_latency)
            conf = float(np.clip(rng.normal(loc=0.91, scale=0.045), 0.74, 0.99))

            ev = MatchEvent(
                session_id=sid,
                found_at=found_at,
                accepted_at=found_at + timedelta(milliseconds=accept_latency),
                queue_wait_sec=round(queue_wait, 1),
                accept_latency_ms=round(accept_latency, 1),
                detection_method="hsv_geometry",
                confidence_score=round(conf, 3),
                was_dodged=was_dodged,
                day_of_week=found_at.weekday(),
                hour_of_day=found_at.hour,
                game_index_in_session=game_idx,
            )
            ev_id = store.record_match_event(ev)
            events_created += 1

            store.record_detector_metric(
                frame_time_ms=round(float(rng.normal(11.5, 2.2)), 2),
                confidence_score=ev.confidence_score,
                method="hsv_geometry",
                detected=True,
                watcher_state="IN_QUEUE",
                recorded_at=found_at,
            )

            if was_dodged:
                cursor_time = found_at + timedelta(seconds=40)
                continue

            # Win probability combines baseline skill + fatigue penalty + mild long-queue penalty
            base_wr = 0.58 if is_prime else 0.53
            fatigue_pen = max(0, game_idx - 2) * 0.065
            queue_pen = 0.04 if queue_wait > 240 else 0.0
            win_prob = float(np.clip(base_wr - fatigue_pen - queue_pen, 0.25, 0.78))
            is_win = bool(rng.random() < win_prob)

            duration_sec = int(np.clip(rng.normal(2340, 480), 1140, 4200))
            hero = str(rng.choice(HERO_POOL[role]))
            is_core = role == "Core"

            kills = int(np.clip(rng.normal(9.5 if is_core else 4.2, 3.2) + (2 if is_win else -1.5), 0, 28))
            deaths = int(np.clip(rng.normal(4.8 if is_win else 7.8, 2.3), 0, 18))
            assists = int(np.clip(rng.normal(11 if is_core else 17, 4.5), 1, 35))
            gpm = int(np.clip(rng.normal(615 if is_core else 375, 75) + (55 if is_win else -45), 240, 950))
            xpm = int(np.clip(gpm * rng.uniform(1.08, 1.25), 300, 1100))
            last_hits = int(np.clip((gpm * (duration_sec / 60.0)) / 78.0, 20, 650))

            match_seq += 1
            store.record_match_outcome(
                MatchOutcome(
                    match_id=str(match_seq),
                    event_id=ev_id,
                    recorded_at=found_at + timedelta(seconds=duration_sec),
                    hero_name=hero,
                    role=role,
                    result="win" if is_win else "loss",
                    duration_sec=duration_sec,
                    kills=kills,
                    deaths=deaths,
                    assists=assists,
                    gpm=gpm,
                    xpm=xpm,
                    last_hits=last_hits,
                )
            )
            outcomes_created += 1
            cursor_time = found_at + timedelta(seconds=duration_sec + int(rng.integers(90, 360)))

        store.end_session(sid, ended_at=cursor_time)

    return {"sessions": n_sessions, "events": events_created, "outcomes": outcomes_created}


def import_opendota_matches(
    store: TelemetryStore,
    account_id: int,
    limit: int = 30,
) -> int:
    """Fetch public match history from OpenDota API and store into match_outcomes."""
    url = f"https://api.opendota.com/api/players/{account_id}/matches"
    resp = httpx.get(url, params={"limit": limit}, timeout=15.0)
    resp.raise_for_status()
    rows = resp.json()
    imported = 0
    for row in rows:
        match_id = str(row.get("match_id", ""))
        if not match_id:
            continue
        is_radiant = int(row.get("player_slot", 0)) < 128
        radiant_win = bool(row.get("radiant_win", False))
        won = (is_radiant and radiant_win) or ((not is_radiant) and (not radiant_win))

        start_ts = int(row.get("start_time", 0) or 0)
        dt = datetime.fromtimestamp(start_ts, tz=timezone.utc) if start_ts else datetime.now(timezone.utc)
        store.record_match_outcome(
            MatchOutcome(
                match_id=match_id,
                event_id=None,
                recorded_at=dt,
                hero_name=f"hero_{row.get('hero_id', 'unknown')}",
                role="OpenDota",
                result="win" if won else "loss",
                duration_sec=int(row.get("duration", 0) or 0),
                kills=int(row.get("kills", 0) or 0),
                deaths=int(row.get("deaths", 0) or 0),
                assists=int(row.get("assists", 0) or 0),
                gpm=0,
                xpm=0,
                last_hits=0,
            )
        )
        imported += 1
    return imported
