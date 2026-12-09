"""Finite State Machine (FSM) orchestrating CV detection, Auto-Accept, GSI, and Telegram."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from typing import Optional

from dotapick.config import DotaPickConfig
from dotapick.input_ctrl import InputController
from dotapick.models import (
    DetectionResult,
    GSISnapshot,
    MatchEvent,
    MatchOutcome,
    QueueSession,
    WatcherState,
    utc_now,
)
from dotapick.storage import TelemetryStore
from dotapick.telegram_bot import Notifier
from dotapick.vision import AcceptButtonDetector, ScreenCapture

logger = logging.getLogger(__name__)


class DotaPickWatcher:
    """Core runtime loop tying together screen detection, safe clicking, GSI, and telemetry."""

    def __init__(
        self,
        config: DotaPickConfig,
        store: TelemetryStore,
        capture: ScreenCapture,
        detector: AcceptButtonDetector,
        input_ctrl: InputController,
        notifier: Notifier,
    ) -> None:
        self.config = config
        self.store = store
        self.capture = capture
        self.detector = detector
        self.input_ctrl = input_ctrl
        self.notifier = notifier

        self._lock = threading.RLock()
        self.state: WatcherState = WatcherState.IN_QUEUE
        self.session: Optional[QueueSession] = None
        self.queue_started_at: datetime = utc_now()
        self.last_accept_mono: float = 0.0
        self.current_event_id: Optional[int] = None
        self.game_index_in_session: int = 1
        self._consecutive_hits: int = 0
        self._recorded_matches: set[str] = set()
        self._frame_counter: int = 0

    def start_session(self) -> int:
        with self._lock:
            self.session = QueueSession(
                started_at=utc_now(),
                region=self.config.app.region,
                game_mode=self.config.app.game_mode,
                role_queue=self.config.app.role_queue,
                party_size=self.config.app.party_size,
            )
            sid = self.store.start_session(self.session)
            self.queue_started_at = utc_now()
            self.state = WatcherState.IN_QUEUE
            self.game_index_in_session = 1
            return sid

    def end_session(self) -> None:
        with self._lock:
            if self.session and self.session.session_id is not None:
                self.store.end_session(self.session.session_id)

    def pause(self) -> None:
        with self._lock:
            self.state = WatcherState.PAUSED
            self._consecutive_hits = 0

    def resume(self) -> None:
        with self._lock:
            self.state = WatcherState.IN_QUEUE
            self.queue_started_at = utc_now()
            self._consecutive_hits = 0

    def handle_command(self, raw_cmd: str) -> str:
        """Process interactive Telegram bot commands."""
        cmd = raw_cmd.split()[0].lower()
        with self._lock:
            if cmd in ("/start", "/help"):
                return (
                    "<b>DotaPick Bot</b>\n"
                    "Команды управления:\n"
                    "/status — текущее состояние и таймер поиска\n"
                    "/pause — приостановить автопринятие\n"
                    "/resume — возобновить автопринятие\n"
                    "/stats — краткая аналитика по матчам и очередям\n"
                    "/predict — прогноз винрейта следующей игры и Tilt Guard"
                )
            if cmd == "/pause":
                self.pause()
                return "⏸ Автопринятие матчей <b>приостановлено</b>."
            if cmd == "/resume":
                self.resume()
                return "▶️ Автопринятие матчей <b>возобновлено</b>. Возвращаемся в поиск."
            if cmd == "/status":
                wait_sec = (utc_now() - self.queue_started_at).total_seconds()
                counts = self.store.quick_counts()
                return (
                    f"📊 <b>Статус DotaPick</b>\n"
                    f"Состояние: <code>{self.state.value}</code>\n"
                    f"В поиске: <b>{wait_sec:.0f} сек</b>\n"
                    f"Игра в сессии: #{self.game_index_in_session}\n"
                    f"Всего принято: {counts['events']} (доджей 9/10: {counts['dodges']})"
                )
            if cmd == "/stats":
                from dotapick.analytics import AnalyticsEngine

                engine = AnalyticsEngine(self.store)
                return engine.telegram_summary()
            if cmd == "/predict":
                from dotapick.predictor import SessionPredictor

                predictor = SessionPredictor(self.store)
                assessment = predictor.assess(
                    game_index_in_session=self.game_index_in_session,
                    role_queue=self.config.app.role_queue,
                )
                return assessment.format_telegram()
            return "Неизвестная команда. Используйте /help."

    def handle_gsi_snapshot(self, snap: GSISnapshot) -> None:
        """Update FSM and persist match outcomes from official Dota 2 GSI updates."""
        with self._lock:
            gs = snap.game_state
            if gs == "DOTA_GAMERULES_STATE_HERO_SELECTION":
                if self.state != WatcherState.HERO_SELECTION:
                    self.state = WatcherState.HERO_SELECTION
                    self.notifier.send_text(
                        "🎮 <b>Выбор героев начался!</b>\n"
                        f"Match ID: <code>{snap.match_id or 'pending'}</code>\n"
                        "Пора возвращаться за компьютер."
                    )
            elif gs in (
                "DOTA_GAMERULES_STATE_STRATEGY_TIME",
                "DOTA_GAMERULES_STATE_PRE_GAME",
                "DOTA_GAMERULES_STATE_GAME_IN_PROGRESS",
            ):
                self.state = WatcherState.IN_GAME
            elif gs == "DOTA_GAMERULES_STATE_POST_GAME":
                self.state = WatcherState.POST_GAME
                if snap.match_id and snap.match_id not in self._recorded_matches:
                    self._recorded_matches.add(snap.match_id)
                    result = "unknown"
                    if snap.win_team and snap.team_name:
                        result = (
                            "win"
                            if snap.win_team.lower() == snap.team_name.lower()
                            else "loss"
                        )
                    outcome = MatchOutcome(
                        match_id=snap.match_id,
                        event_id=self.current_event_id,
                        hero_name=snap.hero_name or "unknown",
                        role=self.config.app.role_queue,
                        result=result,
                        duration_sec=max(0, snap.clock_time),
                        kills=snap.kills,
                        deaths=snap.deaths,
                        assists=snap.assists,
                        gpm=snap.gpm,
                        xpm=snap.xpm,
                        last_hits=snap.last_hits,
                    )
                    self.store.record_match_outcome(outcome)
                    self.game_index_in_session += 1
                    self.queue_started_at = utc_now()
                    emoji = "🏆" if result == "win" else "💀" if result == "loss" else "🏁"
                    from dotapick.predictor import SessionPredictor

                    assessment = SessionPredictor(self.store).assess(
                        game_index_in_session=self.game_index_in_session,
                        role_queue=self.config.app.role_queue,
                    )
                    summary_msg = (
                        f"{emoji} <b>Матч завершён ({result.upper()})</b>\n"
                        f"Герой: <b>{outcome.hero_name}</b> | K/D/A: <b>{outcome.kills}/{outcome.deaths}/{outcome.assists}</b>\n"
                        f"GPM/XPM: <b>{outcome.gpm}/{outcome.xpm}</b> | Длительность: {outcome.duration_sec // 60} мин\n"
                        f"🧠 Прогноз следующей игры: <b>{assessment.predicted_win_prob:.1%}</b> (риск тильта: <b>{assessment.tilt_risk}</b>)"
                    )
                    if assessment.tilt_risk == "HIGH":
                        summary_msg += f"\n\n⚠️ <b>Tilt Guard:</b> {assessment.recommendation}"

                    self.notifier.send_text(
                        summary_msg,
                        buttons=[
                            [("⏸ Сделать перерыв", "/pause"), ("🧠 Подробнее", "/predict")],
                            [("📊 Статистика", "/stats")],
                        ],
                    )

    def step(self) -> DetectionResult:
        """Execute a single watcher tick: capture -> detect -> act -> log."""
        with self._lock:
            if self.state == WatcherState.PAUSED:
                return DetectionResult(found=False, confidence=0.0, method="paused")

            # Check for 9/10 dodge timeout while waiting for players to load
            now_mono = time.monotonic()
            if self.state == WatcherState.ACCEPTED_WAIT_LOAD:
                elapsed_since_accept = now_mono - self.last_accept_mono
                if elapsed_since_accept < self.config.app.post_accept_cooldown_sec:
                    return DetectionResult(found=False, confidence=0.0, method="cooldown")
                if elapsed_since_accept > self.config.app.dodge_timeout_sec:
                    if self.current_event_id is not None:
                        self.store.mark_event_dodged(self.current_event_id, True)
                    self.state = WatcherState.IN_QUEUE
                    self.queue_started_at = utc_now()
                    self.notifier.send_text(
                        "⚠️ <b>Матч не загрузился (9/10 додж)</b>\n"
                        "Возвращаемся в режим ожидания новой игры."
                    )

            if self.state in (WatcherState.HERO_SELECTION, WatcherState.IN_GAME):
                return DetectionResult(found=False, confidence=0.0, method="in_game")

            frame = self.capture.capture()
            det = self.detector.detect(frame)
            self._frame_counter += 1

            # Sample detector performance metrics for CV telemetry research
            if det.found or self._frame_counter % 10 == 0:
                self.store.record_detector_metric(
                    frame_time_ms=det.frame_time_ms,
                    confidence_score=det.confidence,
                    method=det.method,
                    detected=det.found,
                    watcher_state=self.state.value,
                )

            if not det.found or det.bbox is None:
                self._consecutive_hits = 0
                return det

            self._consecutive_hits += 1
            if self._consecutive_hits < self.config.detector.confirm_frames:
                return det

            # If we were waiting for load and a NEW Accept popup appeared, previous game was dodged
            if (
                self.state == WatcherState.ACCEPTED_WAIT_LOAD
                and self.current_event_id is not None
            ):
                self.store.mark_event_dodged(self.current_event_id, True)

            # Confirmed Match Found -> Auto-Accept!
            self._consecutive_hits = 0
            found_at = utc_now()
            queue_wait_sec = max(0.0, (found_at - self.queue_started_at).total_seconds())
            self.state = WatcherState.MATCH_FOUND

            cx, cy = det.bbox.center
            actual_x, actual_y, delay_ms = self.input_ctrl.click(cx, cy)
            accepted_at = utc_now()
            self.last_accept_mono = time.monotonic()
            self.state = WatcherState.ACCEPTED_WAIT_LOAD

            event = MatchEvent(
                session_id=self.session.session_id if self.session else None,
                found_at=found_at,
                accepted_at=accepted_at,
                queue_wait_sec=round(queue_wait_sec, 2),
                accept_latency_ms=round(delay_ms + det.frame_time_ms, 2),
                detection_method=det.method,
                confidence_score=det.confidence,
                was_dodged=False,
                day_of_week=found_at.weekday(),
                hour_of_day=found_at.hour,
                game_index_in_session=self.game_index_in_session,
            )
            self.current_event_id = self.store.record_match_event(event)

            caption = (
                "🔔 <b>Игра в Dota 2 найдена и автоматически принята!</b>\n"
                f"⏱ Время поиска: <b>{queue_wait_sec:.1f} сек</b>\n"
                f"⚡ Реакция: <b>{event.accept_latency_ms:.0f} мс</b> "
                f"(уверенность CV: {det.confidence:.0%})\n"
                f"🎯 Клик: <code>({actual_x}, {actual_y})</code> | Режим: {self.config.app.role_queue}"
            )
            roi_img, _, _ = self.detector.crop_roi(frame)
            self.notifier.send_image(
                roi_img,
                caption,
                buttons=[[("⏸ Пауза", "/pause"), ("📊 Статистика", "/stats")]],
            )
            return det

    def run_forever(self, stop_event: Optional[threading.Event] = None) -> None:
        """Main polling loop until Ctrl+C or stop_event."""
        self.start_session()
        interval = self.config.app.poll_interval_ms / 1000.0
        try:
            while stop_event is None or not stop_event.is_set():
                self.step()
                time.sleep(interval)
        except KeyboardInterrupt:
            logger.info("Watcher interrupted by user.")
        finally:
            self.end_session()
