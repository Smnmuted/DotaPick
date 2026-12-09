"""End-to-end and unit tests for DotaPick."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from dotapick.analytics import AnalyticsEngine
from dotapick.config import DetectorConfig, DotaPickConfig, GSIConfig
from dotapick.gsi import GSIServer, generate_gsi_config, parse_gsi_payload
from dotapick.input_ctrl import DryRunInputController
from dotapick.models import GSISnapshot, WatcherState
from dotapick.reporting import generate_full_report
from dotapick.simulator import seed_synthetic_dataset
from dotapick.storage import TelemetryStore
from dotapick.telegram_bot import MemoryNotifier
from dotapick.vision import (
    AcceptButtonDetector,
    StaticFrameCapture,
    render_synthetic_accept_frame,
)
from dotapick.watcher import DotaPickWatcher


class TestVisionDetector(unittest.TestCase):
    def test_detects_accept_button_1080p_and_1440p(self) -> None:
        detector = AcceptButtonDetector(DetectorConfig())
        for width, height in [(1920, 1080), (2560, 1440)]:
            frame = render_synthetic_accept_frame(width=width, height=height, show_button=True)
            res = detector.detect(frame)
            self.assertTrue(res.found, f"Failed to detect button at {width}x{height}: {res}")
            self.assertGreaterEqual(res.confidence, 0.80)
            self.assertIsNotNone(res.bbox)
            cx, cy = res.bbox.center
            # Expected center around (0.50*w, 0.51*h)
            self.assertAlmostEqual(cx, width * 0.50, delta=width * 0.03)
            self.assertAlmostEqual(cy, height * 0.51, delta=height * 0.03)

    def test_no_false_positive_without_button(self) -> None:
        detector = AcceptButtonDetector(DetectorConfig())
        frame = render_synthetic_accept_frame(show_button=False)
        res = detector.detect(frame)
        self.assertFalse(res.found)
        self.assertEqual(res.confidence, 0.0)


class TestWatcherFSMAndTelegram(unittest.TestCase):
    def test_debounce_accept_gsi_and_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = DotaPickConfig()
            cfg.app.db_path = str(Path(tmp) / "test.db")
            cfg.detector.confirm_frames = 2

            store = TelemetryStore(cfg.app.db_path)
            frames = [
                render_synthetic_accept_frame(show_button=False),
                render_synthetic_accept_frame(show_button=True),  # hit 1 (debounce)
                render_synthetic_accept_frame(show_button=True),  # hit 2 -> ACCEPT!
            ]
            capture = StaticFrameCapture(frames)
            detector = AcceptButtonDetector(cfg.detector)
            input_ctrl = DryRunInputController(cfg.detector)
            notifier = MemoryNotifier()

            watcher = DotaPickWatcher(cfg, store, capture, detector, input_ctrl, notifier)
            watcher.start_session()

            # Tick 1: empty lobby
            watcher.step()
            self.assertEqual(watcher.state, WatcherState.IN_QUEUE)
            self.assertEqual(len(input_ctrl.clicks), 0)

            # Tick 2: 1st positive frame (debouncing)
            watcher.step()
            self.assertEqual(watcher.state, WatcherState.IN_QUEUE)
            self.assertEqual(len(input_ctrl.clicks), 0)

            # Tick 3: 2nd positive frame -> clicks & notifies Telegram with ROI screenshot
            watcher.step()
            self.assertEqual(watcher.state, WatcherState.ACCEPTED_WAIT_LOAD)
            self.assertEqual(len(input_ctrl.clicks), 1)
            self.assertEqual(len(notifier.photos), 1)
            self.assertIn("Игра в Dota 2 найдена", notifier.photos[0][1])

            # GSI: Hero Selection
            watcher.handle_gsi_snapshot(
                GSISnapshot(game_state="DOTA_GAMERULES_STATE_HERO_SELECTION", match_id="777001")
            )
            self.assertEqual(watcher.state, WatcherState.HERO_SELECTION)

            # GSI: Post Game -> records outcome in SQLite
            watcher.handle_gsi_snapshot(
                GSISnapshot(
                    game_state="DOTA_GAMERULES_STATE_POST_GAME",
                    match_id="777001",
                    clock_time=2410,
                    hero_name="juggernaut",
                    kills=12,
                    deaths=3,
                    assists=11,
                    gpm=650,
                    xpm=720,
                    last_hits=310,
                    team_name="radiant",
                    win_team="radiant",
                )
            )
            self.assertEqual(watcher.state, WatcherState.POST_GAME)
            counts = store.quick_counts()
            self.assertEqual(counts["events"], 1)
            self.assertEqual(counts["outcomes"], 1)

            # Interactive Telegram commands
            self.assertIn("приостановлено", watcher.handle_command("/pause"))
            self.assertEqual(watcher.state, WatcherState.PAUSED)
            self.assertIn("возобновлено", watcher.handle_command("/resume"))
            self.assertEqual(watcher.state, WatcherState.IN_QUEUE)
            self.assertIn("Аналитика DotaPick", watcher.handle_command("/stats"))
            self.assertIn("Прогноз и Tilt Guard", watcher.handle_command("/predict"))
            # Inline keyboards attached to Match Found photo & Post-Game summary
            self.assertTrue(any(kb is not None for kb in notifier.keyboards))
            watcher.end_session()


class TestGSIServer(unittest.TestCase):
    def test_gsi_http_auth_and_parsing(self) -> None:
        received: list[GSISnapshot] = []
        cfg = GSIConfig(host="127.0.0.1", port=0, auth_token="secret_tok")
        server = GSIServer(cfg, on_snapshot=received.append)
        server.start()
        try:
            url = f"http://127.0.0.1:{server.port}/gsi"
            with httpx.Client(trust_env=False) as client:
                bad_resp = client.post(url, json={"auth": {"token": "wrong"}})
                self.assertEqual(bad_resp.status_code, 403)

                payload = {
                    "auth": {"token": "secret_tok"},
                    "map": {
                        "game_state": "DOTA_GAMERULES_STATE_GAME_IN_PROGRESS",
                        "matchid": "999123",
                        "clock_time": 600,
                    },
                    "hero": {"name": "npc_dota_hero_invoker"},
                    "player": {"kills": 5, "deaths": 1, "assists": 4, "gpm": 540, "xpm": 620},
                }
                ok_resp = client.post(url, json=payload)
                self.assertEqual(ok_resp.status_code, 200)
                self.assertEqual(len(received), 1)
                self.assertEqual(received[0].hero_name, "invoker")
                self.assertEqual(received[0].match_id, "999123")
        finally:
            server.stop()

    def test_gsi_cfg_generation(self) -> None:
        txt = generate_gsi_config("127.0.0.1", 4000, "tok123")
        self.assertIn("http://127.0.0.1:4000/gsi", txt)
        self.assertIn("tok123", txt)


class TestAnalyticsAndReporting(unittest.TestCase):
    def test_synthetic_pipeline_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "analytics.db"
            out_dir = Path(tmp) / "reports"
            store = TelemetryStore(db_path)

            seeded = seed_synthetic_dataset(store, n_sessions=70, seed=42)
            self.assertGreater(seeded["events"], 120)
            self.assertGreater(seeded["outcomes"], 100)

            engine = AnalyticsEngine(store)
            summary = engine.analyze()
            self.assertEqual(summary.total_events, seeded["events"])
            self.assertGreater(summary.avg_queue_sec, 0)
            self.assertEqual(len(summary.hypotheses), 3)
            self.assertTrue(len(summary.fatigue_curve) >= 3)
            self.assertTrue(len(summary.role_stats) == 3)

            files = generate_full_report(store, out_dir)
            self.assertTrue(files["markdown"].exists())
            self.assertTrue(files["html"].exists())
            self.assertTrue(files["dataset"].exists())
            self.assertIn("<svg", files["html"].read_text(encoding="utf-8"))


class TestPredictorAndTiltGuard(unittest.TestCase):
    def test_heuristic_baseline_on_empty_db(self) -> None:
        from datetime import datetime, timezone
        from dotapick.predictor import SessionPredictor

        with tempfile.TemporaryDirectory() as tmp:
            store = TelemetryStore(Path(tmp) / "empty.db")
            predictor = SessionPredictor(store)
            # Fresh evening game -> LOW risk
            fresh = predictor.assess(
                game_index_in_session=1,
                role_queue="Core",
                now=datetime(2026, 12, 9, 20, 0, tzinfo=timezone.utc),
            )
            self.assertEqual(fresh.model_type, "heuristic_baseline")
            self.assertEqual(fresh.tilt_risk, "LOW")

            # Late-night 4th game -> HIGH risk
            tired = predictor.assess(
                game_index_in_session=4,
                role_queue="Core",
                now=datetime(2026, 12, 9, 3, 0, tzinfo=timezone.utc),
            )
            self.assertEqual(tired.tilt_risk, "HIGH")
            self.assertLess(tired.predicted_win_prob, fresh.predicted_win_prob)

    def test_logistic_regression_learns_fatigue_pattern(self) -> None:
        from datetime import datetime, timezone
        from dotapick.predictor import SessionPredictor

        with tempfile.TemporaryDirectory() as tmp:
            store = TelemetryStore(Path(tmp) / "ml.db")
            seed_synthetic_dataset(store, n_sessions=60, seed=42)
            predictor = SessionPredictor(store)
            ev_now = datetime(2026, 12, 9, 20, 0, tzinfo=timezone.utc)

            g1 = predictor.assess(game_index_in_session=1, role_queue="Core", now=ev_now)
            g5 = predictor.assess(game_index_in_session=5, role_queue="Core", now=ev_now)
            self.assertEqual(g1.model_type, "logistic_regression")
            self.assertGreater(g1.training_samples, 50)
            self.assertGreater(g1.predicted_win_prob, g5.predicted_win_prob)
            self.assertIn("Прогноз и Tilt Guard", g5.format_telegram())


if __name__ == "__main__":
    unittest.main()
