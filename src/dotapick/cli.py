"""Command-line interface for DotaPick."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from dotapick.config import DotaPickConfig
from dotapick.gsi import GSIServer, generate_gsi_config
from dotapick.input_ctrl import DesktopInputController, DryRunInputController
from dotapick.reporting import generate_full_report
from dotapick.simulator import import_opendota_matches, seed_synthetic_dataset
from dotapick.storage import TelemetryStore
from dotapick.telegram_bot import MemoryNotifier, TelegramBotClient
from dotapick.vision import (
    AcceptButtonDetector,
    DesktopScreenCapture,
    StaticFrameCapture,
    render_synthetic_accept_frame,
)
from dotapick.watcher import DotaPickWatcher


def _cmd_run(args: argparse.Namespace) -> None:
    cfg = DotaPickConfig.load(args.config)
    if args.dry_run:
        cfg.app.dry_run = True

    store = TelemetryStore(cfg.app.db_path)
    detector = AcceptButtonDetector(cfg.detector)

    if cfg.app.dry_run:
        frames = [
            render_synthetic_accept_frame(show_button=False),
            render_synthetic_accept_frame(show_button=True),
            render_synthetic_accept_frame(show_button=True),
        ]
        capture = StaticFrameCapture(frames)
        input_ctrl = DryRunInputController(cfg.detector)
        notifier = MemoryNotifier()
        watcher = DotaPickWatcher(cfg, store, capture, detector, input_ctrl, notifier)
        watcher.start_session()
        for _ in range(3):
            res = watcher.step()
            print(f"[DRY-RUN] state={watcher.state.value} found={res.found} conf={res.confidence:.2f}")
        watcher.end_session()
        print(f"[DRY-RUN] clicks={input_ctrl.clicks}")
        print(f"[DRY-RUN] notifications={len(notifier.photos) + len(notifier.messages)}")
        return

    capture = DesktopScreenCapture()
    input_ctrl = DesktopInputController(cfg.detector)
    tg = TelegramBotClient(cfg.telegram)
    watcher = DotaPickWatcher(cfg, store, capture, detector, input_ctrl, tg)

    gsi_server = None
    if cfg.gsi.enabled:
        gsi_server = GSIServer(cfg.gsi, on_snapshot=watcher.handle_gsi_snapshot)
        gsi_server.start()
        print(f"[GSI] Listening on http://{cfg.gsi.host}:{gsi_server.port}/gsi")

    tg.start_command_polling(watcher.handle_command)
    tg.send_text(
        "🚀 <b>DotaPick запущен</b> и отслеживает поиск матча.",
        buttons=[
            [("⏸ Пауза", "/pause"), ("▶️ Продолжить", "/resume")],
            [("🧠 Прогноз", "/predict"), ("📊 Статистика", "/stats")],
        ],
    )

    print("[DotaPick] Watching screen for Dota 2 ACCEPT button. Press Ctrl+C to stop.")
    try:
        watcher.run_forever()
    finally:
        if gsi_server:
            gsi_server.stop()
        tg.close()


def _cmd_gsi_config(args: argparse.Namespace) -> None:
    cfg = DotaPickConfig.load(args.config)
    content = generate_gsi_config(cfg.gsi.host, cfg.gsi.port, cfg.gsi.auth_token)
    out = Path(args.output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    print(f"GSI config written to: {out.resolve()}")
    print(
        "Copy this file into:\n"
        "  Windows: <Steam>/steamapps/common/dota 2 beta/game/dota/cfg/gamestate_integration/\n"
        "  Linux:   ~/.local/share/Steam/steamapps/common/dota 2 beta/game/dota/cfg/gamestate_integration/"
    )


def _cmd_report(args: argparse.Namespace) -> None:
    cfg = DotaPickConfig.load(args.config)
    store = TelemetryStore(args.db or cfg.app.db_path)
    out_dir = args.out or cfg.analytics.export_dir
    files = generate_full_report(store, out_dir)
    print("Generated analytics artifacts:")
    for key, path in files.items():
        print(f"  - {key}: {path}")


def _cmd_demo(args: argparse.Namespace) -> None:
    db_path = Path(args.db)
    if db_path.exists():
        db_path.unlink()
    store = TelemetryStore(db_path)
    stats = seed_synthetic_dataset(store, n_sessions=args.sessions, seed=42)
    print(f"Seeded synthetic dataset: {stats}")
    files = generate_full_report(store, args.out)
    print("Generated demo research report:")
    for key, path in files.items():
        print(f"  - {key}: {path}")


def _cmd_test_telegram(args: argparse.Namespace) -> None:
    cfg = DotaPickConfig.load(args.config)
    tg = TelegramBotClient(cfg.telegram)
    if not tg.is_configured:
        print("Telegram is not configured. Set DOTAPICK_TELEGRAM_TOKEN and DOTAPICK_TELEGRAM_CHAT_ID.")
        return
    ok = tg.send_text("✅ <b>DotaPick:</b> тестовое подключение к Telegram Bot API успешно!")
    print("Sent!" if ok else "Failed to send message.")
    tg.close()


def _cmd_import_opendota(args: argparse.Namespace) -> None:
    cfg = DotaPickConfig.load(args.config)
    store = TelemetryStore(args.db or cfg.app.db_path)
    count = import_opendota_matches(store, args.account_id, limit=args.limit)
    print(f"Imported {count} matches from OpenDota for account_id={args.account_id}")


def _cmd_predict(args: argparse.Namespace) -> None:
    from dotapick.predictor import SessionPredictor

    cfg = DotaPickConfig.load(args.config)
    store = TelemetryStore(args.db or cfg.app.db_path)
    assessment = SessionPredictor(store).assess(
        game_index_in_session=args.game_index,
        role_queue=args.role or cfg.app.role_queue,
        expected_queue_sec=args.queue_sec,
    )
    print(f"Model: {assessment.model_type} (samples={assessment.training_samples})")
    print(f"Predicted win probability: {assessment.predicted_win_prob:.1%}")
    print(f"Tilt/fatigue risk: {assessment.tilt_risk} (streak={assessment.current_streak})")
    for reason in assessment.reasons:
        print(f"  - {reason}")
    print(f"Recommendation: {assessment.recommendation}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dotapick",
        description="DotaPick: VAC-safe Dota 2 Auto-Accepter, Telegram Bot & Data Research Platform",
    )
    parser.add_argument("-c", "--config", default="config.yaml", help="Path to YAML config file")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")

    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run the Dota 2 match watcher & Telegram bot")
    p_run.add_argument("--dry-run", action="store_true", help="Run offline simulation without desktop UI")
    p_run.set_defaults(func=_cmd_run)

    p_gsi = sub.add_parser("gsi-config", help="Generate Dota 2 Game State Integration .cfg file")
    p_gsi.add_argument("-o", "--output", default="gamestate_integration_dotapick.cfg")
    p_gsi.set_defaults(func=_cmd_gsi_config)

    p_rep = sub.add_parser("report", help="Generate Markdown, HTML dashboard, and CSV analytics")
    p_rep.add_argument("--db", default=None, help="Override SQLite DB path")
    p_rep.add_argument("--out", default=None, help="Output directory for reports")
    p_rep.set_defaults(func=_cmd_report)

    p_demo = sub.add_parser("demo", help="Seed synthetic telemetry and build full research report")
    p_demo.add_argument("--db", default="data/demo_dotapick.db")
    p_demo.add_argument("--out", default="reports/demo")
    p_demo.add_argument("--sessions", type=int, default=85)
    p_demo.set_defaults(func=_cmd_demo)

    p_tg = sub.add_parser("test-telegram", help="Send a test message via Telegram bot")
    p_tg.set_defaults(func=_cmd_test_telegram)

    p_od = sub.add_parser("import-opendota", help="Import public matches from OpenDota API")
    p_od.add_argument("account_id", type=int, help="Steam32 account_id")
    p_od.add_argument("--limit", type=int, default=30)
    p_od.add_argument("--db", default=None)
    p_od.set_defaults(func=_cmd_import_opendota)

    p_pred = sub.add_parser("predict", help="Predict next-game win probability and Tilt Guard risk")
    p_pred.add_argument("--game-index", type=int, default=1, help="Upcoming game number in session")
    p_pred.add_argument("--role", default=None, help="Role queue (Core / Support / All Roles)")
    p_pred.add_argument("--queue-sec", type=float, default=120.0, help="Expected queue time in seconds")
    p_pred.add_argument("--db", default=None, help="Override SQLite DB path")
    p_pred.set_defaults(func=_cmd_predict)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args.func(args)
