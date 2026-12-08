"""Official Valve Dota 2 Game State Integration (GSI) HTTP receiver.

Dota 2 POSTs live match telemetry JSON to a local endpoint configured via
`gamestate_integration_dotapick.cfg`. Zero memory reading, 100% VAC-safe.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional

from dotapick.config import GSIConfig
from dotapick.models import GSISnapshot, utc_now


def parse_gsi_payload(payload: dict) -> GSISnapshot:
    """Extract normalized telemetry fields from a raw Dota 2 GSI JSON payload."""
    game_map = payload.get("map") or {}
    player = payload.get("player") or {}
    hero = payload.get("hero") or {}

    return GSISnapshot(
        received_at=utc_now(),
        game_state=str(game_map.get("game_state", "")),
        match_id=str(game_map.get("matchid", "")),
        clock_time=int(game_map.get("clock_time", 0) or 0),
        hero_name=str(hero.get("name", "")).replace("npc_dota_hero_", ""),
        kills=int(player.get("kills", 0) or 0),
        deaths=int(player.get("deaths", 0) or 0),
        assists=int(player.get("assists", 0) or 0),
        gpm=int(player.get("gpm", 0) or 0),
        xpm=int(player.get("xpm", 0) or 0),
        last_hits=int(player.get("last_hits", 0) or 0),
        team_name=str(player.get("team_name", "")),
        win_team=str(game_map.get("win_team", "")),
    )


def generate_gsi_config(
    host: str = "127.0.0.1",
    port: int = 4000,
    auth_token: str = "dotapick_local_token",
) -> str:
    """Generate Valve KeyValues config for Dota 2 Game State Integration."""
    return f'''"DotaPick Telemetry Integration"
{{
    "uri"           "http://{host}:{port}/gsi"
    "timeout"       "5.0"
    "buffer"        "0.2"
    "throttle"      "0.5"
    "heartbeat"     "15.0"
    "data"
    {{
        "provider"  "1"
        "map"       "1"
        "player"    "1"
        "hero"      "1"
    }}
    "auth"
    {{
        "token"     "{auth_token}"
    }}
}}
'''


class GSIServer:
    """Lightweight background HTTP server receiving Dota 2 GSI JSON updates."""

    def __init__(
        self,
        config: GSIConfig,
        on_snapshot: Callable[[GSISnapshot], None],
    ) -> None:
        self.config = config
        self.on_snapshot = on_snapshot
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.latest_snapshot: Optional[GSISnapshot] = None

    def start(self) -> None:
        auth_token = self.config.auth_token
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    data = json.loads(raw.decode("utf-8"))
                except Exception:
                    self.send_response(400)
                    self.end_headers()
                    return

                incoming_token = (data.get("auth") or {}).get("token", "")
                if auth_token and incoming_token != auth_token:
                    self.send_response(403)
                    self.end_headers()
                    return

                snap = parse_gsi_payload(data)
                parent.latest_snapshot = snap
                parent.on_snapshot(snap)

                self.send_response(200)
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return  # Silence default stderr HTTP access logs

        self._server = ThreadingHTTPServer((self.config.host, self.config.port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def port(self) -> int:
        if self._server is not None:
            return int(self._server.server_address[1])
        return self.config.port

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
