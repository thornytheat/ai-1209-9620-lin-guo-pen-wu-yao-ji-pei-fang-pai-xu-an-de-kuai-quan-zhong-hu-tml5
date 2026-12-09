"""Standard-library ThreadingHTTPServer API for orchard spray formulation ranking."""

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from orchard_spray_rank.agronomy_wal_ckpt.contracts import (
    IdempotencyPayloadMismatchError,
    OptimisticLockConflictError,
    RuleSnapshotNotFoundError,
    ShardNotFoundError,
)
from orchard_spray_rank.drift_nozzle_guard.contracts import FutureWindowLeakError, StaleRuleVersionError
from orchard_spray_rank.parcel_plot_feed.contracts import ParcelObservation

from .coordinator import OrchardSprayCoordinator

ROUTE_TABLE: Tuple[Dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and WAL ledger state"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API routes"},
    {"method": "GET", "path": "/api/v1/rank/scores", "summary": "Current formulation ranking scores"},
    {"method": "POST", "path": "/api/v1/rank/commit", "summary": "Commit masked parcel shard"},
    {"method": "POST", "path": "/api/v1/rank/retract", "summary": "Retract late parcel shard"},
    {"method": "POST", "path": "/api/v1/rules/rollback", "summary": "Rollback rule version"},
    {"method": "POST", "path": "/api/v1/zones/screen", "summary": "Screen zones for stale plots and coordinated wind drift (no ledger write)"},
    {"method": "POST", "path": "/api/v1/zones/commit-screen", "summary": "Screen zones and commit only retained parcels with evidence"},
)


class SprayRankRouter:
    """Pure request dispatcher decoupled from socket transport for deterministic testing."""

    def __init__(self, coordinator: OrchardSprayCoordinator) -> None:
        self.coordinator = coordinator

    @staticmethod
    def _parse_zone_observations(payload: Dict[str, Any]) -> list[ParcelObservation]:
        """Parse observations from the common manifest shapes/key names."""
        for key in ("observations", "parcels", "records", "items"):
            raw_obs = payload.get(key)
            if isinstance(raw_obs, list) and raw_obs:
                return [ParcelObservation.from_dict(item) for item in raw_obs]
        zones = payload.get("zones")
        if isinstance(zones, dict) and zones:
            raw_items = [item for zone_items in zones.values() if isinstance(zone_items, list) for item in zone_items]
            if raw_items:
                return [ParcelObservation.from_dict(item) for item in raw_items]
        raise ValueError("zone screening payload requires a non-empty 'observations' list")

    def dispatch(self, method: str, raw_path: str, body: Optional[Dict[str, Any]] = None) -> Tuple[int, Dict[str, Any]]:
        """Route an HTTP method + path + JSON payload to a status code and JSON body."""
        path = urlparse(raw_path).path
        verb, payload = method.upper(), body or {}
        try:
            if verb == "GET" and path == "/healthz":
                head = self.coordinator.head_state()
                return HTTPStatus.OK, {
                    "status": "ok", "active_rule_version": head.active_rule_version,
                    "generation_id": head.generation_id, "lock_rev": head.lock_rev, "journal_mode": head.journal_mode,
                }
            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(ROUTE_TABLE)}
            if verb == "GET" and path == "/api/v1/rank/scores":
                return HTTPStatus.OK, self.coordinator.current_rankings()
            if verb == "POST" and path == "/api/v1/rank/commit":
                raw_obs = payload.get("observations")
                if not isinstance(raw_obs, list) or not raw_obs:
                    return HTTPStatus.BAD_REQUEST, {"error": "observations must be a non-empty list"}
                observations = [ParcelObservation.from_dict(item) for item in raw_obs]
                cutoff = int(payload["cutoff_epoch_s"]) if "cutoff_epoch_s" in payload else None
                if bool(payload.get("zone_screen", False)):
                    # Tolerant zone screening entry: stale/expired plots are
                    # rejected individually, zone drift decides block vs trim,
                    # and only retained parcels reach the ledger.
                    expected_rev = payload.get("expected_lock_rev")
                    lock_rev = self.coordinator.head_state().lock_rev if expected_rev is None else int(expected_rev)
                    return HTTPStatus.OK, self.coordinator.commit_zone_screen(
                        observations, str(payload.get("shard_id", "zone-screen-commit")),
                        str(payload.get("idempotency_key", "zone-screen-commit-key")),
                        lock_rev, cutoff,
                    )
                return HTTPStatus.OK, self.coordinator.commit_parcels(
                    observations, str(payload["shard_id"]), str(payload["idempotency_key"]),
                    int(payload["expected_lock_rev"]), cutoff,
                )
            if verb == "POST" and path == "/api/v1/zones/screen":
                observations = self._parse_zone_observations(payload)
                cutoff = int(payload["cutoff_epoch_s"]) if "cutoff_epoch_s" in payload else None
                report = self.coordinator.screen_zone_report(observations, cutoff)
                return HTTPStatus.OK, report.to_dict()
            if verb == "POST" and path == "/api/v1/zones/commit-screen":
                cutoff = int(payload["cutoff_epoch_s"]) if "cutoff_epoch_s" in payload else None
                batches = payload.get("batches")
                expected_rev = payload.get("expected_lock_rev")
                lock_rev = self.coordinator.head_state().lock_rev if expected_rev is None else int(expected_rev)
                shard_id = str(payload.get("shard_id", "zone-screen-api"))
                idem_key = str(payload.get("idempotency_key", "zone-screen-api-key"))
                if isinstance(batches, list) and batches and all(isinstance(batch, list) for batch in batches):
                    parts = [[ParcelObservation.from_dict(item) for item in batch] for batch in batches]
                    result = self.coordinator.commit_zone_screen_parts(
                        parts, shard_id, idem_key, lock_rev, cutoff,
                    )
                else:
                    observations = self._parse_zone_observations(payload)
                    result = self.coordinator.commit_zone_screen(
                        observations, shard_id, idem_key, lock_rev, cutoff,
                    )
                return HTTPStatus.OK, result
            if verb == "POST" and path == "/api/v1/rank/retract":
                return HTTPStatus.OK, self.coordinator.retract_parcel_shard(
                    str(payload["shard_id"]), int(payload["expected_lock_rev"]),
                    str(payload.get("reason", "late_efficacy_retraction")),
                )
            if verb == "POST" and path == "/api/v1/rules/rollback":
                return HTTPStatus.OK, self.coordinator.rollback_rule_version(
                    str(payload["target_rule_version"]), int(payload["expected_lock_rev"]),
                    str(payload.get("reason", "rule_version_rollback")),
                )
            return HTTPStatus.NOT_FOUND, {"error": "route_not_found", "method": verb, "path": path}
        except (OptimisticLockConflictError, IdempotencyPayloadMismatchError) as exc:
            return HTTPStatus.CONFLICT, {"error": type(exc).__name__, "detail": str(exc)}
        except (StaleRuleVersionError, FutureWindowLeakError) as exc:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": type(exc).__name__, "detail": str(exc)}
        except (ShardNotFoundError, RuleSnapshotNotFoundError) as exc:
            return HTTPStatus.NOT_FOUND, {"error": type(exc).__name__, "detail": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": type(exc).__name__, "detail": str(exc)}


def make_handler(router: SprayRankRouter) -> type[BaseHTTPRequestHandler]:
    """Bind a SprayRankRouter instance to a BaseHTTPRequestHandler subclass."""

    class SprayRankHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status: int, body: Dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status, data = router.dispatch("GET", self.path)
            self._send_json(status, data)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)})
                return
            status, data = router.dispatch("POST", self.path, parsed)
            self._send_json(status, data)

    return SprayRankHTTPHandler


def create_server(
    host: str = "0.0.0.0", port: int = 8000, coordinator: Optional[OrchardSprayCoordinator] = None,
) -> Tuple[ThreadingHTTPServer, OrchardSprayCoordinator]:
    """Create a ThreadingHTTPServer bound to host:port with initialized coordinator."""
    coord = coordinator or OrchardSprayCoordinator(db_path=":memory:")
    return ThreadingHTTPServer((host, port), make_handler(SprayRankRouter(coord))), coord
