"""Command-line entrypoint for demo, memory benchmark, fault-replay, zone screening, and HTTP server."""

import argparse
from dataclasses import asdict
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from orchard_spray_rank.parcel_plot_feed.contracts import ParcelObservation
from orchard_spray_rank.plot_revert_probe.service import PlotRevertProbeService

from .coordinator import OrchardSprayCoordinator
from .http_api import create_server


def _add_screen_parser(sub: argparse._SubParsersAction, name: str) -> argparse.ArgumentParser:
    """Register the zone screening command (``screen`` / ``zone-screen``)."""
    screen_p = sub.add_parser(
        name,
        help="Screen orchard zones for stale plots and coordinated wind drift; optionally commit retained plots",
    )
    screen_p.add_argument("--input", help="JSON file with observations, {\"observations\": [...]}, or {\"batches\": [[...]]}")
    screen_p.add_argument("--commit", action="store_true", help="Commit only the screened-retained parcels to the ledger")
    screen_p.add_argument("--output", help="Write the JSON screening report to this file as well as stdout")
    screen_p.add_argument("--db-path", default=":memory:", help="SQLite WAL path or :memory:")
    return screen_p


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for orchard_spray_rank."""
    parser = argparse.ArgumentParser(
        prog="orchard_spray_rank",
        description="Orchard variable-rate spray formulation ranking CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run deterministic parcel ranking, retraction, and rollback demo")
    demo_p.add_argument("--db-path", default=":memory:", help="SQLite WAL path or :memory:")

    bench_p = sub.add_parser("bench", help="Run tracemalloc streaming memory and throughput probe")
    bench_p.add_argument("--items", type=int, default=400, help="Number of synthetic parcel observations")
    bench_p.add_argument("--chunk-size", type=int, default=32, help="Streaming micro-batch size")

    zone_bench_p = sub.add_parser("zone-bench", help="Benchmark zone screening latency and traced peak memory against the streaming baseline")
    zone_bench_p.add_argument("--items", type=int, default=2000, help="Number of synthetic parcel observations")
    zone_bench_p.add_argument("--db-path", default=":memory:", help="SQLite WAL path or :memory:")

    sub.add_parser("fault-replay", help="Replay stale version, future window, lock conflict, and wind spikes")
    sub.add_parser("fuzz", help="Alias for fault-replay: adversarial fault replay suite")

    for screen_name in ("screen", "zone-screen", "screen-zones", "area-screen", "run"):
        _add_screen_parser(sub, screen_name)

    serve_p = sub.add_parser("serve", help="Start ThreadingHTTPServer API")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind address")
    serve_p.add_argument("--port", type=int, default=8000, help="Listen port")
    serve_p.add_argument(
        "--db-path",
        default=os.environ.get("ORCHARD_DB_PATH", ":memory:"),
        help="SQLite WAL database path",
    )
    return parser


def _load_screen_request(input_path: str) -> Dict[str, Any]:
    """Load a screening request JSON in list / observations / batches / zones shapes."""
    payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return {"observations": payload}
    if not isinstance(payload, dict):
        raise ValueError("screen input must be a JSON object or a list of observations")
    return payload


def _observations_from_raw(raw: Any) -> List[ParcelObservation]:
    if not isinstance(raw, list):
        raise ValueError("observations must be a list of parcel records")
    return [ParcelObservation.from_dict(item) for item in raw]


_OBSERVATION_KEYS = ("observations", "parcels", "records", "items")


def _extract_flat_observations(request: Dict[str, Any]) -> List[ParcelObservation]:
    """Extract observations from the common manifest shapes/key names."""
    for key in _OBSERVATION_KEYS:
        raw = request.get(key)
        if isinstance(raw, list) and raw:
            return _observations_from_raw(raw)
    zones = request.get("zones")
    if isinstance(zones, dict) and zones:
        raw_items = [
            item for zone_items in zones.values()
            if isinstance(zone_items, list) for item in zone_items
        ]
        if raw_items:
            return _observations_from_raw(raw_items)
    batches = request.get("batches")
    if isinstance(batches, list) and batches:
        raw_items = [item for batch in batches if isinstance(batch, list) for item in batch]
        if raw_items:
            return _observations_from_raw(raw_items)
    return []


def _run_screen_command(args: argparse.Namespace) -> int:
    """Execute the zone screening CLI: built-in acceptance scenario or file-driven request."""
    if not getattr(args, "input", None):
        coord = OrchardSprayCoordinator(db_path=args.db_path)
        try:
            report = coord.run_zone_screen_scenario()
            print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
            return 0 if report["all_passed"] else 1
        finally:
            coord.close()

    request = _load_screen_request(args.input)
    coord = OrchardSprayCoordinator(db_path=args.db_path)
    try:
        if args.commit:
            shard_id = str(request.get("shard_id", "zone-screen-cli"))
            idem_key = str(request.get("idempotency_key", "zone-screen-cli-key"))
            expected_rev = request.get("expected_lock_rev")
            lock_rev = coord.head_state().lock_rev if expected_rev is None else int(expected_rev)
            batches_raw = request.get("batches")
            if isinstance(batches_raw, list) and batches_raw:
                parts = [_observations_from_raw(batch) for batch in batches_raw]
                report = coord.commit_zone_screen_parts(
                    parts, shard_id=shard_id, idempotency_key=idem_key, expected_lock_rev=lock_rev,
                )
            else:
                observations = _extract_flat_observations(request)
                if not observations:
                    raise ValueError("screen input requires 'observations'/'parcels', 'zones', or non-empty 'batches'")
                report = coord.commit_zone_screen(
                    observations, shard_id=shard_id, idempotency_key=idem_key, expected_lock_rev=lock_rev,
                )
        else:
            observations = _extract_flat_observations(request)
            report = coord.screen_zone_report(observations).to_dict()

        encoded = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False)
        print(encoded)
        if getattr(args, "output", None):
            Path(args.output).write_text(encoded + "\n", encoding="utf-8")
        return 0
    finally:
        coord.close()


def run_cli(argv: Optional[List[str]] = None) -> int:
    """Execute CLI command and emit structured JSON output."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        coord = OrchardSprayCoordinator(db_path=args.db_path)
        try:
            report = coord.run_demo()
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0 if report["parity_all_passed"] else 1
        finally:
            coord.close()

    if args.command == "bench":
        probe = PlotRevertProbeService()
        report = probe.run_memory_bench(
            item_count=max(1, int(args.items)),
            chunk_size=max(1, int(args.chunk_size)),
        )
        print(json.dumps(asdict(report), indent=2, sort_keys=True))
        return 0 if report.linear_bounded else 1

    if args.command == "zone-bench":
        coord = OrchardSprayCoordinator(db_path=args.db_path)
        try:
            metrics = coord._zone_screen_perf_bench(item_count=max(1, int(args.items)))
            print(json.dumps(metrics, indent=2, sort_keys=True))
            return 0 if metrics["bounded"] else 1
        finally:
            coord.close()

    if args.command in ("fault-replay", "fuzz"):
        probe = PlotRevertProbeService()
        report = probe.run_fault_replay()
        print(json.dumps(asdict(report), indent=2, sort_keys=True))
        return 0 if report.all_passed else 1

    if args.command in ("screen", "zone-screen", "screen-zones", "area-screen", "run"):
        return _run_screen_command(args)

    if args.command == "serve":
        coord = OrchardSprayCoordinator(db_path=args.db_path)
        server, _ = create_server(host=args.host, port=int(args.port), coordinator=coord)
        try:
            print(
                json.dumps(
                    {
                        "status": "listening",
                        "host": args.host,
                        "port": server.server_address[1],
                        "db_path": args.db_path,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    parser.print_help()
    return 2


def main() -> None:
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
