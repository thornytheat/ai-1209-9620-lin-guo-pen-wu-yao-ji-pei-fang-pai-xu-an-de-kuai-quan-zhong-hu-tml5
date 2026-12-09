"""Command-line entrypoint for demo, memory benchmark, fault-replay, and HTTP server."""

import argparse
from dataclasses import asdict
import json
import os
import sys
from typing import List, Optional

from orchard_spray_rank.plot_revert_probe.service import PlotRevertProbeService

from .coordinator import OrchardSprayCoordinator
from .http_api import create_server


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

    sub.add_parser("fault-replay", help="Replay stale version, future window, lock conflict, and wind spikes")

    serve_p = sub.add_parser("serve", help="Start ThreadingHTTPServer API")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind address")
    serve_p.add_argument("--port", type=int, default=8000, help="Listen port")
    serve_p.add_argument(
        "--db-path",
        default=os.environ.get("ORCHARD_DB_PATH", ":memory:"),
        help="SQLite WAL database path",
    )
    return parser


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

    if args.command == "fault-replay":
        probe = PlotRevertProbeService()
        report = probe.run_fault_replay()
        print(json.dumps(asdict(report), indent=2, sort_keys=True))
        return 0 if report.all_passed else 1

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
