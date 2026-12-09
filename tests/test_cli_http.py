"""Unit and smoke tests for CLI commands, Coordinator, and ThreadingHTTPServer API."""

from contextlib import redirect_stdout
import io
import json
import threading
import unittest
import urllib.request

from orchard_spray_rank.cli import run_cli
from orchard_spray_rank.coordinator import OrchardSprayCoordinator
from orchard_spray_rank.http_api import SprayRankRouter, create_server


def _sample_obs_payload(parcel_id: str = "p-http-1", rule_version: str = "rule-v1") -> dict:
    return {
        "parcel_id": parcel_id,
        "zone_id": "zone-north",
        "formulation_id": "copper_hydroxide_wg",
        "forecast_epoch_s": 1765199000,
        "rule_version": rule_version,
        "plot_status": "active",
        "canopy_lai": 3.3,
        "leaf_wetness_pct": 44.0,
        "relative_humidity_pct": 66.0,
        "pest_pressure_idx": 0.78,
        "wind_speed_mps": 2.4,
        "efficacy_feedback": 0.87,
        "parcel_area_ha": 2.5,
        "observation_seq": 1,
    }


class TestCliHttp(unittest.TestCase):
    """Verifies CLI entrypoints, HTTP router dispatch, error codes, and ephemeral HTTP smoke."""

    def setUp(self) -> None:
        self.coord = OrchardSprayCoordinator(db_path=":memory:")
        self.router = SprayRankRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def test_healthz_routes_and_not_found(self) -> None:
        st_h, body_h = self.router.dispatch("GET", "/healthz")
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["status"], "ok")

        st_r, body_r = self.router.dispatch("GET", "/routes")
        self.assertEqual(st_r, 200)
        self.assertGreaterEqual(len(body_r["routes"]), 5)

        st_404, body_404 = self.router.dispatch("GET", "/unknown/endpoint")
        self.assertEqual(st_404, 404)
        self.assertEqual(body_404["error"], "route_not_found")

    def test_http_commit_retract_and_conflict_status_codes(self) -> None:
        st_c, body_c = self.router.dispatch(
            "POST",
            "/api/v1/rank/commit",
            {
                "shard_id": "zone-north",
                "idempotency_key": "http-k1",
                "expected_lock_rev": 1,
                "observations": [_sample_obs_payload("p-1")],
            },
        )
        self.assertEqual(st_c, 200)
        self.assertEqual(body_c["lock_rev"], 2)

        st_conflict, _ = self.router.dispatch(
            "POST",
            "/api/v1/rank/commit",
            {
                "shard_id": "zone-south",
                "idempotency_key": "http-k2",
                "expected_lock_rev": 1,
                "observations": [_sample_obs_payload("p-2")],
            },
        )
        self.assertEqual(st_conflict, 409)

        st_ret, body_ret = self.router.dispatch(
            "POST",
            "/api/v1/rank/retract",
            {"shard_id": "zone-north", "expected_lock_rev": 2},
        )
        self.assertEqual(st_ret, 200)
        self.assertEqual(body_ret["lock_rev"], 3)

    def test_http_stale_version_and_rollback_endpoints(self) -> None:
        st_stale, _ = self.router.dispatch(
            "POST",
            "/api/v1/rank/commit",
            {
                "shard_id": "zone-stale",
                "idempotency_key": "http-stale",
                "expected_lock_rev": 1,
                "observations": [_sample_obs_payload("p-s", rule_version="rule-v0")],
            },
        )
        self.assertEqual(st_stale, 422)

        self.coord.promote_rule_version("rule-v2", expected_lock_rev=1)
        st_rb, body_rb = self.router.dispatch(
            "POST",
            "/api/v1/rules/rollback",
            {"target_rule_version": "rule-v1", "expected_lock_rev": 2},
        )
        self.assertEqual(st_rb, 200)
        self.assertEqual(body_rb["target_rule_version"], "rule-v1")

        st_scores, body_scores = self.router.dispatch("GET", "/api/v1/rank/scores")
        self.assertEqual(st_scores, 200)
        self.assertEqual(body_scores["active_rule_version"], "rule-v1")

    def test_cli_demo_command(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["parity_all_passed"])
        self.assertTrue(data["retracted_matches_north_only"])
        self.assertTrue(data["rollback_restored_v1_weights"])

    def test_cli_bench_and_fault_replay_commands(self) -> None:
        buf_b = io.StringIO()
        with redirect_stdout(buf_b):
            rc_b = run_cli(["bench", "--items", "96", "--chunk-size", "16"])
        self.assertEqual(rc_b, 0)
        bench_data = json.loads(buf_b.getvalue())
        self.assertTrue(bench_data["linear_bounded"])

        buf_f = io.StringIO()
        with redirect_stdout(buf_f):
            rc_f = run_cli(["fault-replay"])
        self.assertEqual(rc_f, 0)
        fault_data = json.loads(buf_f.getvalue())
        self.assertTrue(fault_data["all_passed"])

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server, srv_coord = create_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            srv_coord.close()
            thread.join(timeout=2)
