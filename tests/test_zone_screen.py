"""Tests for the zone (片区) screening kernel, coordinator entry, split parity, and CLI/HTTP surface.

Covers the task acceptance criteria:

* expired (previous-rule-version) plots are rejected individually; the rest of
  the batch ranks normally and blocked plots never enter the WAL ledger;
* coordinated area-wide drift -> whole-zone block with evidence;
* a few extreme high-wind plots -> trim only those extremes while keeping the
  low-wind micro-climate;
* split batches, shuffled re-report, session staging, and split ledger shards
  all yield the same retained parcel set and ranking as the whole batch;
* screening latency / peak memory stay within generous production bounds.
"""

import io
import json
import random
import tempfile
import time
import tracemalloc
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from orchard_spray_rank.cli import run_cli
from orchard_spray_rank.coordinator import OrchardSprayCoordinator
from orchard_spray_rank.drift_nozzle_guard.contracts import (
    ZONE_DECISION_ACCEPT_ALL,
    ZONE_DECISION_BLOCK_ZONE,
    ZONE_DECISION_TRIM_EXTREMES,
    DriftGuardPolicy,
    ZoneScreenPolicy,
)
from orchard_spray_rank.drift_nozzle_guard.service import DriftNozzleGuardService, ZoneScreenSession
from orchard_spray_rank.http_api import SprayRankRouter
from orchard_spray_rank.parcel_plot_feed.contracts import ParcelObservation
from orchard_spray_rank.zone_screen import ZoneScreeningService

CUTOFF = 1765200000
FIDS = ["copper_hydroxide_wg", "spinosad_sc", "abamectin_ec", "potassium_phosphite_sl"]


def make_obs(
    pid: str,
    zone: str = "zone-north",
    wind: float = 2.5,
    *,
    version: str = "rule-v1",
    status: str = "active",
    epoch: int = CUTOFF - 100,
    fid: str = "spinosad_sc",
    efficacy: float = 0.8,
    area: float = 2.0,
    seq: int = 0,
    lai: float = 3.0,
) -> ParcelObservation:
    return ParcelObservation(
        parcel_id=pid, zone_id=zone, formulation_id=fid, forecast_epoch_s=epoch,
        rule_version=version, plot_status=status, canopy_lai=lai,
        leaf_wetness_pct=45.0, relative_humidity_pct=65.0, pest_pressure_idx=0.70,
        wind_speed_mps=wind, efficacy_feedback=efficacy, parcel_area_ha=area, observation_seq=seq,
    )


def calm_zone(zone_id: str, count: int = 18, seed: int = 1) -> list[ParcelObservation]:
    """A healthy low-wind micro-climate zone with deterministic gentle winds."""
    rng = random.Random(seed)
    return [
        make_obs(f"{zone_id}-calm-{i:02d}", zone_id, round(0.6 + rng.uniform(0.0, 2.8), 3), seq=i)
        for i in range(count)
    ]


class TestZoneScreenKernel(unittest.TestCase):
    """Pure deterministic screening decisions and evidence."""

    def setUp(self) -> None:
        self.guard = DriftNozzleGuardService()
        self.policy = DriftGuardPolicy(
            active_rule_version="rule-v1", active_generation_id=1, cutoff_epoch_s=CUTOFF,
        )
        self.zone_policy = ZoneScreenPolicy()

    def test_service_facade_alias_exists(self) -> None:
        service = ZoneScreeningService()
        self.assertIsInstance(service, DriftNozzleGuardService)
        report = service.screen_zones([make_obs("p1")], self.policy)
        self.assertEqual(report.zones[0].decision, ZONE_DECISION_ACCEPT_ALL)

    def test_all_calm_zone_accepted_with_evidence(self) -> None:
        obs = calm_zone("zone-calm", 12)
        report = self.guard.screen_zone(obs, self.policy, zone_policy=self.zone_policy)
        self.assertEqual(report.decision, ZONE_DECISION_ACCEPT_ALL)
        self.assertEqual(report.retained_count, 12)
        self.assertEqual(len(report.retained_parcel_ids), 12)
        self.assertEqual(report.trimmed_parcel_ids, ())
        self.assertEqual(report.blocked_parcel_ids, ())
        self.assertTrue(report.plan_digest)
        self.assertIn("basis", report.evidence)
        self.assertEqual(report.evidence["thresholds"]["wind_threshold_mps"], 6.5)
        # Every verdict is accounted for and marked retained.
        self.assertEqual(sum(1 for v in report.verdicts if v.retained), 12)

    def test_few_extremes_trimmed_but_low_wind_microclimate_kept(self) -> None:
        obs = calm_zone("zone-micro", 18, seed=7)
        obs.append(make_obs("zone-micro-gust-a", "zone-micro", 14.2, seq=50))
        obs.append(make_obs("zone-micro-gust-b", "zone-micro", 19.0, seq=51))
        report = self.guard.screen_zone(obs, self.policy, zone_policy=self.zone_policy)
        self.assertEqual(report.decision, ZONE_DECISION_TRIM_EXTREMES)
        self.assertEqual(report.rule_code, "isolated_extreme_trim")
        self.assertEqual(set(report.trimmed_parcel_ids), {"zone-micro-gust-a", "zone-micro-gust-b"})
        self.assertEqual(report.extreme_count, 2)
        self.assertEqual(report.exceedance_count, 2)
        self.assertEqual(report.retained_count, 18)
        calm_ids = {o.parcel_id for o in obs if o.parcel_id.startswith("zone-micro-calm")}
        self.assertEqual(set(report.retained_parcel_ids), calm_ids)
        # The low-wind plots (including the calmest ~0.6 m/s) all survive.
        self.assertIn("zone-micro-calm-00", report.retained_parcel_ids)
        # Trimmed verdicts carry the exact basis.
        gust_verdicts = [v for v in report.verdicts if not v.retained and v.disposition == "trimmed_extreme"]
        self.assertEqual({v.parcel_id for v in gust_verdicts}, {"zone-micro-gust-a", "zone-micro-gust-b"})
        self.assertTrue(all("extreme_wind" in v.reason for v in gust_verdicts))

    def test_coordinated_drift_blocks_whole_zone(self) -> None:
        winds = [7.4, 8.1, 9.3, 10.2, 11.6, 12.8, 13.4, 12.1, 10.9, 9.8, 8.6, 7.9]
        obs = [make_obs(f"front-{i:02d}", "zone-front", w, seq=100 + i) for i, w in enumerate(winds)]
        report = self.guard.screen_zone(obs, self.policy, zone_policy=self.zone_policy)
        self.assertEqual(report.decision, ZONE_DECISION_BLOCK_ZONE)
        self.assertEqual(report.rule_code, "coordinated_widespread_exceedance")
        self.assertTrue(report.coordinated_exceedance)
        self.assertEqual(report.retained_count, 0)
        self.assertEqual(len(report.blocked_parcel_ids), 12)
        self.assertEqual(set(report.blocked_parcel_ids), {f"front-{i:02d}" for i in range(12)})
        self.assertTrue(all(v.disposition == "blocked_zone" for v in report.verdicts if v.parcel_id.startswith("front-")))
        self.assertIn("coordinated area-wide wind drift", report.rationale)

    def test_single_gust_in_small_zone_still_trims_not_blocks(self) -> None:
        obs = [make_obs("small-calm-0", "zone-small", 1.2), make_obs("small-calm-1", "zone-small", 2.1),
               make_obs("small-gust", "zone-small", 16.0)]
        report = self.guard.screen_zone(obs, self.policy)
        self.assertEqual(report.decision, ZONE_DECISION_TRIM_EXTREMES)
        self.assertEqual(report.retained_parcel_ids, ("small-calm-0", "small-calm-1"))
        self.assertEqual(report.trimmed_parcel_ids, ("small-gust",))

    def test_stale_rule_plot_rejects_only_itself(self) -> None:
        obs = calm_zone("zone-version", 10)
        obs.append(make_obs("expired-v0", "zone-version", 2.2, version="rule-v0", seq=90))
        obs.append(make_obs("expired-v2", "zone-version", 2.4, version="rule-v2", seq=91))
        report = self.guard.screen_zone(obs, self.policy)
        self.assertEqual(report.stale_count, 2)
        self.assertEqual(report.decision, ZONE_DECISION_ACCEPT_ALL)
        self.assertEqual(report.retained_count, 10)
        stale_verdicts = [v for v in report.verdicts if v.disposition == "rejected_stale_version"]
        self.assertEqual({v.parcel_id for v in stale_verdicts}, {"expired-v0", "expired-v2"})
        self.assertTrue(all(v.reason.startswith("stale_rule_version:") for v in stale_verdicts))
        # Stale ids are neither retained nor trimmed/blocked by the wind rule.
        self.assertNotIn("expired-v0", report.retained_parcel_ids)

    def test_future_inactive_and_invalid_sensor_gates(self) -> None:
        obs = [
            make_obs("future-1", "zone-gates", 2.0, epoch=CUTOFF + 500),
            make_obs("fallow-1", "zone-gates", 12.0, status="fallow"),
            make_obs("buffer-1", "zone-gates", 3.0, status="buffer_zone"),
            make_obs("bad-wind", "zone-gates", -999.0),
            make_obs("nan-wind", "zone-gates", float("nan")),
            make_obs("ok-1", "zone-gates", 2.0),
        ]
        report = self.guard.screen_zone(obs, self.policy)
        self.assertEqual(report.future_count, 1)
        self.assertEqual(report.inactive_count, 2)
        self.assertEqual(report.invalid_count, 2)
        self.assertEqual(report.candidate_count, 1)
        self.assertEqual(report.retained_parcel_ids, ("ok-1",))

    def test_shuffle_is_order_independent(self) -> None:
        obs = calm_zone("zone-order", 16, seed=11)
        obs += [make_obs("order-gust-1", "zone-order", 14.0, seq=80),
                make_obs("order-gust-2", "zone-order", 17.0, seq=81),
                make_obs("order-stale", "zone-order", 2.0, version="rule-v0", seq=82)]
        base = self.guard.screen_zone(obs, self.policy)
        rng = random.Random(999)
        digests, retained_sets = set(), set()
        for _ in range(5):
            shuffled = list(obs)
            rng.shuffle(shuffled)
            report = self.guard.screen_zone(shuffled, self.policy)
            self.assertEqual(report.decision, base.decision)
            self.assertEqual(report.retained_parcel_ids, base.retained_parcel_ids)
            self.assertEqual(report.trimmed_parcel_ids, base.trimmed_parcel_ids)
            self.assertEqual(report.plan_digest, base.plan_digest)
            digests.add(report.plan_digest)
            retained_sets.add(tuple(report.retained_parcel_ids))
        self.assertEqual(len(digests), 1)
        self.assertEqual(len(retained_sets), 1)

    def test_screen_zones_groups_and_partition_union_equivalence(self) -> None:
        north = calm_zone("zone-north", 10, seed=2)
        south_winds = [8.0, 9.0, 10.0, 11.0, 12.0, 8.5]
        south = [make_obs(f"south-{i}", "zone-south", w, seq=i) for i, w in enumerate(south_winds)]
        all_obs = north + south
        whole = self.guard.screen_zones(all_obs, self.policy)
        self.assertEqual({z.zone_id for z in whole.zones}, {"zone-north", "zone-south"})
        self.assertEqual(whole.blocked_zone_ids, ("zone-south",))
        self.assertEqual(whole.decision_counts, {"accept_all": 1, "block_zone": 1})

        parts = [all_obs[i:i + 7] for i in range(0, len(all_obs), 7)]
        via_parts = self.guard.screen_zone_parts(parts, self.policy)
        self.assertEqual(via_parts.plan_digest, whole.plan_digest)
        self.assertEqual(via_parts.retained_parcel_ids, whole.retained_parcel_ids)
        self.assertEqual([z.decision for z in via_parts.zones], [z.decision for z in whole.zones])

    def test_session_stages_shuffled_chunks_and_dedupes_reports(self) -> None:
        obs = calm_zone("zone-session", 12, seed=5) + [make_obs("session-gust", "zone-session", 15.5, seq=40)]
        session = ZoneScreenSession(service=self.guard, policy=self.policy)
        rng = random.Random(3)
        chunks = [obs[i:i + 4] for i in range(0, len(obs), 4)]
        rng.shuffle(chunks)
        for chunk in chunks:
            self.assertEqual(session.add(chunk), len(chunk))
        # Re-reporting the same chunks must not double-count canonical records.
        for chunk in chunks:
            self.assertEqual(session.add(chunk), 0)
        self.assertEqual(len(session), len(obs))
        finalized = session.finalize()
        whole = self.guard.screen_zones(obs, self.policy)
        self.assertEqual(finalized.plan_digest, whole.plan_digest)
        self.assertEqual(finalized.retained_parcel_ids, whole.retained_parcel_ids)
        self.assertEqual(finalized.zones[0].decision, ZONE_DECISION_TRIM_EXTREMES)

    def test_custom_policy_thresholds_change_decision(self) -> None:
        obs = [make_obs("b1", "zone-t", 7.0), make_obs("b2", "zone-t", 7.2),
               make_obs("b3", "zone-t", 7.4), make_obs("c1", "zone-t", 2.0)]
        strict = ZoneScreenPolicy(coordinated_exceed_ratio=0.5, coordinated_min_exceed=3)
        report = self.guard.screen_zone(obs, self.policy, zone_policy=strict)
        self.assertEqual(report.decision, ZONE_DECISION_BLOCK_ZONE)
        loose = ZoneScreenPolicy(coordinated_exceed_ratio=0.9, coordinated_min_exceed=5)
        report2 = self.guard.screen_zone(obs, self.policy, zone_policy=loose)
        self.assertEqual(report2.decision, ZONE_DECISION_ACCEPT_ALL)


class TestCoordinatorZoneCommit(unittest.TestCase):
    """End-to-end coordinator + WAL ledger behavior."""

    def setUp(self) -> None:
        self.coord = OrchardSprayCoordinator(db_path=":memory:")
        self.router = SprayRankRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def _trim_fixture(self, zone: str = "zone-orchard-a") -> list[ParcelObservation]:
        obs = calm_zone(zone, 16, seed=7)
        obs += [
            make_obs(f"{zone}-gust-01", zone, 14.2, seq=20, fid=FIDS[1], efficacy=0.99, area=4.0),
            make_obs(f"{zone}-gust-02", zone, 18.7, seq=21, fid=FIDS[1], efficacy=0.99, area=4.0),
            make_obs(f"{zone}-stale", zone, 2.2, version="rule-v0", seq=30),
            make_obs(f"{zone}-future", zone, 2.0, epoch=CUTOFF + 120, seq=31),
            make_obs(f"{zone}-fallow", zone, 12.0, status="fallow", seq=32),
        ]
        return obs

    def test_commit_zone_screen_rejects_stale_self_and_keeps_rest_ranking(self) -> None:
        obs = self._trim_fixture()
        result = self.coord.commit_zone_screen(obs, "zone-commit", "zone-commit-key", 1)
        self.assertEqual(result["entry"], "zone_screen")
        self.assertEqual(result["decision_counts"], {ZONE_DECISION_TRIM_EXTREMES: 1})
        self.assertEqual(result["retained_count"], 16)
        self.assertIn(f"{ 'zone-orchard-a'}-stale", result["quarantined_parcel_ids"])
        # Exactly one ledger shard (single zone -> caller ids preserved).
        shards = self.coord.wal.list_shard_journal(status="COMMITTED")
        self.assertEqual([s["shard_id"] for s in shards], ["zone-commit"])
        receipt_digest = self.coord.wal.get_active_checkpoint().aggregate_digest
        self.assertEqual(receipt_digest.active_count, 16)
        # Evidence is persisted in the audit trail.
        events = self.coord.wal.list_audit_events(limit=20)
        blob = json.dumps(events, ensure_ascii=False)
        self.assertIn("ZONE_SCREEN_TRIM", blob)
        self.assertIn("zone-orchard-a-stale", blob)
        # Returned rankings equal a direct commit of exactly the retained set.
        plan = self.coord.screen_zone_report(obs).zones[0]
        other = OrchardSprayCoordinator(db_path=":memory:")
        try:
            direct = other.commit_parcels(list(plan.retained_observations), "direct", "direct-key", 1)
            self.assertEqual(
                [r["formulation_id"] for r in result["rankings"]],
                [r["formulation_id"] for r in direct["rankings"]],
            )
            for got, want in zip(result["rankings"], direct["rankings"]):
                self.assertAlmostEqual(got["final_score"], want["final_score"], places=12)
        finally:
            other.close()

    def test_blocked_zone_creates_no_shard_but_other_zones_commit(self) -> None:
        trim_zone = self._trim_fixture("zone-trim")
        drift_winds = [7.4, 8.1, 9.3, 10.2, 11.6, 12.8, 13.4, 12.1]
        block_zone = [make_obs(f"block-{i}", "zone-block", w, seq=100 + i) for i, w in enumerate(drift_winds)]
        result = self.coord.commit_zone_screen(
            trim_zone + block_zone, "multi", "multi-key", 1,
        )
        self.assertEqual(result["decision_counts"], {ZONE_DECISION_TRIM_EXTREMES: 1, ZONE_DECISION_BLOCK_ZONE: 1})
        self.assertEqual(result["blocked_zone_ids"], ["zone-block"])
        shard_ids = {s["shard_id"] for s in self.coord.wal.list_shard_journal(status="COMMITTED")}
        self.assertEqual(shard_ids, {"multi:zone-trim"})
        # Lock advanced exactly once (only the committable zone group).
        self.assertEqual(self.coord.head_state().lock_rev, 2)
        events = [e["event_type"] for e in self.coord.wal.list_audit_events(limit=20)]
        self.assertIn("ZONE_SCREEN_BLOCK", events)
        self.assertIn("ZONE_SCREEN_TRIM", events)

    def test_screening_actually_removes_high_wind_skew(self) -> None:
        """The few extreme high-wind plots must no longer dominate the board."""
        obs = [make_obs(f"calm-{i}", "zone-skew", 1.5 + i * 0.15, fid=FIDS[0],
                        efficacy=0.45, area=1.0, seq=i) for i in range(10)]
        obs += [make_obs(f"gust-{i}", "zone-skew", 15.0 + i, fid=FIDS[1],
                         efficacy=0.99, area=4.0, seq=50 + i) for i in range(3)]
        unfiltered = self.coord.commit_parcels(obs, "unfiltered", "unfiltered-key", 1)
        self.assertEqual(unfiltered["rankings"][0]["formulation_id"], FIDS[1])

        screened_coord = OrchardSprayCoordinator(db_path=":memory:")
        try:
            screened = screened_coord.commit_zone_screen(obs, "screened", "screened-key", 1)
            self.assertEqual(screened["rankings"][0]["formulation_id"], FIDS[0])
            self.assertEqual(
                next(r for r in screened["rankings"] if r["formulation_id"] == FIDS[1])["rank"], 4,
            )
        finally:
            screened_coord.close()

    def test_split_parts_and_shuffled_report_match_whole(self) -> None:
        obs = self._trim_fixture("zone-parity")
        whole = self.coord.commit_zone_screen(obs, "whole", "whole-key", 1)
        ref_ids = whole["retained_parcel_ids"]
        ref_order = [r["formulation_id"] for r in whole["rankings"]]
        ref_scores = [r["final_score"] for r in whole["rankings"]]

        split_coord = OrchardSprayCoordinator(db_path=":memory:")
        shuf_coord = OrchardSprayCoordinator(db_path=":memory:")
        manual_coord = OrchardSprayCoordinator(db_path=":memory:")
        session_coord = OrchardSprayCoordinator(db_path=":memory:")
        try:
            parts = [obs[i:i + 5] for i in range(0, len(obs), 5)]
            split = split_coord.commit_zone_screen_parts(parts, "split", "split-key", 1)
            self.assertEqual(split["retained_parcel_ids"], ref_ids)
            self.assertEqual([r["formulation_id"] for r in split["rankings"]], ref_order)
            for a, b in zip(split["rankings"], whole["rankings"]):
                self.assertAlmostEqual(a["final_score"], b["final_score"], places=12)
            self.assertEqual(split["plan_digest"], whole["plan_digest"])
            # Each non-empty retained part became its own ledger shard with
            # chained lock revs; the final all-masked chunk creates no shard.
            committed_groups = [g for g in split["commit_groups"] if g.get("committed")]
            self.assertEqual(len(committed_groups), len(split_coord.wal.list_shard_journal(status="COMMITTED")))
            self.assertGreaterEqual(len(committed_groups), 3)

            shuffled = list(obs)
            random.Random(20261209).shuffle(shuffled)
            shuf = shuf_coord.commit_zone_screen(shuffled, "shuf", "shuf-key", 1)
            self.assertEqual(shuf["retained_parcel_ids"], ref_ids)
            self.assertEqual([r["formulation_id"] for r in shuf["rankings"]], ref_order)
            for a, b in zip(shuf["rankings"], whole["rankings"]):
                self.assertAlmostEqual(a["final_score"], b["final_score"], places=12)

            # Whole plan retained set committed as arbitrary ledger shards.
            plan = self.coord.screen_zone_report(obs).zone("zone-parity")
            retained = list(plan.retained_observations)
            rev = 1
            for idx in range(0, len(retained), 4):
                receipt = manual_coord.commit_parcels(
                    retained[idx:idx + 4], f"manual-{idx // 4}", f"manual-key-{idx // 4}", rev,
                    strict_version=False, strict_future=False,
                )
                rev = receipt["lock_rev"]
            manual_rank = manual_coord.current_rankings()["rankings"]
            self.assertEqual([r["formulation_id"] for r in manual_rank], ref_order)
            for got, want in zip((r["final_score"] for r in manual_rank), ref_scores):
                self.assertAlmostEqual(got, want, places=12)

            # Stateful session with shuffled chunks finalized once.
            sid = session_coord.open_zone_screen_session("parity-session")
            rng = random.Random(77)
            session_parts = [list(p) for p in parts]
            rng.shuffle(session_parts)
            for part in session_parts:
                rng.shuffle(part)
                session_coord.stage_zone_screen(sid, part)
            sess = session_coord.finalize_zone_screen_session(
                sid, shard_id="session", idempotency_key="session-key", expected_lock_rev=1,
            )
            self.assertEqual(sess["retained_parcel_ids"], ref_ids)
            self.assertEqual([r["formulation_id"] for r in sess["rankings"]], ref_order)
        finally:
            for coord in (split_coord, shuf_coord, manual_coord, session_coord):
                coord.close()

    def test_idempotent_zone_commit_rerun_dedupes(self) -> None:
        obs = calm_zone("zone-idem", 6)
        first = self.coord.commit_zone_screen(obs, "idem-zone", "idem-zone-key", 1)
        self.assertFalse(first["commit_groups"][0].get("deduplicated", False))
        head_rev = self.coord.head_state().lock_rev
        second = self.coord.commit_zone_screen(obs, "idem-zone", "idem-zone-key", head_rev)
        self.assertTrue(second["commit_groups"][0]["deduplicated"])
        self.assertEqual(self.coord.head_state().lock_rev, head_rev)
        self.assertEqual(len(self.coord.wal.list_shard_journal(status="COMMITTED")), 1)

    def test_legacy_strict_commit_still_fails_on_stale(self) -> None:
        """The pre-existing strict entry contract is preserved (HTTP 422)."""
        from orchard_spray_rank.drift_nozzle_guard.contracts import StaleRuleVersionError
        with self.assertRaises(StaleRuleVersionError):
            self.coord.commit_parcels(
                [make_obs("legacy-stale", version="rule-v0")], "legacy", "legacy-key", 1,
            )


class TestZoneScreenHttpAndCli(unittest.TestCase):
    """Entry-point surface: HTTP router and CLI commands."""

    def setUp(self) -> None:
        self.coord = OrchardSprayCoordinator(db_path=":memory:")
        self.router = SprayRankRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def _payload(self) -> dict:
        north = [
            {
                "parcel_id": f"http-calm-{i}", "zone_id": "zone-http-north",
                "formulation_id": FIDS[i % 4], "forecast_epoch_s": CUTOFF - 100,
                "rule_version": "rule-v1", "plot_status": "active", "canopy_lai": 3.0,
                "leaf_wetness_pct": 45.0, "relative_humidity_pct": 65.0, "pest_pressure_idx": 0.7,
                "wind_speed_mps": 1.0 + 0.3 * i, "efficacy_feedback": 0.8, "parcel_area_ha": 2.0,
                "observation_seq": i,
            }
            for i in range(8)
        ]
        north.append({
            "parcel_id": "http-gust", "zone_id": "zone-http-north", "formulation_id": FIDS[1],
            "forecast_epoch_s": CUTOFF - 100, "rule_version": "rule-v1", "plot_status": "active",
            "canopy_lai": 3.0, "leaf_wetness_pct": 45.0, "relative_humidity_pct": 65.0,
            "pest_pressure_idx": 0.7, "wind_speed_mps": 15.0, "efficacy_feedback": 0.9,
            "parcel_area_ha": 3.0, "observation_seq": 50,
        })
        north.append({
            "parcel_id": "http-stale", "zone_id": "zone-http-north", "formulation_id": FIDS[0],
            "forecast_epoch_s": CUTOFF - 100, "rule_version": "rule-v0", "plot_status": "active",
            "canopy_lai": 3.0, "leaf_wetness_pct": 45.0, "relative_humidity_pct": 65.0,
            "pest_pressure_idx": 0.7, "wind_speed_mps": 2.0, "efficacy_feedback": 0.8,
            "parcel_area_ha": 2.0, "observation_seq": 51,
        })
        front = [
            {
                "parcel_id": f"http-front-{i}", "zone_id": "zone-http-front",
                "formulation_id": FIDS[0], "forecast_epoch_s": CUTOFF - 100,
                "rule_version": "rule-v1", "plot_status": "active", "canopy_lai": 3.0,
                "leaf_wetness_pct": 45.0, "relative_humidity_pct": 65.0, "pest_pressure_idx": 0.7,
                "wind_speed_mps": 8.0 + 0.9 * i, "efficacy_feedback": 0.8, "parcel_area_ha": 2.0,
                "observation_seq": 100 + i,
            }
            for i in range(8)
        ]
        return {"observations": north + front}

    def test_routes_listing_includes_zone_endpoints(self) -> None:
        status, body = self.router.dispatch("GET", "/routes")
        self.assertEqual(status, 200)
        paths = {route["path"] for route in body["routes"]}
        self.assertIn("/api/v1/zones/screen", paths)
        self.assertIn("/api/v1/zones/commit-screen", paths)

    def test_http_screen_only(self) -> None:
        status, body = self.router.dispatch("POST", "/api/v1/zones/screen", self._payload())
        self.assertEqual(status, 200)
        zmap = {z["zone_id"]: z for z in body["zones"]}
        self.assertEqual(zmap["zone-http-north"]["decision"], ZONE_DECISION_TRIM_EXTREMES)
        self.assertEqual(zmap["zone-http-north"]["retained_count"], 8)
        self.assertEqual(zmap["zone-http-north"]["stale_count"], 1)
        self.assertEqual(zmap["zone-http-front"]["decision"], ZONE_DECISION_BLOCK_ZONE)
        # Screen-only must not mutate the ledger.
        self.assertEqual(self.coord.head_state().committed_shard_count, 0)

    def test_http_commit_screen_and_flagged_legacy_route(self) -> None:
        payload = self._payload()
        status, body = self.router.dispatch(
            "POST", "/api/v1/zones/commit-screen", {"idempotency_key": "http-zone-k", **payload},
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["decision_counts"][ZONE_DECISION_TRIM_EXTREMES], 1)
        self.assertEqual(body["decision_counts"][ZONE_DECISION_BLOCK_ZONE], 1)
        self.assertEqual(body["lock_rev"], 2)
        self.assertEqual(self.coord.head_state().committed_shard_count, 1)

        # The existing commit route gains an opt-in zone_screen flag while the
        # default strict behaviour (tested elsewhere) stays 422.
        coord2 = OrchardSprayCoordinator(db_path=":memory:")
        try:
            router2 = SprayRankRouter(coord2)
            raw = self._payload()["observations"]
            flagged = {
                "shard_id": "flagged", "idempotency_key": "flag-k", "expected_lock_rev": 1,
                "zone_screen": True,
                "observations": [raw[0], raw[8], raw[9]],  # calm + extreme gust + stale
            }
            status, body = router2.dispatch("POST", "/api/v1/rank/commit", flagged)
            self.assertEqual(status, 200, body)
            zone = body["zones"][0]
            self.assertEqual(zone["decision"], ZONE_DECISION_TRIM_EXTREMES)
            self.assertEqual(zone["retained_parcel_ids"], ["http-calm-0"])
            self.assertEqual(zone["trimmed_parcel_ids"], ["http-gust"])
            self.assertEqual(zone["stale_count"], 1)
        finally:
            coord2.close()

    def test_cli_screen_scenario_passes(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["screen"])
        self.assertEqual(rc, 0, buf.getvalue()[:2000])
        report = json.loads(buf.getvalue())
        self.assertTrue(report["all_passed"])
        self.assertTrue(report["parity"]["all_passed"])
        self.assertEqual(report["decisions"]["zone-drift-front"], ZONE_DECISION_BLOCK_ZONE)
        self.assertEqual(report["decisions"]["zone-orchard-a"], ZONE_DECISION_TRIM_EXTREMES)
        self.assertTrue(report["performance"]["bounded"])

    def test_cli_zone_screen_alias(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["zone-screen"])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(buf.getvalue())["all_passed"])

    def test_cli_screen_input_split_batches_commit_and_rerun_dedupes(self) -> None:
        payload = self._payload()
        north = payload["observations"][:10]
        front = payload["observations"][10:]
        with tempfile.TemporaryDirectory() as tmp:
            request_path = Path(tmp) / "request.json"
            db_path = Path(tmp) / "ledger.sqlite3"
            request = {
                "shard_id": "cli-zone", "idempotency_key": "cli-zone-key",
                "batches": [north[:5], north[5:], front[:4], front[4:]],
            }
            request_path.write_text(json.dumps(request), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = run_cli(["screen", "--input", str(request_path), "--commit",
                              "--db-path", str(db_path)])
            self.assertEqual(rc, 0, buf.getvalue()[:2000])
            report = json.loads(buf.getvalue())
            self.assertEqual(report["decision_counts"][ZONE_DECISION_BLOCK_ZONE], 1)
            self.assertEqual(report["decision_counts"][ZONE_DECISION_TRIM_EXTREMES], 1)
            # North has 8 calm retained (+ gust trimmed + stale rejected);
            # front (8 coordinated high-wind) creates no commit group rows.
            committed_active = sum(
                g.get("active_count", 0) for g in report["commit_groups"] if g.get("committed")
            )
            self.assertEqual(committed_active, 8)

            # Re-run against the same file DB dedupes every part shard.
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = run_cli(["screen", "--input", str(request_path), "--commit",
                               "--db-path", str(db_path)])
            self.assertEqual(rc2, 0)
            rerun = json.loads(buf2.getvalue())
            self.assertTrue(all(g.get("deduplicated") for g in rerun["commit_groups"] if g.get("committed")))


class TestZoneScreenPerformance(unittest.TestCase):
    """Screening time and peak memory stay within production-safe bounds."""

    def test_screen_2000_items_is_fast_and_bounded(self) -> None:
        coord = OrchardSprayCoordinator(db_path=":memory:")
        try:
            metrics = coord._zone_screen_perf_bench(item_count=2000)
            self.assertTrue(metrics["bounded"], metrics)
            self.assertLess(metrics["screen_elapsed_ms"], 3000.0, metrics)
            self.assertLess(metrics["screen_peak_traced_bytes"], 8 * 1024 * 1024, metrics)
            self.assertGreater(metrics["screen_items_per_sec"], 1000.0, metrics)
        finally:
            coord.close()

    def test_kernel_tracemalloc_peak_is_linear_small(self) -> None:
        guard = DriftNozzleGuardService()
        policy = DriftGuardPolicy()
        rng = random.Random(42)
        workload = [
            make_obs(f"perf-{i}", f"zone-perf-{i % 4}", round(1.0 + rng.uniform(0, 5.5), 3), seq=i)
            for i in range(3000)
        ]
        was = tracemalloc.is_tracing()
        if not was:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t0 = time.perf_counter()
        report = guard.screen_zones(workload, policy)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        if not was:
            tracemalloc.stop()
        self.assertEqual(len(report.zones), 4)
        self.assertLess(elapsed_ms, 2000.0)
        # Roughly a few hundred bytes per parcel at most for verdicts.
        self.assertLess(peak, 3000 * 1024)


if __name__ == "__main__":
    unittest.main()
