"""SQLite WAL rule checkpoint ledger with optimistic locking, retraction, and rollback."""

import hashlib
import json
import sqlite3
import time
from typing import Dict, List, Optional, Tuple

from orchard_spray_rank.drift_nozzle_guard.contracts import StaleRuleVersionError
from orchard_spray_rank.foliar_dose_reduce.contracts import ParcelShardDigest
from orchard_spray_rank.foliar_dose_reduce.service import FoliarDoseReduceService
from orchard_spray_rank.spray_weight_step.contracts import FormulationWeights, OptimizerPolicy
from orchard_spray_rank.spray_weight_step.service import SprayWeightStepService

from .contracts import (
    CommitReceipt,
    IdempotencyPayloadMismatchError,
    LedgerHeadState,
    OptimisticLockConflictError,
    RetractionReceipt,
    RollbackReceipt,
    RuleSnapshotNotFoundError,
    RuleVersionCheckpoint,
    ShardNotFoundError,
)


class AgronomyWalCkptService:
    """Manages versioned formulation checkpoints and shard commits in SQLite WAL."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        mode_row = self._conn.execute("PRAGMA journal_mode=WAL;").fetchone()
        self._journal_mode = str(mode_row[0]).lower() if mode_row else "unknown"
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS ledger_meta (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                active_rule_version TEXT NOT NULL,
                generation_id INTEGER NOT NULL,
                lock_rev INTEGER NOT NULL,
                updated_epoch_s INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS rule_checkpoints (
                checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
                rule_version TEXT NOT NULL,
                generation_id INTEGER NOT NULL,
                lock_rev INTEGER NOT NULL,
                parent_rule_version TEXT NOT NULL,
                baseline_weights_json TEXT NOT NULL,
                current_weights_json TEXT NOT NULL,
                digest_json TEXT NOT NULL,
                created_epoch_s INTEGER NOT NULL,
                UNIQUE(rule_version, generation_id)
            );
            CREATE TABLE IF NOT EXISTS shard_journal (
                shard_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                payload_hash TEXT NOT NULL,
                rule_version TEXT NOT NULL,
                generation_id INTEGER NOT NULL,
                status TEXT NOT NULL,
                digest_json TEXT NOT NULL,
                weights_after_json TEXT NOT NULL,
                lock_rev INTEGER NOT NULL,
                committed_epoch_s INTEGER NOT NULL,
                PRIMARY KEY (shard_id, rule_version, generation_id)
            );
            CREATE TABLE IF NOT EXISTS audit_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                target_id TEXT NOT NULL,
                detail TEXT NOT NULL,
                lock_rev INTEGER NOT NULL,
                generation_id INTEGER NOT NULL,
                created_epoch_s INTEGER NOT NULL
            );
            """
        )

    def close(self) -> None:
        """Close underlying SQLite connection."""
        self._conn.close()

    @staticmethod
    def _payload_hash(shard_digest: ParcelShardDigest) -> str:
        encoded = json.dumps(shard_digest.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @staticmethod
    def _rebind_digest(digest: ParcelShardDigest, rule_version: str, generation_id: int) -> ParcelShardDigest:
        return ParcelShardDigest(
            shard_id=digest.shard_id, rule_version=rule_version, generation_id=generation_id,
            active_count=digest.active_count, total_area_ha=digest.total_area_ha,
            global_feature_acc=digest.global_feature_acc, formulation_acc=digest.formulation_acc,
            canonical_checksum=digest.canonical_checksum,
        )

    def _insert_checkpoint(
        self, rule_version: str, generation_id: int, lock_rev: int, parent_ver: str,
        baseline_w: FormulationWeights, current_w: FormulationWeights,
        digest: ParcelShardDigest, epoch_s: int,
    ) -> None:
        self._conn.execute(
            """INSERT INTO rule_checkpoints (
                rule_version, generation_id, lock_rev, parent_rule_version,
                baseline_weights_json, current_weights_json, digest_json, created_epoch_s
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                rule_version, generation_id, lock_rev, parent_ver,
                json.dumps(baseline_w.to_dict(), sort_keys=True),
                json.dumps(current_w.to_dict(), sort_keys=True),
                json.dumps(digest.to_dict(), sort_keys=True),
                epoch_s,
            ),
        )

    def _log_event(self, event_type: str, target_id: str, detail: str, lock_rev: int, gen_id: int, ts: int) -> None:
        self._conn.execute(
            "INSERT INTO audit_events (event_type, target_id, detail, lock_rev, generation_id, created_epoch_s) VALUES (?, ?, ?, ?, ?, ?)",
            (event_type, target_id, detail, lock_rev, gen_id, ts),
        )

    def record_audit_event(
        self,
        event_type: str,
        target_id: str,
        detail: Dict[str, object],
        epoch_s: Optional[int] = None,
    ) -> Dict[str, object]:
        """Persist a screening/operational evidence event without touching shard state.

        Screening decisions (whole-zone blocks, extreme trims, individual stale
        rejections) are recorded here so the basis is auditable in the ledger,
        while blocked parcels never create ``shard_journal`` rows.
        """
        head = self.get_head_state()
        ts = int(epoch_s if epoch_s is not None else head.updated_epoch_s or time.time())
        detail_json = json.dumps(detail, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        self._conn.execute(
            "INSERT INTO audit_events (event_type, target_id, detail, lock_rev, generation_id, created_epoch_s) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (event_type, target_id, detail_json, head.lock_rev, head.generation_id, ts),
        )
        row = self._conn.execute("SELECT last_insert_rowid() AS event_id").fetchone()
        return {
            "event_id": int(row["event_id"]), "event_type": event_type, "target_id": target_id,
            "lock_rev": head.lock_rev, "generation_id": head.generation_id, "created_epoch_s": ts,
        }

    def initialize_ledger(
        self, rule_version: str, initial_weights: FormulationWeights,
        empty_digest: ParcelShardDigest, epoch_s: Optional[int] = None,
    ) -> LedgerHeadState:
        """Initialize the ledger if empty, or return current head state."""
        ts = int(epoch_s if epoch_s is not None else time.time())
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            row = self._conn.execute("SELECT 1 FROM ledger_meta WHERE id = 1").fetchone()
            if row is not None:
                self._conn.execute("COMMIT;")
                return self.get_head_state()
            self._conn.execute(
                "INSERT INTO ledger_meta (id, active_rule_version, generation_id, lock_rev, updated_epoch_s) VALUES (1, ?, ?, 1, ?)",
                (rule_version, initial_weights.generation_id, ts),
            )
            self._insert_checkpoint(rule_version, initial_weights.generation_id, 1, "", initial_weights, initial_weights, empty_digest, ts)
            self._log_event("INIT", rule_version, "initialized rule ledger", 1, initial_weights.generation_id, ts)
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise
        return self.get_head_state()

    def get_head_state(self) -> LedgerHeadState:
        """Read current rule version, generation, lock revision, and shard counts."""
        meta = self._conn.execute(
            "SELECT active_rule_version, generation_id, lock_rev, updated_epoch_s FROM ledger_meta WHERE id = 1"
        ).fetchone()
        if meta is None:
            raise RuntimeError("ledger_meta is not initialized")
        counts = self._conn.execute(
            "SELECT SUM(CASE WHEN status='COMMITTED' THEN 1 ELSE 0 END) AS c_cnt, "
            "SUM(CASE WHEN status='RETRACTED' THEN 1 ELSE 0 END) AS r_cnt FROM shard_journal"
        ).fetchone()
        return LedgerHeadState(
            active_rule_version=str(meta["active_rule_version"]),
            generation_id=int(meta["generation_id"]),
            lock_rev=int(meta["lock_rev"]),
            committed_shard_count=int(counts["c_cnt"] or 0),
            retracted_shard_count=int(counts["r_cnt"] or 0),
            journal_mode=self._journal_mode,
            updated_epoch_s=int(meta["updated_epoch_s"]),
        )

    def get_active_checkpoint(self) -> RuleVersionCheckpoint:
        """Load the checkpoint corresponding to the active rule version and generation."""
        row = self._conn.execute(
            "SELECT c.* FROM rule_checkpoints c JOIN ledger_meta m "
            "ON c.rule_version = m.active_rule_version AND c.generation_id = m.generation_id WHERE m.id = 1"
        ).fetchone()
        if row is None:
            raise RuleSnapshotNotFoundError("active checkpoint not found")
        return RuleVersionCheckpoint(
            rule_version=str(row["rule_version"]), generation_id=int(row["generation_id"]),
            lock_rev=int(row["lock_rev"]), parent_rule_version=str(row["parent_rule_version"]),
            baseline_weights=FormulationWeights.from_dict(json.loads(row["baseline_weights_json"])),
            current_weights=FormulationWeights.from_dict(json.loads(row["current_weights_json"])),
            aggregate_digest=ParcelShardDigest.from_dict(json.loads(row["digest_json"])),
            created_epoch_s=int(row["created_epoch_s"]),
        )

    def activate_rule_version(
        self, new_rule_version: str, expected_lock_rev: int,
        baseline_weights: FormulationWeights, empty_digest: ParcelShardDigest,
        epoch_s: Optional[int] = None,
    ) -> LedgerHeadState:
        """Promote a new rule version while preserving prior version snapshots for rollback."""
        ts = int(epoch_s if epoch_s is not None else time.time())
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            meta = self._conn.execute("SELECT active_rule_version, generation_id, lock_rev FROM ledger_meta WHERE id = 1").fetchone()
            if meta is None:
                raise RuntimeError("ledger_meta is not initialized")
            if int(meta["lock_rev"]) != expected_lock_rev:
                raise OptimisticLockConflictError(f"lock_rev conflict on activate: expected {expected_lock_rev}, actual {meta['lock_rev']}")
            prev_ver = str(meta["active_rule_version"])
            new_gen, new_lock = int(meta["generation_id"]) + 1, int(meta["lock_rev"]) + 1
            rebound_w = FormulationWeights(
                rule_version=new_rule_version, generation_id=new_gen, step_index=0,
                weights=dict(baseline_weights.weights), velocity={k: 0.0 for k in baseline_weights.weights},
            )
            rebound_d = self._rebind_digest(empty_digest, new_rule_version, new_gen)
            self._insert_checkpoint(new_rule_version, new_gen, new_lock, prev_ver, rebound_w, rebound_w, rebound_d, ts)
            self._conn.execute(
                "UPDATE ledger_meta SET active_rule_version=?, generation_id=?, lock_rev=?, updated_epoch_s=? WHERE id=1",
                (new_rule_version, new_gen, new_lock, ts),
            )
            self._log_event("ACTIVATE", new_rule_version, f"from {prev_ver}", new_lock, new_gen, ts)
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise
        return self.get_head_state()

    def _recompute_state_from_shards(
        self, rule_version: str, generation_id: int, baseline_weights: FormulationWeights,
        policy: OptimizerPolicy,
    ) -> Tuple[ParcelShardDigest, FormulationWeights]:
        reducer = FoliarDoseReduceService()
        optimizer = SprayWeightStepService()
        rows = self._conn.execute(
            "SELECT digest_json FROM shard_journal WHERE rule_version=? AND generation_id=? AND status='COMMITTED' ORDER BY shard_id ASC",
            (rule_version, generation_id),
        ).fetchall()
        shards = [ParcelShardDigest.from_dict(json.loads(r["digest_json"])) for r in rows]
        aggregate = reducer.tree_reduce_shards(shards, rule_version=rule_version, generation_id=generation_id)
        if aggregate.active_count == 0:
            return aggregate, baseline_weights
        reduced_state = reducer.summarize_state(aggregate)
        acc = optimizer.accumulate_reduced_state(optimizer.zero_grad_accumulator(rule_version, generation_id), reduced_state)
        return aggregate, optimizer.apply_step(baseline_weights, acc, policy)

    def commit_shard(
        self, shard_digest: ParcelShardDigest, idempotency_key: str,
        expected_lock_rev: int, optimizer_policy: OptimizerPolicy = OptimizerPolicy(),
        epoch_s: Optional[int] = None,
    ) -> CommitReceipt:
        """Atomically commit a parcel shard under BEGIN IMMEDIATE and optimistic lock."""
        ts = int(epoch_s if epoch_s is not None else time.time())
        p_hash = self._payload_hash(shard_digest)

        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = self._conn.execute(
                "SELECT shard_id, payload_hash, rule_version, generation_id, lock_rev, weights_after_json "
                "FROM shard_journal WHERE idempotency_key = ?", (idempotency_key,),
            ).fetchone()
            if existing is not None:
                if str(existing["payload_hash"]) != p_hash:
                    raise IdempotencyPayloadMismatchError(f"idempotency_key {idempotency_key!r} bound to different payload")
                ckpt_row = self._conn.execute(
                    "SELECT digest_json FROM rule_checkpoints WHERE rule_version=? AND generation_id=?",
                    (existing["rule_version"], existing["generation_id"]),
                ).fetchone()
                self._conn.execute("COMMIT;")
                return CommitReceipt(
                    shard_id=str(existing["shard_id"]), idempotency_key=idempotency_key,
                    rule_version=str(existing["rule_version"]), generation_id=int(existing["generation_id"]),
                    lock_rev=int(existing["lock_rev"]), deduplicated=True,
                    weights_after=FormulationWeights.from_dict(json.loads(existing["weights_after_json"])),
                    aggregate_digest=ParcelShardDigest.from_dict(json.loads(ckpt_row["digest_json"])),
                )

            meta = self._conn.execute("SELECT active_rule_version, generation_id, lock_rev FROM ledger_meta WHERE id = 1").fetchone()
            if meta is None:
                raise RuntimeError("ledger_meta is not initialized")
            active_ver, active_gen, current_lock = str(meta["active_rule_version"]), int(meta["generation_id"]), int(meta["lock_rev"])
            if shard_digest.rule_version != active_ver:
                raise StaleRuleVersionError(f"shard rule_version {shard_digest.rule_version!r} != active {active_ver!r}")
            if shard_digest.generation_id != active_gen:
                raise StaleRuleVersionError(f"shard generation_id {shard_digest.generation_id} != active {active_gen}")
            if current_lock != expected_lock_rev:
                raise OptimisticLockConflictError(f"lock_rev conflict: expected {expected_lock_rev}, actual {current_lock}")

            ckpt = self._conn.execute(
                "SELECT baseline_weights_json FROM rule_checkpoints WHERE rule_version=? AND generation_id=?",
                (active_ver, active_gen),
            ).fetchone()
            baseline_w = FormulationWeights.from_dict(json.loads(ckpt["baseline_weights_json"]))
            new_lock = current_lock + 1
            shard_json = json.dumps(shard_digest.to_dict(), sort_keys=True)
            self._conn.execute(
                "INSERT INTO shard_journal (shard_id, idempotency_key, payload_hash, rule_version, generation_id, "
                "status, digest_json, weights_after_json, lock_rev, committed_epoch_s) VALUES (?, ?, ?, ?, ?, 'COMMITTED', ?, '{}', ?, ?)",
                (shard_digest.shard_id, idempotency_key, p_hash, active_ver, active_gen, shard_json, new_lock, ts),
            )
            aggregate, weights_after = self._recompute_state_from_shards(active_ver, active_gen, baseline_w, optimizer_policy)
            w_json = json.dumps(weights_after.to_dict(), sort_keys=True)
            agg_json = json.dumps(aggregate.to_dict(), sort_keys=True)
            self._conn.execute(
                "UPDATE shard_journal SET weights_after_json=? WHERE shard_id=? AND rule_version=? AND generation_id=?",
                (w_json, shard_digest.shard_id, active_ver, active_gen),
            )
            self._conn.execute(
                "UPDATE rule_checkpoints SET current_weights_json=?, digest_json=?, lock_rev=? WHERE rule_version=? AND generation_id=?",
                (w_json, agg_json, new_lock, active_ver, active_gen),
            )
            self._conn.execute("UPDATE ledger_meta SET lock_rev=?, updated_epoch_s=? WHERE id=1", (new_lock, ts))
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

        return CommitReceipt(
            shard_id=shard_digest.shard_id, idempotency_key=idempotency_key,
            rule_version=active_ver, generation_id=active_gen, lock_rev=new_lock,
            deduplicated=False, weights_after=weights_after, aggregate_digest=aggregate,
        )

    def retract_shard(
        self, shard_id: str, expected_lock_rev: int, reason: str = "late_efficacy_retraction",
        optimizer_policy: OptimizerPolicy = OptimizerPolicy(), epoch_s: Optional[int] = None,
    ) -> RetractionReceipt:
        """Retract a committed shard and deterministically rebuild remaining state."""
        ts = int(epoch_s if epoch_s is not None else time.time())
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            meta = self._conn.execute("SELECT active_rule_version, generation_id, lock_rev FROM ledger_meta WHERE id = 1").fetchone()
            if meta is None:
                raise RuntimeError("ledger_meta is not initialized")
            active_ver, active_gen, current_lock = str(meta["active_rule_version"]), int(meta["generation_id"]), int(meta["lock_rev"])
            if current_lock != expected_lock_rev:
                raise OptimisticLockConflictError(f"lock_rev conflict on retract: expected {expected_lock_rev}, actual {current_lock}")
            target = self._conn.execute(
                "SELECT status FROM shard_journal WHERE shard_id=? AND rule_version=? AND generation_id=?",
                (shard_id, active_ver, active_gen),
            ).fetchone()
            if target is None or str(target["status"]) != "COMMITTED":
                raise ShardNotFoundError(f"committed shard {shard_id!r} not found in ({active_ver}, {active_gen})")

            new_lock = current_lock + 1
            self._conn.execute(
                "UPDATE shard_journal SET status='RETRACTED', lock_rev=? WHERE shard_id=? AND rule_version=? AND generation_id=?",
                (new_lock, shard_id, active_ver, active_gen),
            )
            ckpt = self._conn.execute(
                "SELECT baseline_weights_json FROM rule_checkpoints WHERE rule_version=? AND generation_id=?",
                (active_ver, active_gen),
            ).fetchone()
            baseline_w = FormulationWeights.from_dict(json.loads(ckpt["baseline_weights_json"]))
            aggregate, weights_after = self._recompute_state_from_shards(active_ver, active_gen, baseline_w, optimizer_policy)
            self._conn.execute(
                "UPDATE rule_checkpoints SET current_weights_json=?, digest_json=?, lock_rev=? WHERE rule_version=? AND generation_id=?",
                (json.dumps(weights_after.to_dict(), sort_keys=True), json.dumps(aggregate.to_dict(), sort_keys=True), new_lock, active_ver, active_gen),
            )
            self._conn.execute("UPDATE ledger_meta SET lock_rev=?, updated_epoch_s=? WHERE id=1", (new_lock, ts))
            self._log_event("RETRACT", shard_id, reason, new_lock, active_gen, ts)
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

        return RetractionReceipt(
            shard_id=shard_id, reason=reason, rule_version=active_ver, generation_id=active_gen,
            lock_rev=new_lock, weights_after=weights_after, aggregate_digest=aggregate,
        )

    def rollback_to_version(
        self, target_rule_version: str, expected_lock_rev: int,
        reason: str = "rule_version_rollback", epoch_s: Optional[int] = None,
    ) -> RollbackReceipt:
        """Roll back active rule weights to a prior snapshot and advance generation_id."""
        ts = int(epoch_s if epoch_s is not None else time.time())
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            meta = self._conn.execute("SELECT active_rule_version, generation_id, lock_rev FROM ledger_meta WHERE id = 1").fetchone()
            if meta is None:
                raise RuntimeError("ledger_meta is not initialized")
            prev_ver, cur_gen, current_lock = str(meta["active_rule_version"]), int(meta["generation_id"]), int(meta["lock_rev"])
            if current_lock != expected_lock_rev:
                raise OptimisticLockConflictError(f"lock_rev conflict on rollback: expected {expected_lock_rev}, actual {current_lock}")

            snap = self._conn.execute(
                "SELECT generation_id, baseline_weights_json, current_weights_json, digest_json "
                "FROM rule_checkpoints WHERE rule_version=? ORDER BY generation_id DESC LIMIT 1",
                (target_rule_version,),
            ).fetchone()
            if snap is None:
                raise RuleSnapshotNotFoundError(f"no checkpoint snapshot for rule_version {target_rule_version!r}")

            new_gen, new_lock, snap_gen = cur_gen + 1, current_lock + 1, int(snap["generation_id"])
            restored_base = FormulationWeights.from_dict(json.loads(snap["baseline_weights_json"]))
            restored_curr = FormulationWeights.from_dict(json.loads(snap["current_weights_json"]))
            restored_digest = ParcelShardDigest.from_dict(json.loads(snap["digest_json"]))

            clean_base = FormulationWeights(target_rule_version, new_gen, restored_base.step_index, dict(restored_base.weights), {k: 0.0 for k in restored_base.weights})
            clean_curr = FormulationWeights(target_rule_version, new_gen, restored_curr.step_index, dict(restored_curr.weights), {k: 0.0 for k in restored_curr.weights})
            clean_digest = self._rebind_digest(restored_digest, target_rule_version, new_gen)

            carried_shards = self._conn.execute(
                "SELECT shard_id, idempotency_key, payload_hash, digest_json, weights_after_json, committed_epoch_s "
                "FROM shard_journal WHERE rule_version=? AND generation_id=? AND status='COMMITTED' ORDER BY shard_id ASC",
                (target_rule_version, snap_gen),
            ).fetchall()
            cleared_count = int(self._conn.execute(
                "UPDATE shard_journal SET status='ROLLED_BACK', lock_rev=? WHERE status='COMMITTED' AND (rule_version!=? OR generation_id!=?)",
                (new_lock, target_rule_version, snap_gen),
            ).rowcount or 0)

            for row in carried_shards:
                carried_d = self._rebind_digest(ParcelShardDigest.from_dict(json.loads(row["digest_json"])), target_rule_version, new_gen)
                self._conn.execute(
                    "INSERT OR IGNORE INTO shard_journal (shard_id, idempotency_key, payload_hash, rule_version, generation_id, "
                    "status, digest_json, weights_after_json, lock_rev, committed_epoch_s) VALUES (?, ?, ?, ?, ?, 'COMMITTED', ?, ?, ?, ?)",
                    (row["shard_id"], f"{row['idempotency_key']}::rb{new_gen}", row["payload_hash"],
                     target_rule_version, new_gen, json.dumps(carried_d.to_dict(), sort_keys=True),
                     row["weights_after_json"], new_lock, row["committed_epoch_s"]),
                )

            self._insert_checkpoint(target_rule_version, new_gen, new_lock, prev_ver, clean_base, clean_curr, clean_digest, ts)
            self._conn.execute(
                "UPDATE ledger_meta SET active_rule_version=?, generation_id=?, lock_rev=?, updated_epoch_s=? WHERE id=1",
                (target_rule_version, new_gen, new_lock, ts),
            )
            self._log_event("ROLLBACK", target_rule_version, f"{reason} (from {prev_ver})", new_lock, new_gen, ts)
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

        return RollbackReceipt(
            target_rule_version=target_rule_version, previous_rule_version=prev_ver,
            new_generation_id=new_gen, lock_rev=new_lock, restored_weights=clean_curr,
            restored_digest=clean_digest, cleared_stale_shard_count=cleared_count,
        )

    def list_audit_events(self, limit: int = 20) -> List[Dict[str, object]]:
        """Return recent audit events ordered newest-first."""
        rows = self._conn.execute(
            "SELECT event_type, target_id, detail, lock_rev, generation_id, created_epoch_s FROM audit_events ORDER BY event_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def list_shard_journal(self, status: Optional[str] = None) -> List[Dict[str, object]]:
        """List shard journal rows (optionally filtered by status) in commit order."""
        sql = (
            "SELECT shard_id, idempotency_key, rule_version, generation_id, status, "
            "lock_rev, committed_epoch_s FROM shard_journal"
        )
        params: Tuple[object, ...] = ()
        if status is not None:
            sql += " WHERE status = ?"
            params = (status,)
        sql += " ORDER BY lock_rev ASC, shard_id ASC"
        rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
