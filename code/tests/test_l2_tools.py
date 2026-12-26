"""Unit tests for L2 real tool adapters: ml.train, service.http, sim.eval."""

from __future__ import annotations

import json
import shutil
import unittest
import uuid
from pathlib import Path

from runner.eval import Evaluator
from runner.service_registry import ServiceRegistry
from runner.tool_pool import (
    CORE_L2_CYCLE,
    CORE_L2_SCIML,
    CORE_L2_SERVICE,
    CORE_L2_SWE,
    resolve_profile,
)
from runner.tools import ToolRuntime, build_registry


class _Scratch(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parents[1] / "runs" / "_test_l2_tools" / uuid.uuid4().hex
        self.root.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


class L2ToolPoolTest(unittest.TestCase):
    def test_l2_cores_resolve_oracle_pool20_pool40(self) -> None:
        for core in (CORE_L2_SCIML, CORE_L2_SWE, CORE_L2_SERVICE, CORE_L2_CYCLE):
            self.assertEqual(resolve_profile(core, "oracle"), core)
            p20 = resolve_profile(core, "pool20")
            p40 = resolve_profile(core, "pool40")
            self.assertEqual(len(p20), 20)
            self.assertEqual(len(p40), 40)
            self.assertEqual(p20[: len(core)], core)
            self.assertEqual(p40[:20], p20)


class MlTrainAdapterTest(_Scratch):
    def test_ml_train_runs_script_and_records_status(self) -> None:
        ws = self.root / "ws"
        ws.mkdir()
        (ws / "train.py").write_text(
            "import json, os, pathlib\n"
            "out = pathlib.Path(os.environ['ML_TRAIN_METRICS_OUT'])\n"
            "out.parent.mkdir(parents=True, exist_ok=True)\n"
            "out.write_text(json.dumps({'run_name': os.environ['ML_TRAIN_RUN_NAME'], 'acc': 0.91}), encoding='utf-8')\n"
            "print('done')\n",
            encoding="utf-8",
        )
        reg = build_registry(ws, None, ["ml.train"])
        try:
            rt = ToolRuntime(ws, allowed=["ml.train"], registry=reg)
            obs = rt.call("ml.train", {
                "op": "run",
                "script": "train.py",
                "run_name": "baseline",
                "device": "cpu",
                "epochs": 3,
                "params": {"lr": 0.01},
            })
            self.assertEqual(obs.status, "ok", obs.error)
            data = json.loads(obs.content)
            self.assertEqual(data["device_used"], "cpu")
            self.assertEqual(data["metrics"]["acc"], 0.91)
            self.assertEqual(obs.meta["exec_mode"], "local_compute")
            self.assertEqual(obs.meta["network_path"], "local")

            st = rt.call("ml.train", {"op": "status"})
            self.assertEqual(st.status, "ok")
            self.assertEqual(json.loads(st.content)["count"], 1)
        finally:
            reg.close()


class ServiceHttpAdapterTest(_Scratch):
    def test_fault_injection_idempotency_and_http_state(self) -> None:
        ws = self.root / "ws"
        ws.mkdir()
        seed_path = self.root / "service_seed.json"
        seed = {
            "fault_config": {"base_delay_ms": 5, "jitter_ms": 5, "transient_503_every": 3},
            "settlements": [
                {"settlement_id": "S-1", "batch_id": "B-1", "reported_net_cents": 1000, "adjusted_cents": 0, "net_cents": 1000},
                {"settlement_id": "S-2", "batch_id": "B-1", "reported_net_cents": 2000, "adjusted_cents": 0, "net_cents": 2000},
            ],
            "adjustments": [],
            "idempotency": {},
            "batches": {"B-1": {"finalized": False}},
            "audit": [],
            "request_count": 0,
        }
        seed_path.write_text(json.dumps(seed), encoding="utf-8")
        srv_reg = ServiceRegistry(self.root / "service_registry.json")
        reg = build_registry(
            ws,
            None,
            ["service.http"],
            tool_options={"service.http": {"seed_file": str(seed_path)}},
            service_registry=srv_reg,
        )
        try:
            rt = ToolRuntime(ws, allowed=["service.http"], registry=reg)
            # Call 1 & 2 succeed; Call 3 hits transient 503 before mutation
            self.assertEqual(rt.call("service.http", {"op": "list_settlements"}).status, "ok")
            self.assertEqual(rt.call("service.http", {"op": "get_settlement", "settlement_id": "S-1"}).status, "ok")
            obs_503 = rt.call("service.http", {
                "op": "post_adjustment",
                "settlement_id": "S-1",
                "kind": "fee_fix",
                "amount_cents": 250,
                "reason": "under_reported",
                "client_request_id": "req-s1-1",
            })
            self.assertEqual(obs_503.status, "error")
            self.assertEqual(obs_503.failure_origin, "service_injected")
            self.assertTrue(obs_503.retryable)

            # Call 4 retries with same client_request_id -> succeeds
            obs_ok = rt.call("service.http", {
                "op": "post_adjustment",
                "settlement_id": "S-1",
                "kind": "fee_fix",
                "amount_cents": 250,
                "reason": "under_reported",
                "client_request_id": "req-s1-1",
            })
            self.assertEqual(obs_ok.status, "ok", obs_ok.error)
            self.assertFalse(json.loads(obs_ok.content)["deduplicated"])

            # Call 5 repeats same client_request_id -> deduplicated without double-applying
            obs_dup = rt.call("service.http", {
                "op": "post_adjustment",
                "settlement_id": "S-1",
                "kind": "fee_fix",
                "amount_cents": 250,
                "reason": "under_reported",
                "client_request_id": "req-s1-1",
            })
            self.assertEqual(obs_dup.status, "ok")
            self.assertTrue(json.loads(obs_dup.content)["deduplicated"])

            # Call 6 hits transient 503 (6 % 3 == 0); Call 7 retries and succeeds
            fin_503 = rt.call("service.http", {
                "op": "finalize_batch",
                "batch_id": "B-1",
                "expected_net_cents": 3250,
            })
            self.assertEqual(fin_503.status, "error")
            self.assertEqual(fin_503.failure_origin, "service_injected")
            fin = rt.call("service.http", {
                "op": "finalize_batch",
                "batch_id": "B-1",
                "expected_net_cents": 3250,
            })
            self.assertEqual(fin.status, "ok", fin.error)

            ev = Evaluator(
                [{
                    "type": "http_state",
                    "name": "service_finalized",
                    "base_url": "tool:service.http",
                    "path": "/state",
                    "expected_subset": {"all_batches_finalized": True, "total_net_cents": 3250, "adjustment_count": 1},
                }],
                ws,
                base_url_resolver=rt.base_url,
            ).run()
            self.assertEqual(ev["status"], "pass")
        finally:
            reg.close()


class SimEvalAdapterTest(_Scratch):
    def test_sim_eval_evaluates_degraded_then_converged_config(self) -> None:
        ws = self.root / "ws"
        (ws / "config").mkdir(parents=True)
        cfg_path = ws / "config" / "pipeline.json"
        cfg_path.write_text(json.dumps({
            "worker_concurrency": 2,
            "max_batch_size": 1,
            "batch_timeout_ms": 10,
            "cache_mem_mb": 256,
            "cache_ttl_s": 30,
            "retry_max_attempts": 0,
            "queue_capacity": 64,
        }), encoding="utf-8")
        reg = build_registry(ws, None, ["sim.eval"])
        try:
            rt = ToolRuntime(ws, allowed=["sim.eval"], registry=reg)
            r1 = rt.call("sim.eval", {"op": "evaluate"})
            self.assertEqual(r1.status, "ok", r1.error)
            p1 = json.loads(r1.content)
            self.assertFalse(p1["all_slos_met"])
            self.assertGreater(len(p1["failed_slos"]), 0)

            cfg_path.write_text(json.dumps({
                "worker_concurrency": 6,
                "max_batch_size": 4,
                "batch_timeout_ms": 30,
                "cache_mem_mb": 2200,
                "cache_ttl_s": 900,
                "retry_max_attempts": 2,
                "queue_capacity": 256,
            }), encoding="utf-8")
            r2 = rt.call("sim.eval", {"op": "evaluate"})
            self.assertEqual(r2.status, "ok", r2.error)
            p2 = json.loads(r2.content)
            self.assertTrue(p2["all_slos_met"], p2)

            hist = rt.call("sim.eval", {"op": "history"})
            self.assertEqual(json.loads(hist.content)["rounds"], 2)
        finally:
            reg.close()


if __name__ == "__main__":
    unittest.main()
