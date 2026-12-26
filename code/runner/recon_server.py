"""Local HTTP settlement reconciliation microservice for L2 service.http.

Supports deterministic RTT/jitter simulation, transient 503 fault injection
before state mutation, Idempotency-Key deduplication on POST /adjustments,
and strict batch finalization checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


class ReconState:
    def __init__(self, state_file: Path, seed_file: Path | None = None) -> None:
        self.state_file = Path(state_file).resolve()
        self.seed_file = Path(seed_file).resolve() if seed_file else None
        self.lock = threading.Lock()
        self.data = self._init_data()

    def _init_data(self) -> dict[str, Any]:
        if self.state_file.is_file():
            return _load_json(self.state_file)
        if self.seed_file and self.seed_file.is_file():
            data = _load_json(self.seed_file)
        else:
            data = {
                "fault_config": {"base_delay_ms": 15, "jitter_ms": 10, "transient_503_every": 0},
                "settlements": [],
                "adjustments": [],
                "idempotency": {},
                "batches": {},
                "audit": [],
                "request_count": 0,
            }
        self._save(data)
        return data

    def _save(self, data: dict[str, Any]) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )

    def reset(self) -> dict[str, Any]:
        with self.lock:
            if self.seed_file and self.seed_file.is_file():
                self.data = _load_json(self.seed_file)
            else:
                self.data["adjustments"] = []
                self.data["idempotency"] = {}
                self.data["audit"] = []
                self.data["request_count"] = 0
                for batch in (self.data.get("batches") or {}).values():
                    batch["finalized"] = False
            self._save(self.data)
            return {"ok": True, "settlements": len(self.data.get("settlements") or [])}

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self.data, ensure_ascii=False))

    def maybe_delay_and_fault(self, path: str) -> tuple[float, int, int | None]:
        with self.lock:
            cfg = self.data.get("fault_config") or {}
            base_ms = float(cfg.get("base_delay_ms", 0) or 0)
            jitter_ms = float(cfg.get("jitter_ms", 0) or 0)
            every = int(cfg.get("transient_503_every", 0) or 0)
            self.data["request_count"] = int(self.data.get("request_count", 0) or 0) + 1
            seq = self.data["request_count"]
            self._save(self.data)

        digest = hashlib.sha256(f"{seq}:{path}".encode("utf-8")).digest()
        frac = int.from_bytes(digest[:2], "big") / 65535.0
        delay_ms = max(0.0, base_ms + frac * jitter_ms)
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)
        if every > 0 and seq % every == 0:
            return delay_ms, seq, 503
        return delay_ms, seq, None

    def list_settlements(
        self,
        *,
        batch_id: str | None = None,
        page: int = 1,
        page_size: int = 15,
    ) -> dict[str, Any]:
        with self.lock:
            items = list(self.data.get("settlements") or [])
            if batch_id:
                items = [s for s in items if s.get("batch_id") == batch_id]
            total = len(items)
            page = max(1, page)
            page_size = max(1, min(100, page_size))
            start = (page - 1) * page_size
            sliced = items[start : start + page_size]
            return {
                "items": sliced,
                "total": total,
                "page": page,
                "page_size": page_size,
                "has_more": start + page_size < total,
            }

    def get_settlement(self, settlement_id: str) -> dict[str, Any] | None:
        with self.lock:
            for item in self.data.get("settlements") or []:
                if item.get("settlement_id") == settlement_id:
                    return dict(item)
            return None

    def post_adjustment(self, body: dict[str, Any], idem_key: str) -> tuple[int, dict[str, Any]]:
        settlement_id = str(body.get("settlement_id") or "").strip()
        kind = str(body.get("kind") or "").strip()
        reason = str(body.get("reason") or "").strip()
        try:
            amount_cents = int(body.get("amount_cents"))
        except (TypeError, ValueError):
            return 400, {"ok": False, "error": "amount_cents must be an integer"}
        if not settlement_id or not kind or not reason:
            return 400, {"ok": False, "error": "settlement_id, kind, and reason are required"}

        with self.lock:
            idem_map = self.data.setdefault("idempotency", {})
            if idem_key and idem_key in idem_map:
                existing = dict(idem_map[idem_key])
                existing["deduplicated"] = True
                return 200, existing

            target = None
            for item in self.data.get("settlements") or []:
                if item.get("settlement_id") == settlement_id:
                    target = item
                    break
            if target is None:
                return 404, {"ok": False, "error": f"settlement not found: {settlement_id}"}

            batch_id = str(target.get("batch_id") or "")
            batch = (self.data.get("batches") or {}).get(batch_id) or {}
            if batch.get("finalized"):
                return 409, {"ok": False, "error": f"batch already finalized: {batch_id}"}

            target["adjusted_cents"] = int(target.get("adjusted_cents", 0) or 0) + amount_cents
            target["net_cents"] = int(target.get("reported_net_cents", 0) or 0) + int(target["adjusted_cents"])
            adj_id = f"ADJ-{len(self.data.get('adjustments') or []) + 1:04d}"
            record = {
                "adjustment_id": adj_id,
                "settlement_id": settlement_id,
                "batch_id": batch_id,
                "kind": kind,
                "amount_cents": amount_cents,
                "reason": reason,
                "idempotency_key": idem_key,
                "new_net_cents": target["net_cents"],
                "deduplicated": False,
            }
            self.data.setdefault("adjustments", []).append(record)
            self.data.setdefault("audit", []).append({
                "seq": len(self.data.get("audit") or []) + 1,
                "action": "post_adjustment",
                "adjustment_id": adj_id,
                "settlement_id": settlement_id,
                "batch_id": batch_id,
                "amount_cents": amount_cents,
                "kind": kind,
                "idempotency_key": idem_key,
            })
            if idem_key:
                idem_map[idem_key] = record
            self._save(self.data)
            return 200, record

    def finalize_batch(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_id = str(body.get("batch_id") or "").strip()
        try:
            expected_net = int(body.get("expected_net_cents"))
        except (TypeError, ValueError):
            return 400, {"ok": False, "error": "expected_net_cents must be an integer"}
        if not batch_id:
            return 400, {"ok": False, "error": "batch_id is required"}

        with self.lock:
            batches = self.data.setdefault("batches", {})
            if batch_id not in batches:
                return 404, {"ok": False, "error": f"batch not found: {batch_id}"}
            items = [s for s in (self.data.get("settlements") or []) if s.get("batch_id") == batch_id]
            actual_net = sum(int(s.get("net_cents", 0) or 0) for s in items)
            if actual_net != expected_net:
                return 409, {
                    "ok": False,
                    "error": "batch net total mismatch",
                    "batch_id": batch_id,
                    "expected_net_cents": expected_net,
                    "actual_net_cents": actual_net,
                }
            batches[batch_id]["finalized"] = True
            batches[batch_id]["finalized_net_cents"] = actual_net
            self.data.setdefault("audit", []).append({
                "seq": len(self.data.get("audit") or []) + 1,
                "action": "finalize_batch",
                "batch_id": batch_id,
                "finalized_net_cents": actual_net,
            })
            self._save(self.data)
            return 200, {
                "ok": True,
                "batch_id": batch_id,
                "finalized": True,
                "finalized_net_cents": actual_net,
                "settlement_count": len(items),
            }


def make_handler(state: ReconState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, status: int, payload: Any, processing_ms: float = 0.0) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Processing-Time-Ms", f"{processing_ms:.3f}")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8") or "{}")
            return data if isinstance(data, dict) else {}

        def do_GET(self) -> None:  # noqa: N802
            t0 = time.perf_counter_ns()
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            if path == "/health":
                snap = state.snapshot()
                self._send(200, {"ok": True, "request_count": snap.get("request_count", 0)})
                return
            if path == "/state":
                snap = state.snapshot()
                batches = snap.get("batches") or {}
                total_net = sum(int(s.get("net_cents", 0) or 0) for s in (snap.get("settlements") or []))
                self._send(200, {
                    "ok": True,
                    "settlement_count": len(snap.get("settlements") or []),
                    "adjustment_count": len(snap.get("adjustments") or []),
                    "audit_count": len(snap.get("audit") or []),
                    "total_net_cents": total_net,
                    "batches": batches,
                    "all_batches_finalized": bool(batches) and all(bool(b.get("finalized")) for b in batches.values()),
                })
                return
            if path == "/audit":
                snap = state.snapshot()
                entries = snap.get("audit") or []
                self._send(200, {"count": len(entries), "entries": entries})
                return

            delay_ms, seq, fault_status = state.maybe_delay_and_fault(path)
            proc_ms = (time.perf_counter_ns() - t0) / 1e6
            if fault_status is not None:
                self._send(fault_status, {
                    "ok": False,
                    "error": "transient_upstream_busy",
                    "retryable": True,
                    "request_seq": seq,
                }, processing_ms=proc_ms)
                return

            if path == "/settlements":
                qs = urllib.parse.parse_qs(parsed.query)
                batch_id = (qs.get("batch_id") or [None])[0]
                page = int((qs.get("page") or ["1"])[0])
                page_size = int((qs.get("page_size") or ["15"])[0])
                self._send(200, state.list_settlements(batch_id=batch_id, page=page, page_size=page_size), processing_ms=proc_ms)
                return
            if path.startswith("/settlements/"):
                sid = urllib.parse.unquote(path.split("/settlements/", 1)[1])
                rec = state.get_settlement(sid)
                if rec is None:
                    self._send(404, {"ok": False, "error": f"settlement not found: {sid}"}, processing_ms=proc_ms)
                else:
                    self._send(200, rec, processing_ms=proc_ms)
                return
            self._send(404, {"ok": False, "error": f"unknown route: {path}"}, processing_ms=proc_ms)

        def do_POST(self) -> None:  # noqa: N802
            t0 = time.perf_counter_ns()
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            if path == "/reset":
                self._send(200, state.reset())
                return

            body = self._read_json_body()
            idem_key = str(self.headers.get("Idempotency-Key") or "")
            delay_ms, seq, fault_status = state.maybe_delay_and_fault(path)
            proc_ms = (time.perf_counter_ns() - t0) / 1e6
            if fault_status is not None:
                self._send(fault_status, {
                    "ok": False,
                    "error": "transient_upstream_busy",
                    "retryable": True,
                    "request_seq": seq,
                }, processing_ms=proc_ms)
                return

            if path == "/adjustments":
                status, payload = state.post_adjustment(body, idem_key)
                self._send(status, payload, processing_ms=(time.perf_counter_ns() - t0) / 1e6)
                return
            if path == "/batches/finalize":
                status, payload = state.finalize_batch(body)
                self._send(status, payload, processing_ms=(time.perf_counter_ns() - t0) / 1e6)
                return
            self._send(404, {"ok": False, "error": f"unknown route: {path}"}, processing_ms=proc_ms)

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-file", type=Path, required=True)
    parser.add_argument("--seed-file", type=Path, default=None)
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args(argv)

    state = ReconState(args.state_file, args.seed_file)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    actual_port = int(server.server_address[1])
    print(json.dumps({"port": actual_port}), flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
