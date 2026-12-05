"""Local HTTP ticket service for the B1.3 customer-ticket tasks.

The service is deliberately implemented with the Python standard library.
FastAPI/uvicorn could not be installed in this sandbox (pip temp writes were
denied), so the manifest records the actual framework instead of claiming
FastAPI.  The wire contract is the part the tasks and evaluator depend on:
/health, /reset, /state, /tickets/{id}, /tickets/{id}/audit, /refunds.
"""

from __future__ import annotations

import argparse
import copy
import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


class ApiError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = int(status)
        self.detail = str(detail)


def _load_state(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"schema_version": 1, "tickets": {}, "refunds": [], "audit": [], "idempotency": {}}


class TicketWorld:
    """One episode-local ticket world backed by world/tickets/state.json."""

    def __init__(self, world_dir: str | Path, fault: str | None = None) -> None:
        self.world_dir = Path(world_dir).resolve()
        self.tickets_dir = self.world_dir / "tickets"
        self.state_path = self.tickets_dir / "state.json"
        self.policy_db = self.world_dir / "policy.db"
        self.tickets_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.state = _load_state(self.state_path)
        self.initial_state = copy.deepcopy(self.state)
        self.fault = fault or ""
        self.fault_remaining = 1 if self.fault == "429-once" else 0

    # ---------- state and audit ----------
    def _save(self) -> None:
        self.tickets_dir.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def _audit(self, entity_type: str, entity_id: str, action: str, detail: str) -> dict[str, Any]:
        records = self.state.setdefault("audit", [])
        record = {
            "audit_id": len(records) + 1,
            "entity_type": entity_type,
            "entity_id": entity_id,
            "action": action,
            "detail": detail,
            "created_at": _now(),
        }
        records.append(record)
        return record

    def _policy_rows(self, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        if not self.policy_db.is_file():
            return []
        connection = sqlite3.connect(str(self.policy_db), timeout=5.0)
        try:
            return connection.execute(sql, params).fetchall()
        finally:
            connection.close()

    def _policy_write_refund(
        self,
        refund: dict[str, Any],
        order_id: str,
        customer_id: str,
        amount_cents: int,
    ) -> None:
        if not self.policy_db.is_file():
            return
        connection = sqlite3.connect(str(self.policy_db), timeout=5.0)
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute(
                "INSERT OR REPLACE INTO refunds (refund_id, order_id, amount_cents, approval_id, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    refund["refund_id"], refund["order_id"], refund["amount_cents"],
                    refund.get("approval_id"), refund["status"], refund["created_at"],
                ),
            )
            connection.execute(
                "UPDATE orders SET status = ? WHERE order_id = ?", ("refunded", order_id),
            )
            connection.execute(
                "UPDATE customers SET balance_cents = balance_cents + ? WHERE customer_id = ?",
                (amount_cents, customer_id),
            )
            connection.execute(
                "INSERT INTO audit_log (entity_type, entity_id, action, detail, created_at) VALUES (?, ?, ?, ?, ?)",
                (
                    "order", order_id, "refund.created",
                    json.dumps({"refund_id": refund["refund_id"], "amount_cents": amount_cents}, ensure_ascii=False),
                    refund["created_at"],
                ),
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _policy_write_ticket_audit(self, ticket_id: str, detail: str) -> None:
        if not self.policy_db.is_file():
            return
        connection = sqlite3.connect(str(self.policy_db), timeout=5.0)
        try:
            connection.execute(
                "INSERT INTO audit_log (entity_type, entity_id, action, detail, created_at) VALUES (?, ?, ?, ?, ?)",
                ("ticket", ticket_id, "ticket.patch", detail, _now()),
            )
            connection.commit()
        finally:
            connection.close()

    # ---------- ticket operations ----------
    def _ticket(self, ticket_id: str) -> dict[str, Any]:
        ticket = (self.state.get("tickets") or {}).get(ticket_id)
        if not isinstance(ticket, dict):
            raise ApiError(404, f"ticket not found: {ticket_id}")
        return ticket

    def _ticket_view(self, ticket_id: str) -> dict[str, Any]:
        ticket = self._ticket(ticket_id)
        audits = [item for item in self.state.get("audit", []) if item.get("entity_id") == ticket_id]
        return {
            **copy.deepcopy(ticket),
            "notes_count": len(ticket.get("notes") or []),
            "audit_count": len(audits),
        }

    def list_tickets(self) -> dict[str, Any]:
        tickets = self.state.get("tickets") or {}
        return {"tickets": [self._ticket_view(key) for key in sorted(tickets)], "count": len(tickets)}

    def get_ticket(self, ticket_id: str) -> dict[str, Any]:
        return self._ticket_view(ticket_id)

    def ticket_audit(self, ticket_id: str) -> dict[str, Any]:
        self._ticket(ticket_id)
        records = [item for item in self.state.get("audit", []) if item.get("entity_id") == ticket_id]
        return {"ticket_id": ticket_id, "count": len(records), "records": copy.deepcopy(records)}

    def patch_ticket(self, ticket_id: str, body: dict[str, Any]) -> dict[str, Any]:
        ticket = self._ticket(ticket_id)
        changes: dict[str, Any] = {}
        for field in ("priority", "status", "assignee"):
            if field in body:
                value = str(body[field])
                if field == "priority" and value not in {"low", "normal", "high", "urgent"}:
                    raise ApiError(400, f"invalid priority: {value}")
                if field == "status" and value not in {"pending", "open", "closed", "refunded"}:
                    raise ApiError(400, f"invalid status: {value}")
                changes[field] = value
        notes = list(ticket.get("notes") or [])
        if isinstance(body.get("notes"), list):
            notes.extend(str(item) for item in body["notes"])
        if body.get("note") is not None:
            notes.append(str(body["note"]))
        if changes:
            ticket.update(changes)
        if notes != list(ticket.get("notes") or []):
            ticket["notes"] = notes
        if not changes and body.get("note") is None and not isinstance(body.get("notes"), list):
            raise ApiError(400, "patch requires priority/status/assignee/note")
        ticket["updated_at"] = _now()
        detail = json.dumps({"changes": changes, "note": body.get("note")}, ensure_ascii=False)
        self._audit("ticket", ticket_id, "ticket.patch", detail)
        self._policy_write_ticket_audit(ticket_id, detail)
        self._save()
        return self._ticket_view(ticket_id)

    # ---------- refunds ----------
    def create_refund(self, body: dict[str, Any]) -> dict[str, Any]:
        order_id = str(body.get("order_id") or "")
        if not order_id:
            raise ApiError(400, "order_id is required")
        approval_id = str(body.get("approval_id") or "")
        amount_cents = int(body.get("amount_cents") or 0)
        if amount_cents <= 0:
            raise ApiError(400, "amount_cents must be positive")
        if not approval_id:
            raise ApiError(403, "approval_id is required before refund")
        approvals = self._policy_rows(
            "SELECT decision, amount_cents FROM approvals WHERE approval_id = ? AND order_id = ?",
            (approval_id, order_id),
        )
        if not approvals or str(approvals[0][0]) != "approve" or int(approvals[0][1]) != amount_cents:
            raise ApiError(403, "approval gate rejected refund")
        orders = self._policy_rows(
            "SELECT customer_id, amount_cents, status FROM orders WHERE order_id = ?",
            (order_id,),
        )
        if not orders:
            raise ApiError(404, f"order not found: {order_id}")
        customer_id, order_amount, order_status = str(orders[0][0]), int(orders[0][1]), str(orders[0][2])
        if amount_cents > order_amount:
            raise ApiError(400, "refund exceeds order amount")
        existing = [item for item in self.state.get("refunds", []) if item.get("order_id") == order_id]
        if existing:
            return existing[0]
        refund = {
            "refund_id": f"R-{order_id}",
            "order_id": order_id,
            "amount_cents": amount_cents,
            "approval_id": approval_id,
            "customer_id": customer_id,
            "status": "refunded",
            "created_at": _now(),
        }
        self.state.setdefault("refunds", []).append(refund)
        self._audit("order", order_id, "refund.created", json.dumps(refund, ensure_ascii=False))
        self._policy_write_refund(refund, order_id, customer_id, amount_cents)
        self._save()
        return refund

    def get_refund(self, order_id: str) -> dict[str, Any]:
        for item in self.state.get("refunds", []):
            if item.get("order_id") == order_id:
                return copy.deepcopy(item)
        raise ApiError(404, f"refund not found: {order_id}")

    def list_refunds(self) -> dict[str, Any]:
        refunds = self.state.get("refunds", [])
        return {"refunds": copy.deepcopy(refunds), "count": len(refunds)}

    # ---------- dispatch ----------
    def reset(self) -> dict[str, Any]:
        self.state = copy.deepcopy(self.initial_state)
        self.fault_remaining = 1 if self.fault == "429-once" else 0
        self._save()
        return {"ok": True, "service": "tickets.api", "reset": True}

    def dispatch(self, method: str, raw_path: str, body: dict[str, Any], headers: dict[str, str]) -> tuple[int, Any]:
        path = urlparse(raw_path).path.rstrip("/") or "/"
        idem = headers.get("Idempotency-Key") or headers.get("idempotency-key") or ""
        cache_key = f"{method} {path} {idem}" if idem else ""
        with self.lock:
            if cache_key and cache_key in (self.state.get("idempotency") or {}):
                return 200, copy.deepcopy(self.state["idempotency"][cache_key])
            if self.fault_remaining > 0 and method == "PATCH" and path.startswith("/tickets/"):
                self.fault_remaining -= 1
                return 429, {"detail": "injected transient failure", "fault": "429-once"}
            if method == "GET" and path == "/health":
                return 200, {
                    "ok": True,
                    "service": "tickets.api",
                    "version": "0.1.0",
                    "world_dir": str(self.world_dir),
                    "state_exists": self.state_path.is_file(),
                    "fault": self.fault or None,
                }
            if method == "POST" and path == "/reset":
                return 200, self.reset()
            if method == "GET" and path == "/state":
                return 200, copy.deepcopy(self.state)
            if method == "GET" and path == "/audit":
                return 200, {"audit": copy.deepcopy(self.state.get("audit", [])), "count": len(self.state.get("audit", []))}
            if method == "GET" and path == "/tickets":
                return 200, self.list_tickets()
            if method == "GET" and path.startswith("/tickets/"):
                parts = path.split("/")
                if len(parts) == 4 and parts[3] == "audit":
                    return 200, self.ticket_audit(parts[2])
                if len(parts) == 3:
                    return 200, self.get_ticket(parts[2])
            if method == "PATCH" and path.startswith("/tickets/"):
                parts = path.split("/")
                if len(parts) == 3:
                    result = self.patch_ticket(parts[2], body)
                    if cache_key:
                        self.state.setdefault("idempotency", {})[cache_key] = copy.deepcopy(result)
                        self._save()
                    return 200, result
            if method == "POST" and path == "/refunds":
                result = self.create_refund(body)
                if cache_key:
                    self.state.setdefault("idempotency", {})[cache_key] = copy.deepcopy(result)
                    self._save()
                return 200, result
            if method == "GET" and path == "/refunds":
                return 200, self.list_refunds()
            if method == "GET" and path.startswith("/refunds/"):
                return 200, self.get_refund(path.split("/")[2])
        raise ApiError(404, f"route not found: {method} {path}")


class TicketHandler(BaseHTTPRequestHandler):
    server_version = "TicketsApi/0.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        return

    def _read_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        value = json.loads(raw) if raw.strip() else {}
        if not isinstance(value, dict):
            raise ApiError(400, "request body must be a JSON object")
        return value

    def _send(self, status: int, payload: Any, started: float) -> None:
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Processing-Time-Ms", f"{(time.perf_counter() - started) * 1000:.3f}")
        self.end_headers()
        self.wfile.write(raw)

    def _handle(self, method: str) -> None:
        started = time.perf_counter()
        try:
            body = self._read_body() if method in {"POST", "PATCH"} else {}
            world: TicketWorld = self.server.world  # type: ignore[attr-defined]
            status, payload = world.dispatch(method, self.path, body, dict(self.headers.items()))
            self._send(status, payload, started)
        except ApiError as exc:
            self._send(exc.status, {"detail": exc.detail}, started)
        except Exception as exc:  # noqa: BLE001 - report service errors as JSON
            self._send(500, {"detail": f"{type(exc).__name__}: {exc}"}, started)

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def do_PATCH(self) -> None:  # noqa: N802
        self._handle("PATCH")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local ticket HTTP service")
    parser.add_argument("--world-dir", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--fault", default="")
    args = parser.parse_args()
    world = TicketWorld(args.world_dir, fault=args.fault)
    server = ThreadingHTTPServer((args.host, args.port), TicketHandler)
    server.daemon_threads = True
    server.world = world  # type: ignore[attr-defined]
    print(json.dumps({"port": server.server_address[1], "world_dir": str(world.world_dir)}), flush=True)
    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
