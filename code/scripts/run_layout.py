"""Resolve a run directory in the family-first layout.

Formal tasks live under runs/<family>/<episode_id>/; the A-stage smoke runs stay
at the top level. Older top-level copies are only a fallback, never the target.
"""

from __future__ import annotations

from pathlib import Path

FAMILIES = ("data-reconciliation", "code-repair", "customer-tickets")


def family_for(episode_id: str) -> str | None:
    if episode_id.startswith("code-repair"):
        return "code-repair"
    if episode_id.startswith("customer-tickets"):
        return "customer-tickets"
    if episode_id.startswith("data-reconciliation") or episode_id.startswith("dr-001"):
        return "data-reconciliation"
    return None


def resolve_run_dir(runs_root: Path, episode_id: str) -> Path:
    family = family_for(episode_id)
    if family:
        candidate = runs_root / family / episode_id
        if candidate.exists():
            return candidate
    return runs_root / episode_id
