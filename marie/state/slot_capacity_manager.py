from __future__ import annotations

import os
from typing import Callable, Dict, List, Mapping, Optional, Set

from marie.logging_core.logger import MarieLogger
from marie.state.semaphore_store import SemaphoreStore


class SlotCapacityManager:
    """
    Reconciles semaphore capacities with discovered nodes.

    - Derive capacity targets from {executor -> [nodes]} with per-node policy
    - Safely set capacities (CAS; never below current usage)
    - Print a compact summary
    - Block new reservations for absent executors (default behavior)

    The scheduler's slots_per_node mapping sets capacity for named executors.
    Environment settings supply defaults for executors omitted from the mapping:
      MARIE_SLOTS_PER_NODE=<int>                 (default=1)
      MARIE_SLOTS_<EXECUTOR>_PER_NODE=<int>      (per-executor)
      MARIE_CAPACITY_ZERO_ON_ABSENT=true|false   (default=true)
    """

    SUMMARY_HEADERS: tuple[str, ...] = (
        "SLOT",
        "CAPACITY",
        "TARGET",
        "USED",
        "AVAIL",
        "HOLDERS",
        "NOTES",
    )

    def __init__(
        self,
        semaphore_store: SemaphoreStore,
        logger: Optional[MarieLogger] = None,
        *,
        slot_type_resolver: Optional[Callable[[str], str]] = None,
        slots_per_node: Mapping[str, int] | None = None,
    ):
        self.sem = semaphore_store
        if logger is None:
            logger = MarieLogger(SlotCapacityManager.__name__)
        self.log = logger
        self.slot_type_resolver = slot_type_resolver or (lambda exec_name: exec_name)
        self._slots_by_executor = slots_per_node or {}
        self.default_slots_per_node_env = "MARIE_SLOTS_PER_NODE"
        self.zero_absent_env = "MARIE_CAPACITY_ZERO_ON_ABSENT"

    def refresh_from_nodes(
        self,
        deployment_nodes: Mapping[str, List[dict]],
    ) -> tuple[list[tuple], dict[str, int], str]:
        """
        Reconcile capacities for all executors present in `deployment_nodes`.
        Idempotent. Safe to call frequently.

        deployment_nodes: { executor: [ { "address": "...", "gateway": "...", ... }, ... ] }
        Returns:
          (rows, totals, summary) computed from the current store snapshot after reconciliation.
          Caller is responsible for logging the summary if desired.
        """
        targets = self._capacity_targets_from_nodes(deployment_nodes)

        if self._zero_absent_enabled():
            known = self.sem.list_slot_types()
            missing = known - set(targets.keys())
            targets.update({slot_type: 0 for slot_type in missing})

        errors: list[Exception] = []
        for slot_type, limit in targets.items():
            try:
                self._safe_set_capacity(slot_type, limit)
            except (
                RuntimeError,
                ValueError,
                TypeError,
                AttributeError,
                OverflowError,
            ) as error:
                self.log.warning(
                    f"[capacity] set_capacity_safe failed for {slot_type}: {error}"
                )
                errors.append(error)
        if errors:
            raise errors[0]

        rows, totals = self.compute_summary_rows_and_totals(targets)
        summary = self._format_summary(rows, totals)
        return rows, totals, summary

    def compute_summary_rows_and_totals(
        self, targets: Optional[Dict[str, int]] = None
    ) -> tuple[list[tuple], dict[str, int]]:
        """
        Public helper to build summary rows and totals from current store snapshot and optional targets.

        Returns:
          (rows, totals)
            rows: list of tuples (slot, cap, tgt, used, avail, holders, notes_str)
            totals: dict with summed 'capacity', 'used', 'available', 'holder_count'
        """
        targets = targets or {}
        snapshot = self.sem.snapshot_all(include_holders=False)

        rows: list[tuple] = []
        totals: dict[str, int] = {
            "capacity": 0,
            "used": 0,
            "available": 0,
            "holder_count": 0,
        }

        for slot in sorted(snapshot.keys()):
            info = snapshot[slot]
            cap = int(info.get("capacity", 0))
            used = int(info.get("used", 0))
            avail = int(info.get("available", 0))
            holders = int(info.get("holder_count", 0))
            tgt = int(targets.get(slot, info.get("target", cap)))

            notes: list[str] = []
            if tgt < used and cap == used:
                notes.append("CLAMPED")
            if used != holders:
                notes.append("COUNT≠HOLDERS")

            totals["capacity"] += cap
            totals["used"] += used
            totals["available"] += avail
            totals["holder_count"] += holders

            rows.append((slot, cap, tgt, used, avail, holders, ", ".join(notes)))

        return rows, totals

    def format_summary(self, targets: Optional[Dict[str, int]] = None) -> str:
        """
        Format a table of current slot state: SLOT | CAPACITY | TARGET | USED | AVAIL | HOLDERS | NOTES

        Returns the formatted string. Caller is responsible for logging/printing.
        """
        rows, totals = self.compute_summary_rows_and_totals(targets)
        return self._format_summary(rows, totals)

    def _format_summary(self, rows: list[tuple], totals: dict[str, int]) -> str:
        if not rows:
            return "[capacity] No slots discovered."

        headers = self.SUMMARY_HEADERS
        widths = [
            max(len(str(r[i])) for r in ([headers] + rows)) for i in range(len(headers))
        ]

        def fmt(row):
            return " | ".join(str(row[i]).ljust(widths[i]) for i in range(len(row)))

        header = fmt(headers)
        sep = "-+-".join("-" * w for w in widths)
        body = "\n".join(fmt(r) for r in rows)
        total_row = fmt(
            (
                "TOTAL",
                totals["capacity"],
                "",
                totals["used"],
                totals["available"],
                totals["holder_count"],
                "",
            )
        )

        return "\n".join(
            ["[capacity] Slot summary:", header, sep, body, sep, total_row]
        )

    def _zero_absent_enabled(self) -> bool:
        # Default to true: absent executors should have their capacity zeroed
        # Set MARIE_CAPACITY_ZERO_ON_ABSENT=false to disable (not recommended)
        v = os.environ.get(self.zero_absent_env, "true").lower()
        return v not in ("0", "false", "no", "n")

    def slots_per_node(self, executor: str) -> int:
        """Return configured slots per node for an executor."""
        if executor in self._slots_by_executor:
            return self._slots_by_executor[executor]
        # global default
        try:
            base = int(os.environ.get(self.default_slots_per_node_env, "1"))
        except Exception:
            base = 1

        # per-executor override
        key = f"MARIE_SLOTS_{executor.upper()}_PER_NODE"
        try:
            specific = os.environ.get(key)
            if specific is not None:
                return max(0, int(specific))
        except Exception:
            pass
        return max(0, base)

    def _capacity_targets_from_nodes(
        self, deployment_nodes: Mapping[str, List[dict]]
    ) -> Dict[str, int]:
        """
        Capacity = (# unique addresses for that executor) * slots_per_node(executor),
        then mapped to slot_type via resolver.
        """
        targets: Dict[str, int] = {}
        for executor, nodes in (deployment_nodes or {}).items():
            unique_hosts: Set[str] = set()
            for n in nodes or []:
                addr = (n or {}).get("address") or ""
                hp = self._netloc(addr)
                if hp:
                    unique_hosts.add(hp)
            slots_per = self.slots_per_node(executor)
            slot_type = self.slot_type_resolver(executor)
            targets[slot_type] = max(0, len(unique_hosts) * slots_per)
        return targets

    def _safe_set_capacity(self, slot_type: str, new_limit: int) -> int:
        """
        Set capacity with clamp-to-used using SemaphoreStore.set_capacity_safe (CAS).
        """
        return int(self.sem.set_capacity_safe(slot_type, int(new_limit)))

    @staticmethod
    def _netloc(addr: str) -> str:
        """
        Accepts 'grpc://host:port' or 'host:port' and returns 'host:port'.
        """
        if "://" in addr:
            try:
                from urllib.parse import urlparse

                p = urlparse(addr)
                return p.netloc or addr
            except Exception:
                return addr
        return addr
