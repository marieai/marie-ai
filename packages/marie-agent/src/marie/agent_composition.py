"""Compile immutable member IDs into a deterministic graph or swarm policy.

Keep the compiler free of model imports. Admission and the isolated execution
coordinator must apply the same rules as the generated Python package.
"""

from __future__ import annotations

import math
from copy import deepcopy
from graphlib import TopologicalSorter
from typing import Any


def _number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def swarm_options(spec: dict) -> dict:
    """Translate authored transfers to Strands 1.69's entry-inclusive counter."""
    return {
        "max_handoffs": spec["maxTransfers"] + 1,
        "max_iterations": spec["maxTurns"],
        "execution_timeout": spec["timeout"],
        "node_timeout": spec["memberTimeout"],
        "repetitive_handoff_detection_window": spec["window"],
        "repetitive_handoff_min_unique_agents": spec["minUnique"],
    }


class _Composition:
    members: dict[str, dict]
    spec: dict

    def describe(self) -> dict[str, Any]:
        """Export the roster and authored topology without model instances or mutable plan state."""
        return deepcopy(
            {"members": list(self.members.values()), "composition": self.spec}
        )


class SwarmPlan(_Composition):
    def __init__(self, members: dict, spec: dict, seconds: float | None) -> None:
        counts = {"maxTransfers", "maxTurns", "window", "minUnique"}
        if (
            spec.keys() != counts | {"kind", "entry", "timeout", "memberTimeout"}
            or spec["entry"] not in members
            or any(type(spec[k]) is not int or not 0 <= spec[k] <= 1000 for k in counts)
            or not spec["maxTurns"]
            or bool(spec["window"]) != bool(spec["minUnique"])
            or spec["minUnique"] > min(spec["window"], len(members))
            or not _number(spec["timeout"])
            or not _number(spec["memberTimeout"])
            or not 0 < spec["memberTimeout"] <= spec["timeout"]
            or (seconds is not None and spec["timeout"] > seconds)
        ):
            raise ValueError("Invalid swarm limits, entry or runtime budget")
        self.spec = spec
        self.members = members
        self.options = swarm_options(spec)

    def native_swarm(self, agents: dict[str, Any]) -> Any:
        """Resolve the entry to the actual Strands instance in roster order."""
        from strands.multiagent import Swarm

        return Swarm(
            [agents[k] for k in self.members],
            entry_point=agents[self.spec["entry"]],
            **self.options,
        )

    def stop_reason(self, history: list[str]) -> str | None:
        """Check completed visits before committing a proposed transfer."""
        if len(history) >= self.options["max_handoffs"]:
            return "maxTransfers"
        if len(history) >= self.options["max_iterations"]:
            return "maxTurns"
        window = self.spec["window"]
        if (
            window
            and len(history) >= window
            and len(set(history[-window:])) < self.spec["minUnique"]
        ):
            return "repetition"
        return None


def _valid_scalar(field: dict, value: object) -> bool:
    kind = field.get("type")
    if isinstance(kind, list):
        kind = next(t for t in kind if t != "null")
    return (
        (kind == "string" and isinstance(value, str))
        or (kind == "boolean" and type(value) is bool)
        or (kind == "integer" and type(value) is int)
        or (kind == "number" and _number(value))
    ) and ("enum" not in field or value in field["enum"])


class GraphPlan(_Composition):
    def __init__(self, members: dict, spec: dict, outputs: dict | None) -> None:
        if (
            spec.keys() != {"kind", "inputs", "result", "nodes", "edges"}
            or spec["result"] not in members
            or not isinstance(spec["nodes"], list)
            or not isinstance(spec["inputs"], list)
            or not isinstance(spec["edges"], list)
            or len(spec["edges"]) > 128
        ):
            raise ValueError("Invalid graph")
        self.spec = spec
        self.members = members
        self.nodes = {n["id"]: n for n in spec["nodes"]}
        if self.nodes.keys() != members.keys() or len(self.nodes) != len(spec["nodes"]):
            raise ValueError("Expected one node per member")
        for n in self.nodes.values():
            if (
                n.keys() - {"review"} != {"id", "join", "x", "y"}
                or n["join"] not in ("all", "any")
                or type(n.get("review", False)) is not bool
                or not _number(n["x"])
                or not _number(n["y"])
            ):
                raise ValueError("Invalid graph node")
        self.incoming: dict[str, dict] = {k: {} for k in members}
        self.outgoing: dict[str, dict] = {k: {} for k in members}
        forward = {k: set() for k in members}
        for edge in spec["edges"]:
            a, b = edge["from"], edge["to"]
            if (
                edge.keys() - {"when", "maxReturns"} != {"from", "to"}
                or a not in members
                or b not in members
                or a == b
                or b in self.outgoing[a]
            ):
                raise ValueError("Invalid graph connection")
            self.outgoing[a][b] = edge
            if "when" in edge:
                cond = edge["when"]
                if (
                    not isinstance(cond, dict)
                    or cond.keys() != {"field", "equals"}
                    or not isinstance(cond["field"], str)
                ):
                    raise ValueError("Invalid route condition")
                if outputs is not None:
                    output = outputs[a]
                    schema = output["schema"] if isinstance(output, dict) else {}
                    field = schema.get("properties", {}).get(cond["field"], {})
                    if not _valid_scalar(field, cond["equals"]):
                        raise ValueError(
                            "Route requires a declared scalar field and matching value"
                        )
            if "maxReturns" in edge:
                limit = edge["maxReturns"]
                if "when" not in edge or type(limit) is not int or not 1 <= limit <= 10:
                    raise ValueError("Invalid graph return budget")
            else:
                self.incoming[b][a] = edge
                forward[a].add(b)
        self.order = tuple(
            TopologicalSorter(
                {k: list(v) for k, v in self.incoming.items()}
            ).static_order()
        )
        inputs = [k for k in members if not self.incoming[k]]
        if sorted(inputs) != sorted(spec["inputs"]):
            raise ValueError("Graph inputs must match its roots")
        self.descendants: dict[str, set[str]] = {}
        for k in reversed(self.order):
            below = set().union(*(self.descendants[v] for v in forward[k]))
            self.descendants[k] = below | {k}
            if spec["result"] not in self.descendants[k]:
                raise ValueError("Every graph member must reach the result")
        for edge in spec["edges"]:
            if (
                "maxReturns" in edge
                and edge["from"] not in self.descendants[edge["to"]]
            ):
                raise ValueError("A return must target an ancestor")

    def ready(self, state: dict) -> dict[str, dict]:
        """Return active inputs in stable order. None marks a skipped branch."""
        results = state.setdefault("results", {})
        ready = {}
        for k in self.order:
            if k in results:
                continue
            incoming = self.incoming[k]
            active = {
                a: results[a]["text"]
                for a in incoming
                if results.get(a) and k in results[a]["targets"]
            }
            if not incoming.keys() <= results.keys() and not (
                active and self.nodes[k]["join"] == "any"
            ):
                continue
            if k in state.get("revision", {}):
                active.update(state["revision"][k])
            if incoming and not active:
                results[k] = None
            else:
                ready[k] = active
        return ready

    def complete(self, state: dict, k: str, text: str, value: dict) -> None:
        """Route one validated result and invalidate only a revision's downstream path."""
        targets = []
        for target, edge in self.outgoing[k].items():
            if cond := edge.get("when"):
                if cond["field"] not in value:
                    raise ValueError("Missing route field")
                if value[cond["field"]] != cond["equals"]:
                    continue
            targets.append(target)
        state.get("revision", {}).pop(k, None)
        for target in targets:
            edge = self.outgoing[k][target]
            if "maxReturns" not in edge:
                continue
            if len(targets) != 1:
                raise ValueError("Ambiguous revision route")
            counts = state.setdefault("returns", {})
            key = f"{k}/{target}"
            if counts.get(key, 0) >= edge["maxReturns"]:
                raise ValueError("Graph return budget exhausted")
            counts[key] = counts.get(key, 0) + 1
            for node in self.descendants[target]:
                state["results"].pop(node, None)
                state.get("revision", {}).pop(node, None)
            state.setdefault("revision", {})[target] = {k: text}
            return
        state["results"][k] = {"text": text, "targets": targets}


def build_composition(
    members: list[dict],
    composition: dict,
    *,
    outputs: dict | None = None,
    seconds: float | None = None,
) -> GraphPlan | SwarmPlan:
    """Compile a saved roster and optionally check pinned schemas and runtime capacity."""
    roster = {m["id"]: m for m in members}
    if not 1 <= len(roster) == len(members) <= 32 or any(
        not m.get("description") for m in members
    ):
        raise ValueError("Expected distinct members with responsibilities")
    if composition["kind"] == "graph":
        return GraphPlan(roster, composition, outputs)
    if composition["kind"] == "swarm":
        return SwarmPlan(roster, composition, seconds)
    raise ValueError("Unknown composition")
