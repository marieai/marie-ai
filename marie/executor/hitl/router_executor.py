"""Classify confidence for a downstream scheduler SWITCH."""

from typing import Any

from docarray import DocList
from docarray.documents import TextDoc

from marie.executor.marie_executor import MarieExecutor
from marie.query_planner.hitl import HitlRouterQueryDefinition
from marie.runtime import requests


def _matches(data: dict, rule: dict) -> bool:
    actual = data.get(rule["field"])
    condition = rule["condition"]
    if condition == "exists":
        return actual is not None
    if condition == "empty":
        return actual in (None, "", [])
    if condition == "equals":
        return actual == rule.get("value")
    try:
        value, threshold = float(actual), float(rule["value"])
    except (ValueError, TypeError, KeyError):
        return False
    return value > threshold if condition == "gt" else value < threshold


class HitlRouterExecutor(MarieExecutor):
    @requests(on=["/hitl/router", "/default"], response_schema=DocList[TextDoc])
    async def router(
        self, docs: DocList[TextDoc], parameters: dict[str, Any], **kwargs
    ):
        """Return the route for the confidence score and typed review policy."""
        spec = HitlRouterQueryDefinition.model_validate(
            parameters["payload"]["op_params"]["hitl"]
        )
        spec.validate_params()
        confidence = spec.params.get("confidence")
        data = spec.params.get("data") or {}
        if confidence is not None and (
            type(confidence) not in (int, float) or not 0 <= confidence <= 1
        ):
            raise ValueError("Confidence must be between zero and one")
        decision = "human_review"
        if confidence is not None and not any(
            _matches(data, rule) for rule in spec.always_review_if or []
        ):
            if confidence >= spec.auto_approve_threshold:
                decision = "auto_approve"
            elif (
                confidence < spec.human_review_threshold
                and spec.below_threshold_action == "reject"
            ):
                decision = "reject"
        return {"job_output": {"routing_decision": decision, "confidence": confidence}}
