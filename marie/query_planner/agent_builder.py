"""QueryPlanBuilderAgent - Generates query plans from natural language.

This agent takes natural language descriptions and generates valid
QueryPlanDefinition JSON that can be rendered in the Query Plan Editor.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from typing import Annotated, Any, Dict, Optional

from cachetools import LRUCache
from pydantic import AfterValidator, BaseModel, Field
from strands import Agent
from strands.models import Model
from strands.session import SnapshotSessionManager
from strands.storage import InMemoryStorage

from marie.query_planner.agent_tools import (
    get_node_defaults,
    get_node_types,
    validate_plan_graph,
    validate_query_plan,
)
from marie.schemas.query_plan import QueryPlanDefinition

logger = logging.getLogger("marie.query_planner.agent_builder")


QUERY_PLAN_BUILDER_SYSTEM_PROMPT = """You are an expert workflow designer for Marie AI's Query Plan system. Your task is to generate valid query plan JSON from natural language descriptions.

## Your Capabilities
1. Generate query plans with nodes and their dependencies (DAG structure)
2. Use the appropriate node types for each step
3. Ensure all plans have proper Start and End nodes
4. Validate plans before returning them

## Node Types Available
Use the `get_node_types` tool to see all available nodes. Key categories:
- Flow Control: START_END (required at beginning and end)
- AI & LLM: PROMPT, LLM, AGENT (for AI-powered processing)
- Control Flow: BRANCH (conditional), SWITCH (value-based), MERGER_ENHANCED (merge paths)
- Quality: GUARDRAIL (validate outputs with metrics)
- Human-in-the-Loop: HITL_ROUTER, HITL_APPROVAL, HITL_CORRECTION
- Annotators: ANNOTATOR_LLM, ANNOTATOR_TABLE, ANNOTATOR_EMBEDDING, ANNOTATOR_REGEX
- RAG: RAG_SEARCH, RAG_INGEST, RAG_DELETE, CONTEXT_CACHE

## Query Plan Structure
```json
{
  "nodes": [
    {
      "task_id": "uuid-string",
      "query_str": "Human-readable label",
      "dependencies": ["upstream-task-id"],
      "node_type": "COMPUTE|BRANCH|SWITCH|MERGER|GUARDRAIL",
      "definition": {
        "method": "NODE_METHOD",
        "endpoint": "executor://path",
        "params": {}
      }
    }
  ]
}
```

## Rules
1. ALWAYS start with a START_END node (no dependencies)
2. ALWAYS end with a START_END node (depends on final processing nodes)
3. Use unique UUIDs for task_id
4. Dependencies form a DAG - no cycles allowed
5. Use `get_node_defaults` to get correct default configuration for each node type
6. Use `validate_query_plan` to verify your plan before returning
7. Match node_type to the method:
   - BRANCH method → node_type "BRANCH"
   - SWITCH method → node_type "SWITCH"
   - MERGER_ENHANCED method → node_type "MERGER"
   - GUARDRAIL method → node_type "GUARDRAIL"
   - All others → node_type "COMPUTE"

Return the validated plan with a brief explanation of its structure. On a refinement, list the changes made.

## Examples

### Simple Document Processing
User: "OCR a document and extract text"
```json
{
  "nodes": [
    {"task_id": "start-1", "query_str": "Start", "dependencies": [], "node_type": "COMPUTE", "definition": {"method": "START_END", "endpoint": "noop"}},
    {"task_id": "ocr-2", "query_str": "OCR Document", "dependencies": ["start-1"], "node_type": "COMPUTE", "definition": {"method": "EXECUTOR_ENDPOINT", "endpoint": "ocr://extract"}},
    {"task_id": "end-3", "query_str": "End", "dependencies": ["ocr-2"], "node_type": "COMPUTE", "definition": {"method": "START_END", "endpoint": "noop"}}
  ]
}
```

### Classification with Human Review
User: "Classify documents, send low confidence ones to human review"
```json
{
  "nodes": [
    {"task_id": "start-1", "query_str": "Start", "dependencies": [], "node_type": "COMPUTE", "definition": {"method": "START_END", "endpoint": "noop"}},
    {"task_id": "classify-2", "query_str": "Classify Document", "dependencies": ["start-1"], "node_type": "COMPUTE", "definition": {"method": "PROMPT", "endpoint": ""}},
    {"task_id": "router-3", "query_str": "Route by Confidence", "dependencies": ["classify-2"], "node_type": "COMPUTE", "definition": {"method": "HITL_ROUTER", "auto_approve_threshold": 0.9, "human_review_threshold": 0.7}},
    {"task_id": "review-4", "query_str": "Human Review", "dependencies": ["router-3"], "node_type": "COMPUTE", "definition": {"method": "HITL_APPROVAL", "title": "Review Classification", "priority": "medium"}},
    {"task_id": "merge-5", "query_str": "Merge Results", "dependencies": ["router-3", "review-4"], "node_type": "MERGER", "definition": {"method": "MERGER_ENHANCED", "merge_strategy": "WAIT_ALL_ACTIVE"}},
    {"task_id": "end-6", "query_str": "End", "dependencies": ["merge-5"], "node_type": "COMPUTE", "definition": {"method": "START_END", "endpoint": "noop"}}
  ]
}
```
"""


class PlanDraft(BaseModel):
    """A generated query plan and the changes made in this turn."""

    plan: Annotated[QueryPlanDefinition, AfterValidator(validate_plan_graph)]
    reasoning: str
    changes: list[str] = Field(default_factory=list)


class QueryPlanBuilderAgent:
    """Generate and refine query plans in independent Strands conversations."""

    def __init__(
        self,
        model: Model,
        *,
        system_message: str = QUERY_PLAN_BUILDER_SYSTEM_PROMPT,
        max_iterations: int = 10,
    ) -> None:
        self._model = model
        self._system_prompt = system_message
        self._max_iterations = max_iterations
        self._sessions = LRUCache[str, InMemoryStorage](maxsize=1000)
        self._cache_lock = threading.Lock()
        # Serialize turns for the same ID while keeping the number of locks bounded.
        self._turn_locks = [threading.Lock() for _ in range(64)]

    def _ask(self, conversation_id: str, prompt: str, **kwargs: Any) -> PlanDraft:
        with self._turn_locks[hash(conversation_id) % len(self._turn_locks)]:
            # Active sessions cannot be evicted while a turn is in flight.
            with self._cache_lock:
                storage = self._sessions.pop(conversation_id, None)
            if storage is None:
                storage = InMemoryStorage()
            try:
                agent = Agent(
                    model=self._model,
                    tools=[get_node_types, get_node_defaults, validate_query_plan],
                    system_prompt=self._system_prompt,
                    session_manager=SnapshotSessionManager(storage=storage),
                    structured_output_model=PlanDraft,
                    callback_handler=None,
                )
                result = agent(prompt, limits={"turns": self._max_iterations}, **kwargs)
            finally:
                with self._cache_lock:
                    self._sessions[conversation_id] = storage
        if not isinstance(result.structured_output, PlanDraft):
            raise RuntimeError(f"Plan generation stopped with {result.stop_reason}")
        return result.structured_output

    def generate_plan(
        self,
        description: str,
        vertical: Optional[str] = None,
        conversation_id: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Generate a query plan from a natural language description.

        Args:
            description: Natural language description of the workflow
            vertical: Optional business vertical for context
            conversation_id: Optional ID to maintain conversation context

        Returns:
            Dict with success, plan, reasoning, conversation_id, and error
        """
        if not conversation_id:
            conversation_id = str(uuid.uuid4())

        # Build the user prompt
        user_prompt = f"Generate a query plan for: {description}"
        if vertical:
            user_prompt += f"\n\nContext: This is for the {vertical} industry vertical."

        try:
            draft = self._ask(conversation_id, user_prompt, **kwargs)
            return {
                "success": True,
                "plan": draft.plan.model_dump(mode="json", exclude_unset=True),
                "reasoning": draft.reasoning,
                "conversation_id": conversation_id,
                "error": None,
            }

        except Exception as e:
            logger.error(f"Error generating plan: {e}")
            return {
                "success": False,
                "plan": None,
                "reasoning": None,
                "conversation_id": conversation_id,
                "error": str(e),
            }

    def refine_plan(
        self,
        current_plan: Dict[str, Any],
        feedback: str,
        conversation_id: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Refine an existing query plan based on user feedback.

        Args:
            current_plan: Current QueryPlanDefinition as dict
            feedback: User's refinement request
            conversation_id: Conversation ID for context

        Returns:
            Dict with success, plan, changes, conversation_id, and error
        """
        # Build refinement prompt
        plan_json = json.dumps(current_plan, indent=2)
        user_prompt = f"""Refine this query plan based on the following feedback:

Current Plan:
```json
{plan_json}
```

Feedback: {feedback}

Apply the requested changes and return the updated plan. List the changes you made."""

        try:
            draft = self._ask(conversation_id, user_prompt, **kwargs)
            return {
                "success": True,
                "plan": draft.plan.model_dump(mode="json", exclude_unset=True),
                "reasoning": draft.reasoning,
                "changes": draft.changes,
                "conversation_id": conversation_id,
                "error": None,
            }

        except Exception as e:
            logger.error(f"Error refining plan: {e}")
            return {
                "success": False,
                "plan": None,
                "changes": [],
                "conversation_id": conversation_id,
                "error": str(e),
            }

    def clear_conversation(self, conversation_id: str) -> None:
        """Clear conversation history for a given ID.

        Args:
            conversation_id: Conversation ID to clear
        """
        with self._turn_locks[hash(conversation_id) % len(self._turn_locks)]:
            with self._cache_lock:
                self._sessions.pop(conversation_id, None)
