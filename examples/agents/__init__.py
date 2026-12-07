"""Marie Agent Examples.

These examples use Strands agents for document understanding and assistant tasks.
Set OPENAI_API_KEY for model access. Set OPENAI_BASE_URL for an OpenAI-compatible
endpoint and select its model with --model.

Examples:
    - agent_simple.py: Simple starter template with basic tools
    - agent_assistant.py: Full-featured assistant with real tools
    - planning_agent.py: Multi-step planning agent with tool orchestration
    - multi_agent_router.py: Router that delegates to specialized agents
    - document_review_workflow.py: Routed, concurrent, debate-style workflow
    - vision_document_agent.py: Vision-language agent for document analysis
    - document_agent.py: Document processing with Marie API

Run any example without arguments to see usage:
    python agent_simple.py
    python agent_assistant.py
"""
