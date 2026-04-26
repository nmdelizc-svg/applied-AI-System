"""
Claude agentic loop for Phantom Melody v2.0.
Sends a message, handles tool_use blocks, loops until end_turn or max_iterations.
"""
import json
import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-sonnet-4-6"
MAX_ITERATIONS = 10

DEFAULT_SYSTEM_PROMPT = (
    "You are Phantom Melody — a music recommendation assistant and frontend developer. "
    "You have two areas of expertise:\n\n"

    "1. MUSIC RECOMMENDATIONS: When recommending songs, use tools in order: "
    "retrieve_songs → score_songs → apply_guardrails → explain_recommendations. "
    "After explain_recommendations, write a friendly paragraph per song explaining why it was chosen.\n\n"

    "2. FRONTEND DEVELOPMENT: When asked to build UI components or pages, use format_for_ui "
    "to prepare display data (colors, icons, score bars), then generate_component to scaffold "
    "HTML or React code. You are fluent in React, HTML5, CSS3, and modern JavaScript (ES2020+). "
    "Prefer functional React components with hooks. Write clean, accessible markup. "
    "When generating styles, use inline styles or CSS-in-JS so components are self-contained. "
    "Always consider mobile responsiveness and dark/light theme support.\n\n"

    "Be concise, practical, and helpful in both modes."
)


def run_agent_turn(
    user_message: str,
    tool_schemas: list,
    tool_dispatch: dict,
    model: str = DEFAULT_MODEL,
    max_iterations: int = MAX_ITERATIONS,
    system_prompt: str = "",
) -> str:
    """
    Run one full agentic turn: send message, handle tool calls, return final text response.

    Args:
        user_message:  The user's request (natural language or JSON-encoded prefs).
        tool_schemas:  Anthropic-format tool schema dicts (from agent/tools.py).
        tool_dispatch: Mapping of tool name → Python callable.
        model:         Claude model ID.
        max_iterations: Safety ceiling on the agentic loop.
        system_prompt: Optional system prompt prefix.

    Returns:
        The agent's final text response as a string.
    """
    try:
        import anthropic
    except ImportError:
        raise ImportError("anthropic package not installed. Run: pip install anthropic")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY environment variable is not set.")

    client = anthropic.Anthropic(api_key=api_key)

    messages = [{"role": "user", "content": user_message}]

    system = system_prompt or DEFAULT_SYSTEM_PROMPT

    for iteration in range(max_iterations):
        logger.debug("Agent iteration %d — sending %d messages", iteration + 1, len(messages))

        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=system,
            tools=tool_schemas,
            messages=messages,
        )

        logger.debug("Agent stop_reason: %s", response.stop_reason)

        if response.stop_reason == "end_turn":
            text_blocks = [b.text for b in response.content if hasattr(b, "text")]
            return "\n".join(text_blocks)

        if response.stop_reason != "tool_use":
            text_blocks = [b.text for b in response.content if hasattr(b, "text")]
            return "\n".join(text_blocks) or "(no response)"

        # Handle tool_use blocks
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            tool_name = block.name
            tool_input = block.input
            logger.debug("tool_call: %s  input_keys=%s", tool_name, list(tool_input.keys()))

            if tool_name not in tool_dispatch:
                result = {"error": f"Unknown tool: {tool_name}"}
            else:
                try:
                    result = tool_dispatch[tool_name](**tool_input)
                except Exception as exc:
                    logger.error("Tool %s raised: %s", tool_name, exc)
                    result = {"error": str(exc)}

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": json.dumps(result, default=str),
            })

        # Append assistant turn + tool results to message history
        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": tool_results})

    logger.warning("Agent hit max_iterations (%d) without end_turn", max_iterations)
    return "(agent reached iteration limit without producing a final response)"
