"""
Agent loop tests using a mocked Anthropic client — no real API calls.
"""
import json
import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

pytest.importorskip("anthropic", reason="anthropic package not installed")


# ---------------------------------------------------------------------------
# Helpers to build mock response objects
# ---------------------------------------------------------------------------

class _MockTextBlock:
    type = "text"
    def __init__(self, text): self.text = text

class _MockToolUseBlock:
    type = "tool_use"
    def __init__(self, tool_id, name, input_data):
        self.id = tool_id
        self.name = name
        self.input = input_data

class _MockResponse:
    def __init__(self, stop_reason, content):
        self.stop_reason = stop_reason
        self.content = content


def _make_tool_response(tool_id, name, input_data):
    return _MockResponse("tool_use", [_MockToolUseBlock(tool_id, name, input_data)])

def _make_end_response(text):
    return _MockResponse("end_turn", [_MockTextBlock(text)])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_agent_returns_text_on_end_turn(monkeypatch):
    """Agent should return the text block when stop_reason is end_turn."""
    import agent.agent as agent_module

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")

    class MockClient:
        class messages:
            @staticmethod
            def create(**kwargs):
                return _make_end_response("Here are your recommendations!")

    monkeypatch.setattr(agent_module, "DEFAULT_MODEL", "mock-model")

    import anthropic as _anthropic
    monkeypatch.setattr(_anthropic, "Anthropic", lambda api_key=None: MockClient())

    result = agent_module.run_agent_turn(
        user_message="I like chill lofi",
        tool_schemas=[],
        tool_dispatch={},
    )
    assert result == "Here are your recommendations!"


def test_agent_calls_tool_and_continues(monkeypatch):
    """Agent should call a tool, get result, then produce final text."""
    import agent.agent as agent_module
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")

    call_count = {"n": 0}

    def mock_create(**kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return _make_tool_response("tool-1", "retrieve_songs", {"query": "chill"})
        return _make_end_response("Done!")

    class MockMessages:
        create = staticmethod(mock_create)

    class MockClient:
        messages = MockMessages()

    import anthropic as _anthropic
    monkeypatch.setattr(_anthropic, "Anthropic", lambda api_key=None: MockClient())

    tool_called = {"called": False}

    def fake_retrieve(query, **kwargs):
        tool_called["called"] = True
        return [{"id": 1, "title": "Test Song", "artist": "Test Artist"}]

    result = agent_module.run_agent_turn(
        user_message="Recommend something chill",
        tool_schemas=[{"name": "retrieve_songs", "description": "test", "input_schema": {}}],
        tool_dispatch={"retrieve_songs": fake_retrieve},
    )
    assert tool_called["called"]
    assert result == "Done!"


def test_agent_handles_unknown_tool_gracefully(monkeypatch):
    """Agent should return an error dict for unknown tool names, not raise."""
    import agent.agent as agent_module
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")

    call_count = {"n": 0}

    def mock_create(**kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return _make_tool_response("tool-1", "nonexistent_tool", {})
        return _make_end_response("Handled.")

    class MockMessages:
        create = staticmethod(mock_create)

    class MockClient:
        messages = MockMessages()

    import anthropic as _anthropic
    monkeypatch.setattr(_anthropic, "Anthropic", lambda api_key=None: MockClient())

    result = agent_module.run_agent_turn(
        user_message="test",
        tool_schemas=[],
        tool_dispatch={},
    )
    assert result == "Handled."


def test_agent_hits_max_iterations(monkeypatch):
    """Agent should return an iteration-limit message if loop never ends."""
    import agent.agent as agent_module
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")

    def mock_create(**kwargs):
        return _make_tool_response("tool-1", "retrieve_songs", {"query": "test"})

    class MockMessages:
        create = staticmethod(mock_create)

    class MockClient:
        messages = MockMessages()

    import anthropic as _anthropic
    monkeypatch.setattr(_anthropic, "Anthropic", lambda api_key=None: MockClient())

    result = agent_module.run_agent_turn(
        user_message="test",
        tool_schemas=[],
        tool_dispatch={"retrieve_songs": lambda query, **kw: []},
        max_iterations=3,
    )
    assert "iteration limit" in result


def test_agent_raises_without_api_key(monkeypatch):
    """Agent should raise EnvironmentError when ANTHROPIC_API_KEY is not set."""
    import agent.agent as agent_module
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(EnvironmentError, match="ANTHROPIC_API_KEY"):
        agent_module.run_agent_turn(
            user_message="test",
            tool_schemas=[],
            tool_dispatch={},
        )
