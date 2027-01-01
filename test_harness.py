from harness import AssistantTurn, Harness, Tool, ToolCall
from main import FakeModel, add_tool

def test_harness_executes_tool_and_returns_text() -> None:
    model = FakeModel([
        AssistantTurn(
            text=None,
            tool_calls=[ToolCall(id="1", name="add", arguments={"a": 2, "b": 3})],
        ),
        AssistantTurn(text="The sum is 5."),
    ])
    harness = Harness(model=model, tools={"add": add_tool})

    result = harness.run("You are helpful.", "What is 2 + 3?")

    assert result == "The sum is 5."
