from typing import Any

from harness import AssistantTurn, Harness, Message, Tool, ToolCall

# --- A scripted fake model for testing ---

class FakeModel:
    def __init__(self, turns: list[AssistantTurn]) -> None:
        self._turns = iter(turns)

    def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
    ) -> AssistantTurn:
        return next(self._turns)

# --- A tool ---

def add(a: int, b: int) -> str:
    return str(a + b)

add_tool = Tool(
    name="add",
    description="Add two integers and return the sum.",
    parameters={
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"type": "integer"},
        },
        "required": ["a", "b"],
    },
    run=add,
)

# --- Wire it up ---

if __name__ == "__main__":
    model = FakeModel([
        # First turn: model asks to call the tool
        AssistantTurn(
            text=None,
            tool_calls=[ToolCall(id="1", name="add", arguments={"a": 2, "b": 3})],
        ),
        # Second turn: model gives the final answer
        AssistantTurn(text="The sum is 5."),
    ])

    harness = Harness(model=model, tools={"add": add_tool})
    print(harness.run("You are a helpful assistant.", "What is 2 + 3?"))
