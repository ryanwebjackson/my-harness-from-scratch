from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

# --- Core types ---

@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]  # untrusted, straight from the model

@dataclass
class ToolResult:
    call_id: str
    content: str
    is_error: bool = False

@dataclass
class AssistantTurn:
    text: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)

Message = dict[str, Any]  # provider-shaped; tighten later if you want

class Model(Protocol):
    def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
    ) -> AssistantTurn: ...

@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema
    run: Callable[..., str]

    def to_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

# --- The loop ---

@dataclass
class Harness:
    model: Model
    tools: dict[str, Tool]
    max_steps: int = 25

    def run(self, system: str, task: str) -> str:
        messages: list[Message] = [
            {"role": "system", "content": system},
            {"role": "user", "content": task},
        ]
        schemas = [t.to_schema() for t in self.tools.values()]

        for step in range(self.max_steps):
            turn = self.model.complete(messages, schemas)
            messages.append({"role": "assistant", "content": turn})

            if not turn.tool_calls:
                return turn.text or ""

            for call in turn.tool_calls:
                result = self._execute(call)
                messages.append({"role": "tool", "content": result})

        raise RuntimeError(f"Exceeded {self.max_steps} steps")

    def _execute(self, call: ToolCall) -> ToolResult:
        tool = self.tools.get(call.name)
        if tool is None:
            return ToolResult(call.id, f"Unknown tool: {call.name}", is_error=True)
        try:
            return ToolResult(call.id, tool.run(**call.arguments))
        except Exception as e:
            # Feed the error back so the model can self-correct
            return ToolResult(call.id, f"{type(e).__name__}: {e}", is_error=True)
