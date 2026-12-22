"""Public request types for the subset of the Messages API used by vv-llm."""

from enum import Enum
from typing import Literal, NotRequired, TypedDict


class AnthropicNotGiven(Enum):
    NOT_GIVEN = 0

    def __bool__(self) -> bool:
        return False


ANTHROPIC_NOT_GIVEN = AnthropicNotGiven.NOT_GIVEN


class AnthropicToolParam(TypedDict):
    name: str
    input_schema: dict[str, object]
    description: NotRequired[str]
    cache_control: NotRequired[dict[str, object]]
    strict: NotRequired[bool]


class AnthropicToolChoice(TypedDict):
    type: Literal["auto", "any", "tool", "none"]
    name: NotRequired[str]
    disable_parallel_tool_use: NotRequired[bool]


class ThinkingConfigEnabledParam(TypedDict):
    type: Literal["enabled"]
    budget_tokens: int
    display: NotRequired[Literal["summarized", "omitted"]]


class _ThinkingMode(TypedDict):
    type: Literal["disabled", "adaptive"]
    display: NotRequired[Literal["summarized", "omitted"]]


ThinkingConfigParam = ThinkingConfigEnabledParam | _ThinkingMode


__all__ = ["AnthropicNotGiven", "ANTHROPIC_NOT_GIVEN", "AnthropicToolParam", "ThinkingConfigParam", "ThinkingConfigEnabledParam", "AnthropicToolChoice"]
