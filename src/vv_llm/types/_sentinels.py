from ._anthropic import AnthropicNotGiven
from openai._types import NotGiven as OpenAINotGiven

NotGiven = AnthropicNotGiven | OpenAINotGiven
