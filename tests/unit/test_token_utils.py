from importlib.util import find_spec

import pytest

from vv_llm.chat_clients import get_token_counts, get_message_token_counts


@pytest.mark.parametrize("model, module", [("gpt-4o", "tiktoken"), ("qwen-plus", "qwen_tokenizer"), ("deepseek-chat", "deepseek_tokenizer")])
def test_optional_tokenizers(model: str, module: str) -> None:
    if find_spec(module) is None:
        with pytest.raises(ModuleNotFoundError, match=r"vv-llm\[tokenizers\]") as error:
            get_token_counts("hello", model, use_token_server_first=False)
        assert error.value.name == module
        return
    if model == "gpt-4o":
        # The first tiktoken encoding lookup can download a vocabulary.
        return
    assert get_token_counts("hello", model, use_token_server_first=False) > 0


def test_empty_messages_need_no_tokenizer() -> None:
    assert get_message_token_counts([]) == 0


def test_qwen_model_changes_select_the_correct_vocabulary() -> None:
    pytest.importorskip("qwen_tokenizer")
    text = "中华人民共和国国务院"
    assert get_token_counts(text, "qwen-plus", use_token_server_first=False) == 3
    assert get_token_counts(text, "qwen3.5-27b", use_token_server_first=False) == 2
    assert get_token_counts(text, "qwen-plus", use_token_server_first=False) == 3
