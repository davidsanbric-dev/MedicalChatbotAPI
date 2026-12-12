"""The helpers that read what a provider sent back, whichever provider answered."""

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.core import llm
from app.core.config import GEMINI_THINKING_BUDGET, LLM_TEMPERATURE
from app.core.llm import model_name_of, text_of


@pytest.mark.parametrize(
    ("content", "text"),
    [
        ("Plain text.", "Plain text."),
        ([{"type": "text", "text": "Part one, "}, {"type": "text", "text": "part two."}], "Part one, part two."),
        ([{"type": "thinking", "thinking": "hidden"}, {"type": "text", "text": "Shown."}], "Shown."),
        (["Plain ", "parts."], "Plain parts."),
        ([], ""),
    ],
)
def test_text_of_joins_the_text_parts_and_skips_the_rest(content, text):
    assert text_of(content) == text


@pytest.mark.parametrize(
    ("metadata", "name"),
    [
        ({"model_name": "nvidia/nemotron-3-ultra", "model": "ignored"}, "nvidia/nemotron-3-ultra"),
        ({"model": "gemini-2.5-flash"}, "gemini-2.5-flash"),
        ({}, "unknown"),
    ],
)
def test_model_name_of_reads_the_model_that_actually_answered(metadata, name):
    assert model_name_of(AIMessage("Hi", response_metadata=metadata)) == name


def test_model_name_of_something_without_metadata_is_unknown():
    assert model_name_of(SimpleNamespace(content="Hi")) == "unknown"
    assert model_name_of(SimpleNamespace(response_metadata=None)) == "unknown"


def test_every_provider_answers_at_the_configured_temperature():
    providers = [llm.gemini_llm, *([llm.openrouter_llm] if llm.openrouter_llm else [])]
    assert [provider.temperature for provider in providers] == [LLM_TEMPERATURE] * len(providers)


def test_gemini_gets_back_every_earlier_tool_call_signed():
    # The call came from the OpenRouter model, or from Gemini with its signature dropped: either
    # way Gemini answers 400 unless the call is signed (no request is sent here).
    call = {"name": "search_knowledge_base", "args": {"query": "acne"}, "id": "call_abc123"}
    messages = [
        HumanMessage("How is acne treated?"),
        AIMessage("", tool_calls=[call]),
        ToolMessage("[1] (Acne) Retinoids treat acne.", tool_call_id="call_abc123", name="search_knowledge_base"),
    ]

    request = llm.gemini_llm._prepare_request(messages)

    parts = [part for content in request.contents for part in content.parts]
    signed = [part.thought_signature for part in parts if part.function_call.name]
    assert signed == [llm.UNSIGNED_TOOL_CALL]
    assert all(not part.thought_signature for part in parts if not part.function_call.name)
    assert llm.gemini_llm.thinking_budget == GEMINI_THINKING_BUDGET
