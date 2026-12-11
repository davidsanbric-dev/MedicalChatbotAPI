"""What the model reads (app/core/prompts.py): the passages written the same way for the chat and
the agent, the grounding rules both carry, and the order of the chat's prompt."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.core import prompts
from app.domain import Passage

GERD = Passage("Options for treatment may include:\n- Antacids", 0.8, 7.2, "Acid reflux & GERD")
ORPHAN = Passage("A passage whose page is gone.", 0.5, 1.0)


def test_passages_are_numbered_and_labelled_with_their_condition():
    assert prompts.numbered_passages([GERD, ORPHAN]) == (
        "[1] (Acid reflux & GERD) Options for treatment may include:\n- Antacids\n\n"
        "[2] (unknown condition) A passage whose page is gone."
    )


def test_the_chat_and_the_agent_read_the_same_passages():
    numbered = prompts.numbered_passages([GERD])
    assert prompts.answer_context([GERD]) == numbered
    assert prompts.search_results([GERD]) == f"{prompts.SEARCH_RESULTS_HEADER}\n\n{numbered}"


def test_without_passages_both_say_so_and_the_agent_is_told_not_to_improvise():
    assert prompts.answer_context([]) == prompts.NO_CONTEXT
    assert prompts.search_results([]) == prompts.NO_SEARCH_RESULTS
    assert "Don't answer from your own knowledge" in prompts.NO_SEARCH_RESULTS


def test_both_system_prompts_carry_the_same_grounding_rules():
    system = prompts.ANSWER_PROMPT.format_messages(conversation_history=[], context="c", input="q")[0]
    assert isinstance(system, SystemMessage) and prompts.GROUNDING_RULES in system.content
    assert prompts.GROUNDING_RULES in prompts.AGENT_SYSTEM_PROMPT


def test_the_chat_reads_the_visitors_own_words_last_and_the_rules_around_the_passages():
    history = [HumanMessage("What is GERD?"), AIMessage("Acid reflux more than twice a week.")]

    system, *rest = prompts.ANSWER_PROMPT.format_messages(
        conversation_history=history, context=prompts.answer_context([GERD]), input="¿Y el tratamiento?"
    )

    # Models answering without reasoning reply in the language of what they read last.
    assert rest == [*history, HumanMessage("¿Y el tratamiento?")]
    order = [prompts.GROUNDING_RULES, "[1] (Acid reflux & GERD) Options", "Use only these passages", "Respond in English by default"]
    positions = [system.content.index(part) for part in order]
    assert positions == sorted(positions)
