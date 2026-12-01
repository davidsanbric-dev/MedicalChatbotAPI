"""The domain rules on their own: no database, model or framework."""

import pytest

from app.domain import (
    TOP_N,
    Handoff,
    Passage,
    Source,
    Turn,
    Urgency,
    emergency_advice,
    is_emergency,
    most_shared,
    select_relevant,
)


@pytest.mark.parametrize(
    "message",
    ["I've been thinking about ending my life", "I want to kill myself", "Mi hijo está inconsciente", "No puedo respirar"],
)
def test_emergency_wording_is_recognized(message):
    assert is_emergency(message)


@pytest.mark.parametrize("message", ["My chest feels congested from a cold", "How long does the flu last?"])
def test_ordinary_questions_are_not_emergencies(message):
    assert not is_emergency(message)


@pytest.mark.parametrize(
    ("message", "spanish"),
    [
        ("I have chest pain", False),
        ("I want to kill myself", False),
        ("dolor de pecho", True),
        ("Creo que es una sobredosis", True),
        ("Ayuda, mi papá está inconsciente", True),
    ],
)
def test_the_safety_advice_follows_the_visitors_language(message, spanish):
    advice = emergency_advice(message, "abc123")
    assert ("123 en Colombia" in advice) is spanish
    assert ("123 in Colombia" in advice) is not spanish
    assert "abc123" in advice


def test_only_relevant_passages_are_selected_best_first():
    ranked = [Passage("a", 0.5, 3.0), Passage("b", 0.9, -1.0), Passage("c", 0.7, -4.0)]
    assert [p.content for p in select_relevant(ranked)] == ["a", "b"]
    assert [p.content for p in select_relevant(ranked, threshold=0.0)] == ["a"]
    assert select_relevant(ranked, threshold=3.0) == []  # the threshold itself is not relevant


def test_at_most_top_n_passages_are_selected():
    ranked = [Passage(str(i), 0.5, 1.0) for i in range(TOP_N + 3)]
    assert len(select_relevant(ranked)) == TOP_N


def test_a_handoff_is_identified_by_its_id():
    first = Handoff("s", Urgency.ROUTINE, "Wants a refill.", "refill please")
    same_id = Handoff("other", Urgency.URGENT, "Changed.", "...", id=first.id)
    assert first == same_id
    assert first != Handoff("s", Urgency.ROUTINE, "Wants a refill.", "refill please")


def test_the_emergency_handoff_is_marked_emergency():
    handoff = Handoff.for_emergency("s", "chest pain")
    assert handoff.urgency is Urgency.EMERGENCY and handoff.last_message == "chest pain"


def test_symptoms_are_ranked_by_how_many_conditions_list_them():
    blocks = [
        ["Symptoms", ["Fever", " Cough ", "Fever"]],  # repeated within one condition: counted once
        ["Symptoms", ["Cough", "Rash", ""]],
        ["Symptoms", "not a list"],  # malformed records are skipped
        None,
    ]
    assert most_shared(blocks, limit=10) == [("Cough", 2), ("Fever", 1), ("Rash", 1)]
    assert most_shared(blocks, limit=1) == [("Cough", 2)]


def test_a_turn_keeps_each_source_page_once_in_the_order_found():
    acne, rosacea = "https://example.com/acne", "https://example.com/rosacea"
    turn = Turn("s", "acne?")
    turn.add_sources([Passage("a", 0.9, 1.0, "Acne", acne), Passage("b", 0.8, 1.0, "Rosacea", rosacea), Passage("c", 0.7, 1.0, "Acne", acne)])
    turn.add_sources([Passage("d", 0.6, 1.0), Passage("e", 0.5, 1.0, "Eczema"), Passage("f", 0.4, 1.0, "Rosacea", rosacea)])
    # Passages without a condition are skipped; a page without a saved address keeps url=None.
    assert turn.sources == [Source("Acne", acne), Source("Rosacea", rosacea), Source("Eczema")]


@pytest.mark.parametrize("conditions", [None, []])  # list_conditions didn't run, or returned nothing
def test_a_turns_memory_is_its_answer_when_no_conditions_were_listed(conditions):
    turn = Turn("s", "acne?", answer="Acne is a skin condition.", conditions=conditions)
    assert turn.memory == "Acne is a skin condition."


def test_a_turns_memory_keeps_the_listed_conditions_for_follow_ups():
    turn = Turn("s", "what do you cover?", answer="Here they are:", conditions=["Acne", "Asthma"])
    assert turn.memory == "Here they are:\n\nAcne, Asthma"
