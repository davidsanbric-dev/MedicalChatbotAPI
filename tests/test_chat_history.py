"""PostgresChatHistory: the session's messages through the repository, with failures turned
into ChatHistoryError, whose message is safe to show the visitor."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.core.exceptions import ChatHistoryError, public_message
from app.repositories import PostgresChatHistory


class BrokenRepository:
    """A repository whose database is unreachable."""

    def load(self, session_id):
        raise OSError("connection to server at 10.0.0.5 failed")

    def save(self, session_id, history):
        raise OSError("connection to server at 10.0.0.5 failed")


class ReadOnlyRepository:
    """Loads an empty history but can't write it."""

    def load(self, session_id):
        return []

    def save(self, session_id, history):
        raise OSError("could not write to the database")


def test_new_messages_are_added_to_the_stored_ones(chat_histories):
    history = PostgresChatHistory("s", chat_histories)
    history.add_messages([HumanMessage("Hi"), AIMessage("Hello.")])

    history.add_messages([HumanMessage("What is acne?")])

    assert [message.content for message in PostgresChatHistory("s", chat_histories).messages] == [
        "Hi",
        "Hello.",
        "What is acne?",
    ]


def test_a_failed_load_becomes_a_safe_error():
    with pytest.raises(ChatHistoryError) as raised:
        _ = PostgresChatHistory("s", BrokenRepository()).messages

    assert public_message(raised.value) == "Couldn't load this conversation. Please start a new chat."
    assert isinstance(raised.value.__cause__, OSError)  # kept for the log, not shown


def test_a_failed_save_becomes_a_safe_error():
    with pytest.raises(ChatHistoryError) as raised:
        PostgresChatHistory("s", ReadOnlyRepository()).add_messages([HumanMessage("Hi")])

    assert public_message(raised.value) == "Couldn't save this conversation. Please try again."
    assert "database" not in str(raised.value)


def test_clear_empties_the_session(chat_histories):
    history = PostgresChatHistory("s", chat_histories)
    history.add_messages([HumanMessage("Hi")])

    history.clear()

    assert history.messages == []
