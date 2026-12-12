import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, messages_from_dict
from pydantic import ValidationError

from app.core import prompts
from app.core.exceptions import GENERIC_MESSAGE, RetrievalError
from app.core.llm import final_answer, unwrap_json_answer
from app.dependencies import get_chat_service, get_insights_service
from app.domain import Passage
from app.main import app
from app.repositories import Candidate
from app.schemas import ChatRequest
from app.services import ChatService, RetrievalService, chat, retrieval
from tests.conftest import StubRetrievalService


@pytest.fixture
def client():
    yield TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides.clear()


@pytest.mark.parametrize(
    "body",
    [
        {"query": "   ", "session_id": "s"},
        {"query": "x" * 1001, "session_id": "s"},
        {"query": "How is acne treated?"},
    ],
)
def test_chat_request_rejects_empty_long_or_anonymous_questions(body):
    with pytest.raises(ValidationError):
        ChatRequest(**body)


def test_unwrap_json_answer():
    assert unwrap_json_answer('{"response": "Rest helps."}') == "Rest helps."
    assert unwrap_json_answer("Plain text.") == "Plain text."
    assert unwrap_json_answer("42") == "42"


def test_the_final_answer_loses_citation_markers_the_visitor_cant_use():
    assert final_answer("GERD occurs more than twice a week [1]. It can progress [2, 3].") == (
        "GERD occurs more than twice a week. It can progress."
    )
    assert final_answer('{"response": "Antacids help [1-2]."}') == "Antacids help."
    assert final_answer("- Antacids [1]\n- H2 blockers [2]") == "- Antacids\n- H2 blockers"
    assert final_answer("Take it more than twice a week.") == "Take it more than twice a week."


def chat_service(chat_histories, passages, rephrase, stream_answer):
    """A ChatService with fixed passages, and the two LLM steps replaced."""
    service = ChatService(StubRetrievalService(passages), chat_histories)
    service._rephrase = rephrase
    service._stream_answer = stream_answer
    return service


async def collect(service, request):
    return [event async for event in service.stream(request)]


@pytest.mark.anyio
async def test_a_turn_reports_each_stage_then_the_answer(chat_histories):
    async def rephrase(request):
        return "acne treatment"

    async def stream_answer(request, context):
        assert context == "(Acne) First passage.\n\n(Acne) Second passage."
        yield {"token": "Use "}
        yield {"answer": "Use retinoids."}

    passages = [Passage("First passage.", 0.9, 3.0, "Acne"), Passage("Second passage.", 0.8, 1.0, "Acne")]
    service = chat_service(chat_histories, passages, rephrase, stream_answer)

    events = await collect(service, ChatRequest(query="How is acne treated?", session_id="s"))

    assert events == [
        {"stage": "rephrasing"},
        {"stage": "retrieving"},
        {"stage": "found", "count": 2},
        {"token": "Use "},
        {"answer": "Use retinoids."},
    ]


@pytest.mark.anyio
async def test_an_off_topic_question_is_answered_without_context(chat_histories):
    contexts = []

    async def rephrase(request):
        return request.query

    async def stream_answer(request, context):
        contexts.append(context)
        yield {"answer": "I don't have that information."}

    service = chat_service(chat_histories, [], rephrase, stream_answer)

    events = await collect(service, ChatRequest(query="Who won the world cup?", session_id="s"))

    assert {"stage": "found", "count": 0} in events
    assert contexts == [prompts.NO_CONTEXT]


def test_search_keeps_the_top_passages_above_the_threshold(monkeypatch):
    rows = [Candidate(f"p{i}", 0.5, "Acne") for i in range(8)]
    scores = [-5.0, 4.0, 1.0, -1.9, 3.0, 2.0, 0.5, -2.0]
    class Documents:
        def nearest(self, vector, limit):
            return rows

    monkeypatch.setattr(retrieval, "embed_query", lambda query: [0.0])
    monkeypatch.setattr(retrieval, "relevance_scores", lambda query, passages: scores)

    selected = RetrievalService(Documents()).search("q")

    assert [p.content for p in selected] == ["p1", "p4", "p5", "p2", "p6"]  # top 5, best first


def test_stream_errors_reach_the_visitor_as_a_safe_event(client):
    class FailingChatService:
        async def stream(self, request):
            yield {"stage": "rephrasing"}
            raise RetrievalError("Couldn't search the knowledge base.")

    app.dependency_overrides[get_chat_service] = FailingChatService

    response = client.post("/chat/stream", json={"query": "q", "session_id": "s"})
    events = [json.loads(line.removeprefix("data: ")) for line in response.text.splitlines() if line]

    assert events == [{"stage": "rephrasing"}, {"error": "Couldn't search the knowledge base."}]


def test_unexpected_errors_hide_their_details(client):
    class BrokenInsightsService:
        def top_symptoms(self, limit):
            raise RuntimeError("connection to server at 10.0.0.5 failed")

    app.dependency_overrides[get_insights_service] = BrokenInsightsService

    response = client.get("/insights/top-symptoms")

    assert response.status_code == 500
    assert response.json() == {"detail": GENERIC_MESSAGE}


def test_top_n_is_bounded(client):
    assert client.get("/insights/top-symptoms?top_n=0").status_code == 422
    assert client.get("/insights/top-symptoms?top_n=101").status_code == 422


def test_the_streams_and_errors_are_documented(client):
    paths = client.get("/openapi.json").json()["paths"]
    for path in ("/chat/stream", "/agent/stream"):
        responses = paths[path]["post"]["responses"]
        assert "text/event-stream" in responses["200"]["content"]
        for status in ("429", "500"):
            assert list(responses[status]["content"]) == ["application/json"]
            assert responses[status]["content"]["application/json"]["schema"]["title"] == "ErrorResponse"
    assert paths["/agent/"]["post"]["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/AgentResponse"
    }


def scripted_chat_service(monkeypatch, chat_histories, *replies, passages=()):
    """A ChatService whose rephrase and answer chains run for real, on a fake model that
    streams `replies` in order a word at a time (no network)."""
    monkeypatch.setattr(chat, "llm", GenericFakeChatModel(messages=iter(AIMessage(r) for r in replies)))
    retrieval_service = RecordingRetrievalService(list(passages))
    return ChatService(retrieval_service, chat_histories), retrieval_service


class RecordingRetrievalService(StubRetrievalService):
    """StubRetrievalService that also records the questions it was asked."""

    def __init__(self, passages):
        super().__init__(passages)
        self.questions = []

    def search(self, query):
        self.questions.append(query)
        return super().search(query)


@pytest.mark.anyio
async def test_the_rephrased_question_loses_quotes_and_whitespace(monkeypatch, chat_histories):
    service, _ = scripted_chat_service(monkeypatch, chat_histories, '  "acne treatment"\n')

    question = await service._rephrase(ChatRequest(query="How do I treat acne?", session_id="s"))

    assert question == "acne treatment"


@pytest.mark.anyio
async def test_the_answer_streams_token_by_token_then_whole_and_is_saved(monkeypatch, chat_histories):
    service, _ = scripted_chat_service(monkeypatch, chat_histories, '{"response": "Rest helps."}')
    request = ChatRequest(query="How is a cold treated?", session_id="s")

    events = [event async for event in service._stream_answer(request, "Some passage.")]

    tokens = [event["token"] for event in events if "token" in event]
    assert len(tokens) > 1 and "".join(tokens) == '{"response": "Rest helps."}'
    assert events[-1] == {"answer": "Rest helps."}  # the JSON wrapper some models add is removed
    question, answer = messages_from_dict(chat_histories.histories["s"])  # read back as the next turn will
    assert isinstance(question, HumanMessage) and question.content == "How is a cold treated?"
    assert isinstance(answer, AIMessage) and answer.content == "Rest helps."  # saved as shown, without the wrapper


@pytest.mark.anyio
async def test_reply_collects_the_whole_turn_into_one_response(monkeypatch, chat_histories):
    passages = [Passage("Retinoids treat acne.", 0.9, 3.0)]
    service, retrieval_service = scripted_chat_service(
        monkeypatch, chat_histories, '"acne treatment"', "Use retinoids.", passages=passages
    )

    response = await service.reply(ChatRequest(query="How is acne treated?", session_id="s"))

    assert retrieval_service.questions == ["acne treatment"]
    assert response.response == "Use retinoids."
