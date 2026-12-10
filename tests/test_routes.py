"""The HTTP routes: each one hands the request to its service and returns what the service
says, in the documented shape. Services are replaced (app.dependency_overrides), and so is
the shared rate limiter, so these tests use none of its quota."""

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.dependencies import get_agent_service, get_chat_service, get_insights_service
from app.main import app
from app.routes.rate_limit import limit_chat
from app.schemas import AgentResponse, ChatResponse


class StubChatService:
    def __init__(self):
        self.requests = []

    async def reply(self, request):
        self.requests.append(request)
        return ChatResponse(response=f"About {request.query}.")


class StubAgentService:
    async def reply(self, request):
        return AgentResponse(
            response="Retinoids help.",
            sources=[{"name": "Acne", "url": "https://example.org/acne"}],
            tools=[{"name": "search_knowledge_base", "args": {"query": "acne treatment"}}],
        )


class StubInsightsService:
    def condition_names(self):
        return ["Acne", "Asthma"]


@pytest.fixture
def client():
    app.dependency_overrides[limit_chat] = lambda: None
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_chat_answers_the_question_in_one_response(client):
    chat_service = StubChatService()
    app.dependency_overrides[get_chat_service] = lambda: chat_service

    response = client.post("/chat/", json={"query": "  acne  ", "session_id": "s"})

    assert response.status_code == 200
    assert response.json() == {"response": "About acne."}
    assert chat_service.requests[0].query == "acne"  # validated and trimmed before the service sees it


def test_chat_rejects_an_invalid_request_before_the_service(client):
    chat_service = StubChatService()
    app.dependency_overrides[get_chat_service] = lambda: chat_service

    response = client.post("/chat/", json={"query": "acne"})  # no session_id

    assert response.status_code == 422
    assert chat_service.requests == []


def test_agent_returns_the_answer_sources_and_tools(client):
    app.dependency_overrides[get_agent_service] = StubAgentService

    response = client.post("/agent/", json={"query": "How is acne treated?", "session_id": "s"})

    assert response.status_code == 200
    assert response.json() == {
        "response": "Retinoids help.",
        "sources": [{"name": "Acne", "url": "https://example.org/acne"}],
        "tools": [{"name": "search_knowledge_base", "args": {"query": "acne treatment"}}],
        "handoff": None,
        "conditions": None,
    }


def test_condition_names(client):
    app.dependency_overrides[get_insights_service] = StubInsightsService

    response = client.get("/insights/condition-names")

    assert response.status_code == 200
    assert response.json() == ["Acne", "Asthma"]


def test_only_the_chat_and_agent_routes_are_rate_limited(client):
    def limit_reached():
        raise HTTPException(status_code=429, detail="Too many questions.", headers={"Retry-After": "30"})

    app.dependency_overrides[limit_chat] = limit_reached
    app.dependency_overrides[get_chat_service] = StubChatService
    app.dependency_overrides[get_agent_service] = StubAgentService
    app.dependency_overrides[get_insights_service] = StubInsightsService
    body = {"query": "acne", "session_id": "s"}

    for path in ("/chat/", "/chat/stream", "/agent/", "/agent/stream"):
        response = client.post(path, json=body)
        assert response.status_code == 429, path
        assert response.json() == {"detail": "Too many questions."}
        assert response.headers["Retry-After"] == "30"
    assert client.get("/insights/condition-names").status_code == 200
    assert client.get("/health").status_code == 200
