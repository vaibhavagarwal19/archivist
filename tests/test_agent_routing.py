"""Tests for the agent's deterministic routing layer.

The LangGraph agent asks an LLM to classify intent and plan tool calls, but
every one of those decisions has a deterministic fallback for when the model
is unavailable or returns unparseable output. Those fallbacks are pure
functions, so they are tested here without touching the network.
"""
import inspect

import pytest

from app.schemas.chat import PlannedStep
from app.services.langgraph_agent import AgentState, LangGraphAgentService

heuristic_intent = LangGraphAgentService._heuristic_intent
heuristic_should_retrieve = LangGraphAgentService._heuristic_should_retrieve
requires_specific_document = LangGraphAgentService._requires_specific_document
fallback_plan = LangGraphAgentService._fallback_plan


@pytest.mark.parametrize(
    "query,expected",
    [
        ("hello", "greeting"),
        ("Hi", "greeting"),
        ("good morning", "greeting"),
        ("summarize the meeting notes", "summarization"),
        ("give me the minutes of meeting", "summarization"),
        ("generate report for leadership", "reporting"),
        ("send me a weekly update", "reporting"),
        ("create ticket for the payroll bug", "workflow"),
        ("notify the ops team", "workflow"),
        ("escalate this incident", "workflow"),
        ("what does the handbook say about leave?", "knowledge_lookup"),
        ("check the policy document", "knowledge_lookup"),
        ("what is the capital of France", "general_chat"),
    ],
)
def test_heuristic_intent_classification(query: str, expected: str):
    assert heuristic_intent(query) == expected


def test_greeting_requires_exact_match_not_substring():
    """'hi' is a greeting; a sentence that merely contains it is not."""
    assert heuristic_intent("hi") == "greeting"
    assert heuristic_intent("which vendor did we hire for this?") != "greeting"


@pytest.mark.parametrize(
    "intent,expected",
    [
        ("knowledge_lookup", True),
        ("reporting", True),
        ("summarization", True),
        ("workflow", False),
    ],
)
def test_retrieval_decision_follows_intent(intent: str, expected: bool):
    assert heuristic_should_retrieve("any query", intent) is expected


def test_general_chat_retrieves_only_on_document_signals():
    assert heuristic_should_retrieve("what does the uploaded file say", "general_chat") is True
    assert heuristic_should_retrieve("tell me a joke", "general_chat") is False


@pytest.mark.parametrize(
    "query,expected",
    [
        ("summarize the uploaded document", True),
        ("what does this document say", True),
        ("pull details from the uploaded file", True),
        ("summarize our hiring process", False),
    ],
)
def test_specific_document_detection(query: str, expected: bool):
    assert requires_specific_document(query) is expected


def test_workflow_fallback_plans_ticket_and_email_steps():
    state = AgentState(
        query="Escalate the payroll incident and notify the ops team by email",
        intent="workflow",
    )
    plan = fallback_plan(state)

    assert plan.should_execute_tools is True
    tool_names = [step.tool_name for step in plan.steps]
    assert tool_names == ["get_data", "create_ticket", "send_email"]
    assert all(step.rationale for step in plan.steps), "each step should explain itself"


def test_workflow_fallback_omits_unrequested_steps():
    state = AgentState(query="look up our current headcount", intent="workflow")
    plan = fallback_plan(state)
    assert [step.tool_name for step in plan.steps] == ["get_data"]


def test_reporting_fallback_plans_a_report():
    state = AgentState(query="build a weekly ops report", intent="reporting")
    plan = fallback_plan(state)
    assert [step.tool_name for step in plan.steps] == ["generate_report"]


def test_summarization_fallback_plans_a_summary():
    state = AgentState(query="summarize these notes", intent="summarization")
    plan = fallback_plan(state)
    assert [step.tool_name for step in plan.steps] == ["summarize_meeting"]


def test_general_chat_fallback_plans_no_tools():
    state = AgentState(query="what is our mission", intent="general_chat")
    plan = fallback_plan(state)
    assert plan.should_execute_tools is False
    assert plan.steps == []


def test_fallback_prefers_document_brief_over_raw_query():
    """Retrieved context should feed the report prompt, not the bare question."""
    state = AgentState(
        query="summarize it",
        intent="reporting",
        document_brief="Q3 hiring stalled on two open roles.",
    )
    plan = fallback_plan(state)
    assert "hiring stalled" in plan.steps[0].args["prompt"]


def test_fallback_falls_back_to_context_then_query():
    with_context = AgentState(
        query="summarize it", intent="summarization", context=["Retrieved chunk about payroll."]
    )
    assert "payroll" in fallback_plan(with_context).steps[0].args["meeting_notes"]

    bare = AgentState(query="summarize this text", intent="summarization")
    assert fallback_plan(bare).steps[0].args["meeting_notes"] == "summarize this text"


class TestResponseComposition:
    """Tool execution must feed the response node, not terminate the graph.

    Regression: _execute_actions_node used to write a bullet list of raw tool
    output straight into `answer` and end the run, so any request that touched
    a tool returned "Executed 1 planned workflow step(s)." and threw away the
    retrieved context.
    """

    def test_executed_tools_do_not_short_circuit_the_answer(self, monkeypatch):
        import asyncio

        from app.schemas.chat import ToolCallRecord
        from app.services.langgraph_agent import LangGraphAgentService

        service = LangGraphAgentService.__new__(LangGraphAgentService)

        async def fake_step(self, state, step):
            return ToolCallRecord(name=step.tool_name, args={}, output="Ticket #7 created.")

        monkeypatch.setattr(LangGraphAgentService, "_execute_tool_step", fake_step)

        state = AgentState(
            query="open a ticket",
            intent="workflow",
            plan=[PlannedStep(tool_name="create_ticket", args={}, rationale="because")],
        )
        result = asyncio.run(LangGraphAgentService._execute_actions_node(service, state))

        assert "answer" not in result, "execute_actions must leave the reply to the response node"
        assert "Ticket #7 created." in result["tool_summary"]
        assert [call.name for call in result["tool_calls"]] == ["create_ticket"]

    def test_graph_routes_executed_actions_into_respond(self):
        from app.services.langgraph_agent import LangGraphAgentService

        source = inspect.getsource(LangGraphAgentService._build_graph)
        assert 'graph.add_edge("execute_actions", "respond")' in source
        assert 'graph.add_edge("execute_actions", END)' not in source


class TestGreetingShortCircuit:
    def test_greeting_routes_directly_to_respond(self):
        assert LangGraphAgentService._route_after_intent(AgentState(query="hi", intent="greeting")) == "respond"
        assert (
            LangGraphAgentService._route_after_intent(AgentState(query="check policy", intent="knowledge_lookup"))
            == "plan_retrieval"
        )


class TestHistoryQueryRewriting:
    @pytest.mark.asyncio
    async def test_single_turn_skips_rewrite_model_call(self, monkeypatch):
        service = LangGraphAgentService.__new__(LangGraphAgentService)
        called = False

        async def fail_if_called(*args, **kwargs):
            nonlocal called
            called = True
            raise AssertionError("Should not invoke rewrite model without history")

        monkeypatch.setattr(LangGraphAgentService, "_invoke_json_model", fail_if_called)
        state = AgentState(query="What is the leave policy?", history=[])
        assert await service._rewrite_retrieval_query(state) == "What is the leave policy?"
        assert called is False

    @pytest.mark.asyncio
    async def test_follow_up_query_is_rewritten_for_vector_search(self, monkeypatch):
        from app.services.langgraph_agent import SearchQueryRewrite

        service = LangGraphAgentService.__new__(LangGraphAgentService)
        captured_query = {}

        class FakeVectorStore:
            def search_chunks(self, query, k=4, owner_id=None, document_id=None):
                captured_query["query"] = query
                return [{"document_id": 1, "file_name": "ops.txt", "content": "Payroll is owned by Finance."}]

        async def fake_rewrite(self, schema, system, user):
            assert schema is SearchQueryRewrite
            return SearchQueryRewrite(
                standalone_query="Who owns payroll incident escalation?",
                reason="Resolved 'that' to payroll incident escalation.",
            )

        service.vector_store = FakeVectorStore()
        monkeypatch.setattr(LangGraphAgentService, "_invoke_json_model", fake_rewrite)

        state = AgentState(
            query="and who owns that?",
            should_retrieve=True,
            user_id=1,
            history=[
                {"role": "user", "content": "What does the playbook say about payroll incidents?"},
                {"role": "assistant", "content": "Escalate within 15 minutes."},
            ],
        )
        result = await service._retrieve_context_node(state)

        assert captured_query["query"] == "Who owns payroll incident escalation?"
        assert result["rewritten_query"] == "Who owns payroll incident escalation?"
        assert len(result["context"]) == 1

    @pytest.mark.asyncio
    async def test_rewrite_failure_falls_back_to_raw_query(self, monkeypatch):
        service = LangGraphAgentService.__new__(LangGraphAgentService)

        async def boom(*args, **kwargs):
            raise RuntimeError("model unavailable")

        monkeypatch.setattr(LangGraphAgentService, "_invoke_json_model", boom)
        state = AgentState(
            query="who owns it?",
            history=[{"role": "user", "content": "Tell me about payroll."}],
        )
        assert await service._rewrite_retrieval_query(state) == "who owns it?"


class TestHumanInTheLoopApproval:
    """Side-effecting tools must pause for explicit confirmation before executing."""

    def _build_stub_service(self, monkeypatch, planned_steps):
        from langgraph.checkpoint.memory import MemorySaver

        from app.schemas.chat import ToolCallRecord
        from app.services.langgraph_agent import (
            ActionPlan,
            IntentClassification,
            RetrievalDecision,
        )

        service = LangGraphAgentService.__new__(LangGraphAgentService)
        service.checkpointer = MemorySaver()
        executed: list[str] = []

        class FakeModel:
            async def ainvoke(self, messages):
                class Reply:
                    content = "Done processing your request."
                    usage_metadata = {"input_tokens": 10, "output_tokens": 5}

                return Reply()

        async def fake_json_model(self, schema, system, user):
            if schema is IntentClassification:
                return IntentClassification(intent="workflow", reason="action requested", confidence=0.95)
            if schema is RetrievalDecision:
                return RetrievalDecision(should_retrieve=False, reason="no docs needed")
            if schema is ActionPlan:
                return ActionPlan(
                    should_execute_tools=bool(planned_steps),
                    reasoning="planned workflow steps",
                    steps=planned_steps,
                )
            raise AssertionError(f"Unexpected schema {schema}")

        async def fake_execute_step(self, state, step):
            executed.append(step.tool_name)
            return ToolCallRecord(
                name=step.tool_name,
                args=step.args,
                output=f"Executed {step.tool_name}",
            )

        service.model = FakeModel()
        monkeypatch.setattr(LangGraphAgentService, "_invoke_json_model", fake_json_model)
        monkeypatch.setattr(LangGraphAgentService, "_execute_tool_step", fake_execute_step)
        service.graph = service._build_graph()
        return service, executed

    @pytest.mark.asyncio
    async def test_side_effecting_plan_pauses_then_executes_on_approval(self, monkeypatch):
        from app.services.langgraph_agent import PlannedToolStep

        service, executed = self._build_stub_service(
            monkeypatch,
            [
                PlannedToolStep(tool_name="get_data", args={"metric": "payroll"}, rationale="check data"),
                PlannedToolStep(tool_name="create_ticket", args={"team": "ops"}, rationale="escalate"),
            ],
        )

        paused = await service.run("open a ticket for payroll", use_rag=False, user_id=1, thread_id="t-1")
        assert paused.approval_required is True
        assert [s.tool_name for s in paused.pending_actions] == ["create_ticket"]
        assert executed == [], "no side-effecting tool should run before approval"

        resumed = await service.resume_approval(user_id=1, thread_id="t-1", approved=True)
        assert resumed.approval_required is False
        assert resumed.pending_actions == []
        assert executed == ["get_data", "create_ticket"]
        assert [c.name for c in resumed.tool_calls] == ["get_data", "create_ticket"]

    @pytest.mark.asyncio
    async def test_rejection_skips_side_effecting_tools(self, monkeypatch):
        from app.services.langgraph_agent import PlannedToolStep

        service, executed = self._build_stub_service(
            monkeypatch,
            [
                PlannedToolStep(tool_name="get_data", args={"metric": "payroll"}, rationale="check data"),
                PlannedToolStep(
                    tool_name="send_email",
                    args={"recipient": "ops@example.com"},
                    rationale="notify ops",
                ),
            ],
        )

        paused = await service.run("email ops@example.com", use_rag=False, user_id=1, thread_id="t-2")
        assert paused.approval_required is True

        resumed = await service.resume_approval(
            user_id=1, thread_id="t-2", approved=False, note="wait for finance signoff"
        )
        assert resumed.approval_required is False
        assert executed == ["get_data"], "only read-only steps may run after rejection"

    @pytest.mark.asyncio
    async def test_other_user_cannot_resume_pending_approval(self, monkeypatch):
        from app.services.langgraph_agent import PlannedToolStep

        service, _ = self._build_stub_service(
            monkeypatch,
            [PlannedToolStep(tool_name="create_ticket", args={"team": "ops"}, rationale="escalate")],
        )
        await service.run("open a ticket", use_rag=False, user_id=1, thread_id="shared-id")

        with pytest.raises(ValueError, match="No pending action approval"):
            await service.resume_approval(user_id=2, thread_id="shared-id", approved=True)

    @pytest.mark.asyncio
    async def test_read_only_plan_does_not_pause(self, monkeypatch):
        from app.services.langgraph_agent import PlannedToolStep

        service, executed = self._build_stub_service(
            monkeypatch,
            [PlannedToolStep(tool_name="get_data", args={"metric": "headcount"}, rationale="read")],
        )
        result = await service.run("check headcount", use_rag=False, user_id=1, thread_id="t-3")
        assert result.approval_required is False
        assert executed == ["get_data"]

    def test_approve_endpoint_returns_404_when_no_pending_approval(self, client, auth_headers):
        response = client.post(
            "/api/v1/chat/nonexistent-thread/approve",
            headers=auth_headers,
            json={"approved": True},
        )
        assert response.status_code == 404

