"""Provider-free checks of the framework upgrade's effective contracts."""

import asyncio
import json
import socket
from copy import deepcopy

import pytest
from agno.models.base import Model
from agno.models.response import ModelResponse
from agno.tools.function import FunctionCall

from agents import ThinkingTools
from team import create_team


class ScriptedModel(Model):
    """Supply provider responses while retaining Agno's real tool dispatcher."""

    def __init__(self, id, responses):
        super().__init__(id=id)
        self.responses = iter(responses)
        self.requests = []

    def invoke(self, **kwargs):
        # run_response is framework bookkeeping (including member tool traces),
        # not a provider message. Capture the actual prompt/tool interface.
        self.requests.append(deepcopy({
            "messages": kwargs["messages"], "tools": kwargs.get("tools"),
        }))
        return next(self.responses)

    async def ainvoke(self, **kwargs):
        return self.invoke(**kwargs)

    def invoke_stream(self, **kwargs):
        raise AssertionError("Streaming is not used by the server")

    async def ainvoke_stream(self, **kwargs):
        raise AssertionError("Streaming is not used by the server")
        yield

    def _parse_provider_response(self, response, **kwargs):
        return response

    def _parse_provider_response_delta(self, response):
        return response


def tool_call(name, **arguments):
    return ModelResponse(
        role="assistant",
        tool_calls=[{
            "id": name,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }],
    )


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError("Network access is forbidden in compatibility tests")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket.socket, "connect_ex", reject)
    monkeypatch.setenv("AGNO_TELEMETRY", "false")
    monkeypatch.setenv("EXA_API_KEY", "test-exa-key")


def test_thinking_tool_schema_and_ordered_output_are_preserved():
    toolkit = ThinkingTools()
    assert list(toolkit.functions) == ["think"]
    function = toolkit.functions["think"]
    function.process_entrypoint()
    assert function.parameters["required"] == ["thought"]
    assert set(function.parameters["properties"]) == {"thought"}

    first = FunctionCall(function=function, arguments={"thought": "first"}).execute()
    second = FunctionCall(function=function, arguments={"thought": "second"}).execute()
    assert first.result == "Thoughts:\n                - first"
    assert second.result == "Thoughts:\n                - first\n- second"
    assert ThinkingTools().think("separate") == "Thoughts:\n                - separate"
    assert not ThinkingTools(think=False).functions


def test_native_delegation_preserves_private_member_scratchpads(monkeypatch):
    from config import ModelConfig

    # Invoke one member twice, a different member once, and then the original
    # member in a new team run. Only the chosen members may execute.
    coordinator = ScriptedModel("team", [
        tool_call("delegate_task_to_member", member_id="planner", task="Plan one"),
        tool_call("delegate_task_to_member", member_id="critic", task="Review"),
        tool_call("delegate_task_to_member", member_id="planner", task="Plan two"),
        ModelResponse(role="assistant", content="first guidance"),
        tool_call("delegate_task_to_member", member_id="planner", task="Plan three"),
        ModelResponse(role="assistant", content="second guidance"),
    ])
    specialist = ScriptedModel("specialist", [
        tool_call("think", thought="planner-private-one"),
        ModelResponse(role="assistant", content="plan one"),
        tool_call("think", thought="critic-private"),
        ModelResponse(role="assistant", content="review"),
        tool_call("think", thought="planner-private-two"),
        ModelResponse(role="assistant", content="plan two"),
        tool_call("think", thought="planner-private-three"),
        ModelResponse(role="assistant", content="plan three"),
    ])

    def provider_class(id):
        return coordinator if id == "team" else specialist

    monkeypatch.setattr("team.get_model_config", lambda: ModelConfig(
        provider_class=provider_class, team_model_id="team", agent_model_id="specialist",
    ))
    team = create_team()
    team.telemetry = False
    for member in team.members:
        member.telemetry = False

    first = asyncio.run(team.arun("first thought"))
    second = asyncio.run(team.arun("second thought"))
    assert first.content == "first guidance"
    assert second.content == "second guidance"

    coordinator_requests = json.dumps(coordinator.requests, default=str)
    specialist_requests = specialist.requests
    assert len(specialist_requests) == 8
    assert [specialist_requests[index]["messages"][-1].content
            for index in (0, 2, 4, 6)] == ["Plan one", "Review", "Plan two", "Plan three"]
    assert "Strategic Planner" in specialist_requests[0]["messages"][0].content
    assert "Quality Controller" in specialist_requests[2]["messages"][0].content
    # Scratchpads stay outside the shared session state, including subsequent
    # team runs. Only the calling specialist receives its accumulated tool log.
    assert "planner-private" not in coordinator_requests
    assert "critic-private" not in coordinator_requests
    critic_messages = json.dumps(specialist_requests[2:4], default=str)
    assert "planner-private" not in critic_messages
    assert "critic-private" in critic_messages
    final_planner_messages = json.dumps(specialist_requests[-1], default=str)
    assert "planner-private-one" in final_planner_messages
    assert "planner-private-two" in final_planner_messages
    assert "planner-private-three" in final_planner_messages
    assert "critic-private" not in final_planner_messages
    assert "private" not in json.dumps(first.session_state)
    assert "private" not in json.dumps(second.session_state)

    system_prompt = coordinator.requests[0]["messages"][0].content
    assert "<success_criteria>" in system_prompt
    assert "Efficiently delegate sub-tasks to relevant specialists" in system_prompt
    assert "Synthesize specialist responses coherently" in system_prompt
    assert "Recommend revisions or branches based on analysis" in system_prompt
    assert "Stop the team run when the success_criteria is met." in system_prompt
    assert "current time" in system_prompt.lower()
    assert "strictly necessary" in system_prompt
    assert "set_shared_context" not in coordinator_requests
    names = {entry["function"]["name"] for entry in coordinator.requests[0]["tools"]}
    assert names == {"delegate_task_to_member"}
    delegation = next(entry for entry in coordinator.requests[0]["tools"]
                      if entry["function"]["name"] == "delegate_task_to_member")
    assert set(delegation["function"]["parameters"]["properties"]) == {"member_id", "task"}

    separate_coordinator = ScriptedModel("team", [
        tool_call("delegate_task_to_member", member_id="planner", task="Separate plan"),
        ModelResponse(role="assistant", content="separate guidance"),
    ])
    separate_specialist = ScriptedModel("specialist", [
        tool_call("think", thought="new-team"),
        ModelResponse(role="assistant", content="separate plan"),
    ])
    monkeypatch.setattr("team.get_model_config", lambda: ModelConfig(
        provider_class=lambda id: separate_coordinator if id == "team" else separate_specialist,
        team_model_id="team", agent_model_id="specialist",
    ))
    separate_team = create_team()
    separate_team.telemetry = False
    for member in separate_team.members:
        member.telemetry = False
    separate_result = asyncio.run(separate_team.arun("independent thought"))
    assert separate_result.content == "separate guidance"
    separate_messages = json.dumps(separate_specialist.requests[-1], default=str)
    assert "new-team" in separate_messages
    assert "planner-private" not in separate_messages
    assert "critic-private" not in separate_messages
    assert "new-team" not in json.dumps(separate_coordinator.requests, default=str)
    assert separate_team.members[1].tools[0].think("researcher-only") == (
        "Thoughts:\n                - researcher-only"
    )
