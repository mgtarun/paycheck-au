"""Filling in a schema with the LLM: what it is told, and one retry when Groq says no.

Uses the real ChatGroq and groq client with fake HTTP replies, so the errors have the
same shape as in production. No network.
"""
import json

import httpx
import pytest
from groq import BadRequestError
from langchain_core.messages import HumanMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_groq import ChatGroq

import app.graph as G

MESSAGES = [HumanMessage("unpaid")]


# What Groq really sent back on 29 Dec 2026.
WRONG_NAME = 400, {"error": {
    "message": "Tool call validation failed: tool call validation failed: attempted to call "
               "tool 'read_reply' which was not in request.tools",
    "type": "invalid_request_error", "code": "tool_use_failed",
    "failed_generation": '{"name": "read_reply", "arguments": {"all_breaks_paid": false}}'}}


def reply(message):
    return 200, {"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **message}}]}


def tool_call(name, args):
    return reply({"content": None, "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})


@pytest.fixture
def groq(monkeypatch):
    """groq(reply, ...) queues HTTP replies and returns the list of requests sent."""
    def setup(*replies):
        queue, sent = list(replies), []

        def handler(request):
            sent.append(json.loads(request.content))
            status, body = queue.pop(0)
            return httpx.Response(status, json=body)
        llm = ChatGroq(model="openai/gpt-oss-120b", api_key="test", max_retries=0,
                       http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        monkeypatch.setattr(G, "get_llm", lambda: llm)
        return sent
    return setup


def test_normal_answer_is_one_call(groq):
    sent = groq(tool_call("Reply", {"all_breaks_paid": False}))
    assert G.read_into(G.Reply, MESSAGES).all_breaks_paid is False
    assert len(sent) == 1


def test_rejected_answer_is_tried_once_more(groq):
    sent = groq(WRONG_NAME, tool_call("Reply", {"all_breaks_paid": False}))
    assert G.read_into(G.Reply, MESSAGES).all_breaks_paid is False
    assert len(sent) == 2


def test_rejected_twice_is_an_error(groq):
    groq(WRONG_NAME, WRONG_NAME)
    with pytest.raises(BadRequestError):
        G.read_into(G.Reply, MESSAGES)


def test_whole_chat_survives_a_rejected_answer(groq):
    facts = {"intent": "pay_calculation", "level": "Level 2", "employment": "casual",
             "day": "weekday", "day_name": "tuesday", "start_time": "17:00", "end_time": "23:00",
             "breaks": [{"start": "18:00", "minutes": 15}, {"start": "20:00", "minutes": 15}]}
    groq(tool_call("Facts", facts),
         WRONG_NAME, tool_call("Reply", {"all_breaks_paid": False}))
    first = G.ask("Level 2 casual, Tuesday 5pm to 11pm, 15 min break at 6 and at 8")
    out = G.ask("unpaid", thread_id=first["thread_id"])
    assert str(out["pay"].total) == "197.98"


@pytest.mark.parametrize("schema", [G.Facts, G.Reply])
def test_what_the_llm_sees_never_mentions_our_node_names(schema):
    # Class docstrings are sent as the tool description. Reply's once said "read_reply",
    # and the model called the tool by that name.
    sent = json.dumps(convert_to_openai_tool(schema))
    nodes = set(G.build_graph().get_graph().nodes) - {"answer", "__start__", "__end__"}
    assert "read_reply" in nodes
    allowed = {"off_topic"}                                 # also one of the intent values
    assert [n for n in nodes - allowed if n in sent] == []