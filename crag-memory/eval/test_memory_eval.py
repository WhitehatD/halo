import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import datetool  # noqa: E402
import memory_eval  # noqa: E402
import openai_chat  # noqa: E402

_MESSAGES = [
    {"role": "system", "content": "Use the supplied memory."},
    {"role": "user", "content": "When was the appointment?"},
]
_CLOSE = "</date>"


def _completion(content, tokens=4, *, finish_reason="stop", stop_reason=None):
    return {
        "choices": [
            {
                "message": {"content": content},
                "finish_reason": finish_reason,
                "stop_reason": stop_reason,
            }
        ],
        "usage": {"prompt_tokens": 16, "completion_tokens": tokens},
    }


def _date(expr, *, prefix="", tokens=4):
    return _completion(f"{prefix}<date>{expr}{_CLOSE}", tokens, stop_reason=_CLOSE)


@pytest.fixture
def server(monkeypatch):
    """Record requests and replay vLLM chat-completion responses without network access."""
    requests, pending = [], []

    def urlopen(request, *, timeout):
        assert request.full_url == "http://127.0.0.1:8000/v1/chat/completions"
        body = json.loads(request.data)
        requests.append(body)
        assert pending, f"Unexpected completion request: {body}"
        response = pending.pop(0)
        if callable(response):
            response = response(body)
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(openai_chat.urllib.request, "urlopen", urlopen)
    yield requests, pending
    assert not pending


def _answer(**kwargs):
    return openai_chat.chat_with_date_recovery(memory_eval.URL, "m", _MESSAGES, "x", **kwargs)


def _assert_recovery_request(request):
    assert "stop" not in request
    assert "include_stop_str_in_output" not in request
    assert request["continue_final_message"] is True
    assert request["add_generation_prompt"] is False
    assert request["messages"][:-1] == datetool.with_rule(_MESSAGES)
    assert request["messages"][-1]["role"] == "assistant"
    assert request["messages"][-1]["content"].endswith("Answer:")


def test_native_unlabelled_answer(server):
    requests, pending = server
    pending.append(_completion("It was on Thursday."))

    result = _answer()

    assert result.status == "native"
    assert result.answer == result.reply == "It was on Thursday."
    assert result.finish_reason == "stop"
    assert result.date_calls == 0
    assert result.completion_tokens == 4
    assert result.recovery_reason is None
    assert requests[0]["stop"] == [_CLOSE]
    assert requests[0]["include_stop_str_in_output"] is True


@pytest.mark.parametrize(
    "final, answer",
    [
        ("Answer: Friday.", ""),
        ("Answer: Friday.</think>\nThe appointment was on Thursday.", "The appointment was on Thursday."),
    ],
)
def test_native_reasoning_markup_across_a_tool_call(server, final, answer):
    _, pending = server
    pending.extend([_date("2026-12-10", prefix="<think>Let me check.\n"), _completion(final)])

    result = _answer()

    assert result.status == ("native" if answer else "failed")
    assert result.answer == answer
    assert result.date_calls == 1


def test_legacy_date_chat_still_accepts_stripped_stop_output(server):
    requests, pending = server
    pending.extend(
        [
            _completion("<date>2026-12-10", stop_reason=_CLOSE),
            _completion("It was on Thursday."),
        ]
    )

    reply, usage = openai_chat.chat_with_dates(memory_eval.URL, "m", _MESSAGES, "x")

    assert reply == "<date>2026-12-10</date> = Thursday\nIt was on Thursday."
    assert usage["date_calls"] == 1
    assert usage["completion_tokens"] == 8
    assert not requests[0].get("include_stop_str_in_output")


@pytest.mark.parametrize("final", ["It was on Thursday.", "A distracting guess.\nAnswer: It was on Thursday."])
def test_only_the_terminal_answer_reaches_either_judge(server, final):
    requests, pending = server
    pending.extend(
        [
            _date("2026-12-10", prefix="Monday was the initial guess.\n"),
            _completion(final),
            _completion("analysis no assistantfinal yes"),
            _completion("analysis wrong assistantfinal correct"),
        ]
    )

    result = _answer()

    assert result.status == "native"
    assert result.date_calls == 1
    assert result.completion_tokens == 8
    assert "<date>2026-12-10</date> = Thursday\n" in result.reply
    assert "Monday was the initial guess." in result.reply
    assert result.answer == "It was on Thursday."
    assert requests[1]["continue_final_message"] is True
    assert "<date>2026-12-10</date> = Thursday" in requests[1]["messages"][-1]["content"]

    item = {"judge": "Question: {q}\nGold: {a}\nResponse: {r}", "q": "When?", "a": "Thursday"}
    for bench in ["lme", "locomo"]:
        correct, _ = memory_eval.judge_reply(item, result.answer, bench)
        assert correct
        prompt = requests[-1]["messages"][-1]["content"]
        assert "Question: When?\nGold: Thursday\nResponse: It was on Thursday." in prompt
        assert "initial guess" not in prompt
        assert "distracting guess" not in prompt
        assert "<date>" not in prompt


def test_missing_terminal_answer_does_not_call_the_judge(server):
    requests, _ = server

    assert memory_eval.judge_reply({}, "", "lme") == (False, "")
    assert memory_eval.judge_reply({}, "", "locomo") == (False, "")
    assert not requests


@pytest.mark.parametrize("bench", ["lme", "locomo"])
def test_judge_requires_a_valid_final_verdict(server, bench):
    _, pending = server
    pending.append(_completion("assistantanalysis yes, correct assistantfinal The dates align."))
    item = {"id": "question-7", "judge": "Question: {q}\nGold: {a}\nResponse: {r}", "q": "When?", "a": "Thursday"}

    with pytest.raises(ValueError, match=f"valid {bench} verdict for question-7"):
        memory_eval.judge_reply(item, "Thursday.", bench)


def test_locomo_judges_the_whole_unlabelled_answer(server):
    requests, pending = server
    pending.append(_completion("assistantfinal correct"))
    answer = "The appointment was on a Thursday. " + "Context about the appointment. " * 50
    item = {"judge": "Question: {q}\nGold: {a}\nResponse: {r}", "q": "When?", "a": "Thursday"}

    correct, _ = memory_eval.judge_reply(item, answer, "locomo")

    assert correct
    assert answer.strip() in requests[0]["messages"][-1]["content"]


def test_semantically_duplicate_date_call_recovers_once(server):
    requests, pending = server
    pending.extend(
        [
            _date("2026-12-10"),
            _date("10 December 2026"),
            _completion(" Thursday."),
        ]
    )

    result = _answer(max_tokens=128, seed=7, temperature=0.25)

    assert result.status == "recovered"
    assert result.recovery_reason == "duplicate_call"
    assert result.answer == "Thursday."
    assert result.date_calls == 1
    assert result.completion_tokens == 12
    assert len(requests) == 3
    recovery = requests[-1]
    _assert_recovery_request(recovery)
    assert recovery["seed"] == 7
    assert recovery["temperature"] == 0.25
    assert recovery["messages"][-1]["content"] == "<date>2026-12-10</date> = Thursday\nAnswer:"
    assert result.reply.endswith("<date>10 December 2026</date>\nAnswer: Thursday.")


def test_call_limit_blocks_ninth_execution_then_recovers(server, monkeypatch):
    requests, pending = server
    expressions = [f"2026-12-{day:02d}" for day in range(1, 10)]
    pending.extend(_date(expression) for expression in expressions)
    pending.append(_completion(" The last date was Tuesday."))
    evaluated = []
    evaluate = datetool._evaluate

    def track_evaluation(expression):
        evaluated.append(expression)
        return evaluate(expression)

    monkeypatch.setattr(datetool, "_evaluate", track_evaluation)

    result = _answer()

    assert result.status == "recovered"
    assert result.recovery_reason == "call_limit"
    assert result.date_calls == 8
    assert evaluated == expressions[:8]
    assert result.completion_tokens == 40
    assert result.recovery_completion_tokens == 4
    assert result.answer == "The last date was Tuesday."
    assert len(requests) == 10
    assert all(request["stop"] == [_CLOSE] for request in requests[:9])
    _assert_recovery_request(requests[-1])
    prefix = "<date>2026-12-08</date> = Tuesday\n"
    assert requests[8]["messages"][-1]["content"].endswith(prefix)
    assert requests[-1]["messages"][-1]["content"].endswith(f"{prefix}Answer:")
    assert "<date>2026-12-09</date>" in result.reply
    assert "<date>2026-12-09</date> =" not in result.reply


@pytest.mark.parametrize("max_tokens", [10, 12])
def test_length_takes_precedence_after_eight_results(server, max_tokens):
    requests, pending = server
    pending.extend(_date(f"2026-12-{day:02d}", tokens=1) for day in range(1, 9))
    if max_tokens == 12:
        pending.append(_completion("<date>2026-12-", 1, finish_reason="length"))
    pending.append(lambda body: _completion(" Tuesday.", body["max_tokens"]))

    result = _answer(max_tokens=max_tokens)

    assert result.status == "recovered"
    assert result.recovery_reason == "length"
    assert result.date_calls == 8
    assert result.completion_tokens == max_tokens
    assert result.recovery_completion_tokens == max_tokens // 4
    assert len(requests) == (9 if max_tokens == 10 else 10)
    _assert_recovery_request(requests[-1])
    assert requests[-1]["messages"][-1]["content"].endswith("<date>2026-12-08</date> = Tuesday\nAnswer:")


def test_forced_date_prefix_replays_the_native_request(server):
    requests, pending = server
    terminal = _completion("Answer: Thursday.")
    pending.extend([_date("2026-12-10"), terminal, terminal])
    result = _answer(max_tokens=64, seed=7, temperature=0.25, context_window=64)
    assert result.status == "native"

    prefix = "<date>2026-12-10</date> = Thursday\n"
    completion = openai_chat.complete_with_date_prefix(
        memory_eval.URL, "m", _MESSAGES, "x", prefix, seed=7, max_tokens=44, temperature=0.25, context_window=64
    )

    assert completion == datetool.DateCompletion("Answer: Thursday.", "stop", None, 4)
    assert requests[-1] == requests[1]
    assert requests[-1]["messages"][-1] == {"role": "assistant", "content": prefix}
    assert requests[-1]["add_generation_prompt"] is False


def test_forced_answer_prefix_replays_the_recovery_request(server):
    requests, pending = server
    terminal = _completion(" Thursday.")
    pending.extend([_date("2026-12-10"), _date("10 December 2026"), terminal, terminal])
    result = _answer(max_tokens=64, seed=7, temperature=0.25, context_window=96)
    assert result.status == "recovered"

    prefix = "<date>2026-12-10</date> = Thursday\n"
    completion = openai_chat.complete_with_answer_prefix(
        memory_eval.URL, "m", _MESSAGES, "x", prefix, seed=7, max_tokens=56, temperature=0.25, context_window=96
    )

    assert completion == datetool.DateCompletion(" Thursday.", "stop", None, 4)
    assert requests[-1] == requests[2]
    _assert_recovery_request(requests[-1])
    assert requests[-1]["messages"][-1]["content"] == f"{prefix}Answer:"


@pytest.mark.parametrize("stalled", ["<date>2026-12-10", "<dat"])
def test_tool_only_stall_recovers_with_empty_assistant_prefix(server, stalled):
    requests, pending = server
    pending.extend([_completion(stalled, finish_reason="length"), _completion(" Thursday.")])

    result = _answer()

    assert result.status == "recovered" and result.recovery_reason == "length"
    assert result.answer == "Thursday." and result.date_calls == 0
    _assert_recovery_request(requests[-1])
    assert requests[-1]["messages"][-1]["content"] == "Answer:"


@pytest.mark.parametrize(
    ("recovery", "status", "answer"),
    [(" Thursday.", "failed", ""), ("</think>\nAnswer: Thursday.", "recovered", "Thursday.")],
)
def test_recovery_keeps_terminal_answer_rules_in_same_assistant_turn(server, recovery, status, answer):
    _, pending = server
    pending.extend([_date("2026-12-10", prefix="<think>"), _date("10 December 2026"), _completion(recovery)])

    result = _answer()

    assert result.status == status and result.answer == answer
    assert result.recovery_reason == "duplicate_call"


@pytest.mark.parametrize(
    "recovery",
    [
        _completion(" "),
        _completion("<date>2026-12-10</date>"),
        _completion("It was Thurs", finish_reason="length"),
    ],
)
def test_unsuccessful_recovery_yields_no_scorable_answer(server, recovery):
    _, pending = server
    pending.extend([_date("2026-12-10"), _date("2026-12-10"), recovery])

    result = _answer()

    assert result.status == "failed"
    assert result.recovery_reason == "duplicate_call"
    assert not result.answer
    assert result.date_calls == 1


@pytest.mark.parametrize(
    ("tool_text", "stop_reason"),
    [
        ("<date>2026-12-10</date>", None),
        ("<date>2026-12-10", _CLOSE),
        ("<date>2026-12-", None),
    ],
)
def test_unverified_date_call_is_never_dispatched(server, tool_text, stop_reason):
    requests, pending = server
    pending.extend(
        [
            _completion(f"I should check the date.\n{tool_text}", stop_reason=stop_reason),
            _completion("Thursday."),
        ]
    )

    result = _answer()

    assert result.status == "recovered"
    assert result.recovery_reason == "invalid_tool_call"
    assert result.date_calls == 0
    assert result.answer == "Thursday."
    assert len(requests) == 2
    _assert_recovery_request(requests[-1])
    assert all(tool_text not in message["content"] for message in requests[-1]["messages"])
    assert requests[-1]["messages"][-1]["content"] == "I should check the date.\nAnswer:"


def test_token_budget_is_shared_across_date_tool_continuations(server):
    requests, pending = server

    def budgeted_tool_call(body):
        assert 1 < body["max_tokens"] <= 16
        response = _date("2026-12-10")
        response["usage"]["completion_tokens"] = body["max_tokens"] - 1
        return response

    def native_truncation(body):
        first_used = requests[0]["max_tokens"] - 1
        assert 0 < body["max_tokens"] <= 16 - first_used
        return _completion("<date>2026-12-", body["max_tokens"], finish_reason="length")

    def recovery_truncation(body):
        native_tokens = requests[0]["max_tokens"] - 1 + requests[1]["max_tokens"]
        assert 0 < body["max_tokens"] <= 16 - native_tokens
        return _completion("It was Thurs", body["max_tokens"], finish_reason="length")

    pending.extend([budgeted_tool_call, native_truncation, recovery_truncation])

    result = _answer(max_tokens=16)

    assert result.status == "failed"
    assert result.finish_reason == "length"
    assert result.recovery_reason == "length"
    assert result.date_calls == 1
    assert result.completion_tokens <= 16
    assert "2026-12- = " not in result.reply
    assert not result.answer
    _assert_recovery_request(requests[-1])


def test_rendered_context_cannot_silently_reduce_the_reader_budget(server):
    requests, pending = server
    context_window = 32

    def short_answer(body):
        response = _completion("Thursday.", 2)
        prompt_tokens = context_window - body["max_tokens"] + 1
        response["usage"]["prompt_tokens"] = prompt_tokens
        assert prompt_tokens + response["usage"]["completion_tokens"] <= context_window
        return response

    pending.append(short_answer)

    with pytest.raises(ValueError, match="reader context 32 cannot fit"):
        _answer(max_tokens=32, context_window=context_window)

    assert len(requests) == 1


def test_cli_writes_versioned_artifact_and_reports_outcomes(server, monkeypatch, tmp_path, capsys):
    requests, pending = server
    items = [
        {
            "id": row_id,
            "type": "temporal-reasoning",
            "messages": [_MESSAGES[0], {"role": "user", "content": question}],
            "judge": "Question: {q}\nGold: {a}\nResponse: {r}",
            "q": question,
            "a": "Thursday",
        }
        for row_id, question in [
            ("native", "When was the appointment?"),
            ("recovered", "When was the rehearsal?"),
            ("failed", "When was the meeting?"),
        ]
    ]
    launched, stopped = [], []

    def serve(model, context_window, flags):
        launched.append((model, context_window, flags))
        return model

    monkeypatch.setattr(memory_eval, "lme_items", lambda _: items)
    monkeypatch.setattr(memory_eval, "needs_query_scale", lambda _: False)
    monkeypatch.setattr(memory_eval, "serve", serve)
    monkeypatch.setattr(memory_eval, "stop", stopped.append)
    monkeypatch.setattr(
        memory_eval.sys,
        "argv",
        [
            "memory_eval.py",
            "--model",
            "test/reader",
            "--judge",
            "test/judge",
            "--work",
            str(tmp_path),
            "--seed",
            "17",
            "--temperature",
            "0.1",
            "--workers",
            "1",
            "--max_tokens",
            "64",
            "--limit",
            "3",
        ],
    )
    legacy = tmp_path / "lme-test_reader-s17.jsonl"
    legacy.write_text("old artifact\n", encoding="utf-8")
    v1 = tmp_path / "lme-test_reader-date-recovery-v1-s17-t0.1-n64-limit3.jsonl"
    v1.write_text("previous protocol artifact\n", encoding="utf-8")
    v2 = tmp_path / "lme-test_reader-date-recovery-v2-s17-t0.1-n64-limit3.jsonl"
    v2.write_text("second protocol artifact\n", encoding="utf-8")

    def failed_native(body):
        return _completion("The incomplete date trace.", body["max_tokens"], finish_reason="length")

    pending.extend(
        [
            _completion("The appointment was on Thursday.", 7),
            _date("2026-12-10"),
            _date("10 December 2026"),
            _completion(" Thursday was the day.", 9),
            failed_native,
            _completion(" ", 3),
            _completion("assistantfinal yes", 30),
            _completion("assistantfinal yes", 31),
        ]
    )

    memory_eval.main()

    assert stopped == ["test/reader", "test/judge"]
    assert len(requests) == 8
    judged = [request["messages"][-1]["content"] for request in requests[-2:]]
    assert "Response: The appointment was on Thursday." in judged[0]
    assert "Response: Thursday was the day." in judged[1]
    assert all("The incomplete date trace." not in prompt for prompt in judged)
    summary = json.loads(capsys.readouterr().out)
    assert summary["protocol"] == memory_eval.EVAL_PROTOCOL
    assert summary["max_tokens"] == 64
    assert (
        summary["reader_context"] == memory_eval.READER_PROMPT_WINDOW["lme"] + 64 + memory_eval.TOOL_CONTEXT_HEADROOM
    )
    assert launched == [
        ("test/reader", summary["reader_context"], ["--generation-config", "vllm"]),
        ("test/judge", summary["judge_context"], []),
    ]
    assert all(request["max_tokens"] == summary["judge_max_tokens"] for request in requests[-2:])
    assert summary["total"] == 3
    assert summary["correct"] == 2
    assert summary["accuracy"] == 0.6667
    assert summary["native_correct"] == 1
    assert summary["native_accuracy"] == 0.3333
    assert summary["recovered_correct"] == 1
    assert summary["outcomes"] == {"native": 1, "recovered": 1, "failed": 1}
    assert summary["finish_reasons"] == {"stop": 2, "empty_answer": 1}
    assert summary["recovery_reasons"] == {"duplicate_call": 1, "length": 1}
    assert summary["by_type"] == {"temporal-reasoning": "2/3"}
    assert summary["budget_limited"] == 1
    native_limit = requests[4]["max_tokens"]
    assert summary["completion_tokens"] == {
        "p50": 17,
        "p95": native_limit + 3,
        "max": native_limit + 3,
        "total": 7 + 17 + native_limit + 3,
        "recovery_total": 12,
    }

    assert legacy.read_text(encoding="utf-8") == "old artifact\n"
    assert v1.read_text(encoding="utf-8") == "previous protocol artifact\n"
    assert v2.read_text(encoding="utf-8") == "second protocol artifact\n"
    artifact = tmp_path / f"lme-test_reader-{summary['protocol']}-s17-t0.1-n64-limit3.jsonl"
    rows = [json.loads(line) for line in artifact.read_text(encoding="utf-8").splitlines()]
    assert [row["id"] for row in rows] == ["native", "recovered", "failed"]
    assert [row["status"] for row in rows] == ["native", "recovered", "failed"]
    assert [row["correct"] for row in rows] == [True, True, False]
    assert [row["date_calls"] for row in rows] == [0, 1, 0]
    assert [row["completion_tokens"] for row in rows] == [7, 17, native_limit + 3]
    assert [row["recovery_completion_tokens"] for row in rows] == [0, 9, 3]
    assert "<date>2026-12-10</date> = Thursday" in rows[1]["reply"]
    assert rows[1]["answer"] == "Thursday was the day."
    assert not rows[2]["answer"]
    assert not rows[2]["judge"]


def test_end_of_turn_stop_token_is_a_normal_finish(server):
    """Gemma and Phi end on an extra end-of-turn token, which vLLM reports as an integer stop_reason."""
    _, pending = server
    pending.append(_completion("Answer: It was on Thursday.", stop_reason=106))

    result = _answer(max_tokens=64)

    assert result.status == "native"
    assert result.answer == "It was on Thursday."


def test_recovery_may_use_the_rest_of_the_budget(server):
    """A verbose reader's finish after a repeated call is not cut at a fixed 256 tokens."""
    requests, pending = server
    pending.extend([
        _date("2026-12-10 - 2026-12-01", tokens=10),
        _date("2026-12-10 - 2026-12-01", tokens=10),
        _completion("It was 9 days.", tokens=600),
    ])

    result = _answer(max_tokens=4096)

    assert result.status == "recovered"
    assert result.answer == "It was 9 days."
    assert requests[-1]["max_tokens"] == 4096 - 20
