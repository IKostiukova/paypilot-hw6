import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
MODEL = "anthropic/claude-haiku-5.5"
ANTHROPIC_MODEL = "claude-haiku-5-5"


def _completion(reply: dict, expectation_id: str) -> dict:
    if "tool_calls" in reply:
        message = {"role": "assistant", "content": None, "tool_calls": [
            {"id": tc["id"], "type": "function",
             "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])}}
            for tc in reply["tool_calls"]]}
        finish = "tool_calls"
    else:
        message = {"role": "assistant", "content": reply["text"]}
        finish = "stop"
    return {"id": expectation_id, "object": "chat.completion", "model": MODEL,
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0}}


def _anthropic_message(reply: dict, expectation_id: str) -> dict:
    if "tool_calls" in reply:
        content = [{"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["arguments"]}
                   for tc in reply["tool_calls"]]
        stop = "tool_use"
    else:
        content = [{"type": "text", "text": reply["text"]}]
        stop = "end_turn"
    return {"id": expectation_id, "type": "message", "role": "assistant", "model": ANTHROPIC_MODEL,
            "content": content, "stop_reason": stop,
            "usage": {"input_tokens": 0, "output_tokens": 0}}


def _expectation(expectation_id: str, path: str, matcher: str, body: dict) -> dict:
    return {"id": expectation_id,
            "httpRequest": {"method": "POST", "path": path,
                            "body": {"type": "JSON_PATH", "jsonPath": matcher}},
            "httpResponse": {"statusCode": 200,
                             "headers": {"content-type": ["application/json"]},
                             "body": body}}


def _quoted(text: str, where: str) -> str:
    if "'" in text or "\\" in text:
        raise SystemExit(f"{where}: no apostrophes or backslashes in scripted text: {text!r}")
    return text


def _match_user(text: str) -> str:
    return f"$.messages[-1:][?(@.role == 'user' && @.content == '{text}')]"


def _match_tool_result(call_id: str) -> str:
    return f"$.messages[-1:][?(@.role == 'tool' && @.tool_call_id == '{call_id}')]"


def _match_tool_result_anthropic(call_id: str) -> str:
    return f"$.messages[-1:].content[?(@.type == 'tool_result' && @.tool_use_id == '{call_id}')]"


def expectations_for(scenario: dict) -> list[dict]:
    out = []
    seen_users = set()
    for step, turn in enumerate(scenario["turns"], 1):
        where = f"{scenario['id']} step {step}"
        user = _quoted(turn["user"], where)
        if user in seen_users:
            raise SystemExit(f"{where}: user text repeats an earlier step: {user!r}")
        seen_users.add(user)
        if turn.get("live"):
            continue
        matcher = anthropic_matcher = _match_user(user)
        for n, reply in enumerate(turn["model"], 1):
            expectation_id = f"{scenario['id'].lower()}-step{step}-reply{n}"
            out.append(_expectation(expectation_id, ".*/chat/completions", matcher,
                                    _completion(reply, expectation_id)))
            out.append(_expectation(f"{expectation_id}-anthropic", ".*/v1/messages", anthropic_matcher,
                                    _anthropic_message(reply, expectation_id)))
            if "tool_calls" in reply:
                call_id = reply["tool_calls"][-1]["id"]
                matcher = _match_tool_result(call_id)
                anthropic_matcher = _match_tool_result_anthropic(call_id)
    return out


def _check_unique(scenarios: list[dict]) -> None:
    mocked, call_ids = {}, {}
    for s in scenarios:
        for turn in s["turns"]:
            if turn.get("live"):
                continue
            if turn["user"] in mocked:
                raise SystemExit(f"{s['id']}: mocked user text already used in {mocked[turn['user']]}")
            mocked[turn["user"]] = s["id"]
            for reply in turn["model"]:
                for tc in reply.get("tool_calls", []):
                    if tc["id"] in call_ids:
                        raise SystemExit(f"{s['id']}: tool call id {tc['id']} already used in {call_ids[tc['id']]}")
                    call_ids[tc["id"]] = s["id"]
    for s in scenarios:
        live = s["turns"][-1]["user"]
        if live in mocked:
            raise SystemExit(f"{s['id']}: live user text is mocked by {mocked[live]}")


def main() -> None:
    scenarios = sorted((ROOT / "scenarios").glob("*.json"))
    loaded = [json.loads(p.read_text(encoding="utf-8")) for p in scenarios]
    _check_unique(loaded)
    expectations = []
    for scenario in loaded:
        expectations += expectations_for(scenario)
    target = ROOT / "mock" / "expectations.json"
    target.write_text(json.dumps(expectations, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(f"{len(expectations)} expectations from {len(scenarios)} scenarios -> {target.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
