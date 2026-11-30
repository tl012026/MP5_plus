"""Offline verifiers. Tests pass their own HTTP function; nothing here calls the network unless that function is the default one."""

import base64
import json
import os
import time
from pathlib import Path

from build_general import phrase_parts, type_word

MODEL = "qwen/qwen3-vl-8b-instruct"
URL = "https://openrouter.ai/api/v1/chat/completions"
PROVIDER = {"order": ["parasail"], "allow_fallbacks": False}
FIXED_MAX_TOKENS = 64
ACTIVE_MAX_TOKENS = 512
# MP5's activate_perception loop is `while True` and has no round cap.
ACTIVE_ROUNDS = 5
_PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


def fixed_prompt(episode):
    phrases = phrase_parts(episode.get("kinds") or [], episode.get("req") or {}, episode.get("anchor"))
    lines = [
        "Answer each condition about this image with yes or no, one line per condition, "
        "in the form '<number>: yes' or '<number>: no'.",
        f"1. There is a {type_word(episode['type'])} in the image.",
    ]
    number = 2
    for phrase in phrases:
        lines.append(f"{number}. It {phrase}.")
        number += 1
    lines.append(f"{number}. It is within about 1.5 meters of you.")
    return "\n".join(lines), number


def parse_checklist(raw, n_items):
    import re
    found = {}
    for line in (raw or "").splitlines():
        match = re.search(r"(\d+)\s*:\s*(yes|no)\b", line, re.IGNORECASE)
        if match:
            found[int(match.group(1))] = match.group(2).lower()
    items = []
    parse_fail = False
    for number in range(1, n_items + 1):
        answer = found.get(number)
        if answer not in ("yes", "no"):
            parse_fail = True
            items.append("no")
        else:
            items.append(answer)
    accept = bool(items) and not parse_fail and all(answer == "yes" for answer in items)
    return accept, items, parse_fail


def parse_status(raw):
    start = (raw or "").find("{")
    if start < 0:
        return None, ""
    try:
        data, _end = json.JSONDecoder().raw_decode(raw[start:])
    except json.JSONDecodeError:
        return None, ""
    try:
        status = int(data.get("status"))
    except (TypeError, ValueError):
        return None, ""
    query = data.get("query") or {}
    question = data.get("question") or query.get("question") or ""
    return status, str(question)


def _prompt(name):
    return (_PROMPTS / name).read_text()


def _wire_messages(messages):
    wired = []
    for message in messages:
        content = message["content"]
        if not isinstance(content, list):
            wired.append(message)
            continue
        parts = []
        for part in content:
            if part.get("type") == "image_path":
                path = str(part["path"])
                mime = "jpeg" if path.lower().endswith((".jpg", ".jpeg")) else "png"
                encoded = base64.b64encode(Path(path).read_bytes()).decode()
                parts.append({"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{encoded}"}})
            else:
                parts.append(part)
        wired.append({"role": message["role"], "content": parts})
    return wired


def openrouter_http(messages, max_tokens):
    import requests

    key = os.environ["OPENROUTER_API_KEY"]
    body = {
        "model": MODEL,
        "provider": PROVIDER,
        "temperature": 0,
        "seed": 0,
        "max_tokens": max_tokens,
        "usage": {"include": True},
        "messages": _wire_messages(messages),
    }
    last = None
    for attempt in range(5):
        try:
            response = requests.post(
                URL, json=body, timeout=120, headers={"Authorization": f"Bearer {key}"},
            )
            payload = response.json()
            if response.status_code == 200 and payload.get("choices"):
                usage = payload.get("usage") or {}
                return {
                    "raw": payload["choices"][0]["message"]["content"] or "",
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                }
            last = f"{response.status_code}: {str(payload)[:300]}"
            if response.status_code in (400, 401, 402, 403):
                break
        except Exception as exc:
            last = repr(exc)[:300]
        time.sleep(2 ** attempt)
    return {"raw": "", "error": last, "prompt_tokens": None, "completion_tokens": None}


def _http(http):
    return http or openrouter_http


def _timed(http, messages, max_tokens):
    started = time.perf_counter()
    result = http(messages, max_tokens) or {}
    tokens = {
        "prompt": result.get("prompt_tokens"),
        "completion": result.get("completion_tokens"),
    }
    return {
        "raw": result.get("raw") or "",
        "parsed": None,
        "latency": time.perf_counter() - started,
        "tokens": tokens,
    }


def _token_total(calls):
    total = 0
    for call in calls:
        tokens = call.get("tokens") or {}
        total += tokens.get("prompt") or 0
        total += tokens.get("completion") or 0
    return total


def verify_fixed(episode, frame, http=None):
    prompt, n_items = fixed_prompt(episode)
    messages = [{"role": "user", "content": [
        {"type": "image_path", "path": str(frame)},
        {"type": "text", "text": prompt},
    ]}]
    call = _timed(_http(http), messages, FIXED_MAX_TOKENS)
    accept, items, parse_fail = parse_checklist(call["raw"], n_items)
    call["parsed"] = "stop" if accept else "continue"
    call["items"] = items
    call["parse_fail"] = parse_fail
    return {
        "accept": accept,
        "log": {
            "calls": [call],
            "tokens": _token_total([call]),
            "latency": call["latency"],
            "raw": call["raw"],
            "decision": "stop" if accept else "continue",
            "parse_fail": parse_fail,
        },
    }


def verify_active(episode, frame, http=None):
    system = _prompt("active_perception_system.txt")
    query = _prompt("active_perception_query.txt")
    answerer = _prompt("gpt-vision-active_perception_system.txt")
    caller = _http(http)
    observations = []
    calls = []
    accept = False
    parse_fail = False
    for round_index in range(ACTIVE_ROUNDS):
        current = "\n".join(observations) if observations else "No observations yet."
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": query.format(
                task_information=episode.get("task_text") or "",
                current_environment_information=current,
            )},
        ]
        call = _timed(caller, messages, ACTIVE_MAX_TOKENS)
        status, question = parse_status(call["raw"])
        call["parsed"] = None if status is None else str(status)
        call["parse_fail"] = status not in (0, 1, 2, 3)
        calls.append(call)
        if call["parse_fail"]:
            parse_fail = True
            break
        if status == 2:
            accept = True
            break
        if status in (0, 3):
            break
        if round_index == ACTIVE_ROUNDS - 1:
            break
        answered = _timed(caller, [
            {"role": "system", "content": answerer},
            {"role": "user", "content": [
                {"type": "image_path", "path": str(frame)},
                {"type": "text", "text": question},
            ]},
        ], ACTIVE_MAX_TOKENS)
        answered["parsed"] = "answer"
        answered["parse_fail"] = False
        calls.append(answered)
        observations.append(f"Q: {question}\nA: {answered['raw']}")
    return {
        "accept": accept,
        "log": {
            "calls": calls,
            "tokens": _token_total(calls),
            "latency": sum(call["latency"] for call in calls),
            "raw": calls[-1]["raw"] if calls else "",
            "decision": "stop" if accept else "continue",
            "parse_fail": parse_fail,
        },
    }


VERIFIERS = {"fixed": verify_fixed, "active": verify_active}
