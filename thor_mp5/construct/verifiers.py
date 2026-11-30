"""Verifiers for frames saved by the live runner.

The HTTP call matches the package runner: same model, endpoint, temperature,
and retry. Tests pass their own http function; this module does not contact
the network unless that function is the default one.
"""

import base64
import json
import os
import re
import time
from pathlib import Path

MODEL = "qwen/qwen3-vl-8b-instruct"
URL = "https://openrouter.ai/api/v1/chat/completions"
PROVIDER = {"order": ["parasail"], "allow_fallbacks": False}
FIXED_MAX_TOKENS = 64
ACTIVE_MAX_TOKENS = 512
ACTIVE_ROUNDS = 5

ANCHORS = {
    "Toaster": "the toaster",
    "CoffeeMachine": "the coffee machine",
    "Microwave": "the microwave",
    "StoveBurner": "the stove",
}
WORDS = {"Mug": "mug", "Cup": "cup", "Bowl": "bowl"}
_PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


def type_word(type_name):
    return WORDS.get(type_name, str(type_name).lower())


def condition_items(kinds, req, anchor):
    """Checklist lines, using the same phrases as make_construct.cond_phrases."""
    phrases = []
    for kind in kinds or []:
        if kind == "filled":
            phrases.append("is filled with liquid" if req[kind] else "is empty")
        elif kind == "dirty":
            phrases.append("is dirty" if req[kind] else "is clean")
        elif kind == "support":
            phrases.append("is on the counter" if req[kind] == "counter" else "is in the sink")
        elif kind == "near":
            phrases.append(f"is next to {ANCHORS[anchor]}")
    if not phrases:
        items = []
    else:
        joined = phrases[0] if len(phrases) == 1 else (
            ", ".join(phrases[:-1]) + (", and " if len(phrases) > 2 else " and ") + phrases[-1]
        )
        items = [f"it {part}" for part in joined.replace(", and ", ", ").replace(" and ", ", ").split(", ")]
    if kinds and "lights" in kinds:
        items.append(f"the room lights are {req['lights']}")
    return items


def checklist_prompt(type_name, items):
    lines = [
        f"Look at the {type_word(type_name)} in the red box. Answer each condition with yes or no, "
        "one line per condition, in the form '<number>: yes' or '<number>: no'."
    ]
    for number, item in enumerate(items, 1):
        lines.append(f"{number}. {item}")
    return "\n".join(lines)


def parse_checklist(raw, n_items):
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
            items.append(None)
        else:
            items.append(answer)
    if n_items == 0:
        parse_fail = True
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
                URL,
                json=body,
                timeout=120,
                headers={"Authorization": f"Bearer {key}"},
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


def _timed(http, messages, max_tokens, role):
    started = time.perf_counter()
    result = http(messages, max_tokens) or {}
    return {
        "role": role,
        "raw": result.get("raw") or "",
        "parsed": None,
        "latency": time.perf_counter() - started,
        "tokens": {
            "prompt": result.get("prompt_tokens"),
            "completion": result.get("completion_tokens"),
        },
    }


def verify_gt(episode, role, spec, image, http):
    accept = bool(episode["truth"][role])
    return {
        "accept": accept,
        "calls": [{
            "role": role,
            "raw": "yes" if accept else "no",
            "parsed": "accept" if accept else "reject",
            "latency": 0.0,
            "tokens": {"prompt": None, "completion": None},
            "parse_fail": False,
        }],
    }


def verify_mock(episode, role, spec, image, http):
    accept = hash(episode["frames"][role]) % 2 == 0
    return {
        "accept": accept,
        "calls": [{
            "role": role,
            "raw": "yes" if accept else "no",
            "parsed": "accept" if accept else "reject",
            "latency": 0.0,
            "tokens": {"prompt": None, "completion": None},
            "parse_fail": False,
        }],
    }


def verify_fixed(episode, role, spec, image, http):
    items = condition_items(spec.get("kinds"), spec.get("req") or {}, spec.get("anchor"))
    prompt = checklist_prompt(spec.get("type"), items)
    messages = [{"role": "user", "content": [
        {"type": "image_path", "path": str(image)},
        {"type": "text", "text": prompt},
    ]}]
    call = _timed(_http(http), messages, FIXED_MAX_TOKENS, role)
    accept, parsed_items, parse_fail = parse_checklist(call["raw"], len(items))
    call["parsed"] = "accept" if accept else "reject"
    call["items"] = parsed_items
    call["parse_fail"] = parse_fail
    return {"accept": accept, "calls": [call]}


def verify_active(episode, role, spec, image, http):
    items = condition_items(spec.get("kinds"), spec.get("req") or {}, spec.get("anchor"))
    word = type_word(spec.get("type"))
    if items:
        description = "Find a " + word + " that satisfies all of: " + "; ".join(items) + "."
    else:
        description = f"Find a {word}."
    system = _prompt("active_perception_system.txt")
    query = _prompt("active_perception_query.txt")
    answerer = _prompt("gpt-vision-active_perception_system.txt")
    caller = _http(http)
    observations = []
    calls = []
    for round_index in range(ACTIVE_ROUNDS):
        current = "\n".join(observations) if observations else "No observations yet."
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": query.format(
                task_information=description,
                current_environment_information=current,
            )},
        ]
        call = _timed(caller, messages, ACTIVE_MAX_TOKENS, role)
        status, question = parse_status(call["raw"])
        call["parsed"] = None if status is None else str(status)
        call["parse_fail"] = status not in (0, 1, 2)
        calls.append(call)
        if status == 2:
            return {"accept": True, "calls": calls}
        if status != 1:
            return {"accept": False, "calls": calls}
        if round_index == ACTIVE_ROUNDS - 1:
            return {"accept": False, "calls": calls}
        answered = _timed(caller, [
            {"role": "system", "content": answerer},
            {"role": "user", "content": [
                {"type": "image_path", "path": str(image)},
                {"type": "text", "text": question},
            ]},
        ], ACTIVE_MAX_TOKENS, role)
        answered["parsed"] = "answer"
        answered["parse_fail"] = False
        calls.append(answered)
        observations.append(f"Q: {question}\nA: {answered['raw']}")
    return {"accept": False, "calls": calls}


VERIFIERS = {
    "gt": verify_gt,
    "fixed": verify_fixed,
    "active": verify_active,
    "mock": verify_mock,
}
