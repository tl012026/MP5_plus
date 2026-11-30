"""Offline verifiers. Tests inject a client; the default client is built only when a run asks for one."""

import base64
import json
import os
import time
from pathlib import Path

from build_general import phrase_parts, type_word

# MP5's activate_perception loop is `while True` and has no round cap.
# The questioner prompt allows at most 7 questions on one image.
ACTIVE_ROUNDS = 7
_HEDGES = ("appears", "seems", "looks like", "about", "approximately", "probably", "likely", "might")
_PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


def fixed_prompt(episode):
    phrases = phrase_parts(episode.get("kinds") or [], episode.get("req") or {}, episode.get("anchor"))
    lines = [f"1. There is a {type_word(episode['type'])} in the image."]
    number = 2
    for phrase in phrases:
        lines.append(f"{number}. It {phrase}.")
        number += 1
    lines.append(f"{number}. It is within about 1.5 meters of you.")
    text = _prompt("fixed_checklist_system.txt").format(checklist="\n".join(lines))
    return text.strip(), number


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


def wire_messages(messages):
    wired = []
    for message in messages:
        content = message["content"]
        if not isinstance(content, list):
            wired.append(message)
            continue
        parts = []
        for part in content:
            if part.get("type") == "image_path":
                encoded = base64.b64encode(Path(part["path"]).read_bytes()).decode()
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                })
            else:
                parts.append(part)
        wired.append({"role": message["role"], "content": parts})
    return wired


def dashscope_client():
    from openai import OpenAI
    key = os.environ.get("VLM_API_KEY") or os.environ.get("DASHSCOPE_API_KEY")
    base_url = os.environ.get("VLM_BASE_URL") or os.environ.get("DASHSCOPE_BASE_URL")
    return OpenAI(api_key=key, base_url=base_url)


def is_hedged(text):
    low = (text or "").lower()
    return any(term in low for term in _HEDGES)


def is_negative(text):
    import re
    return bool(re.search(r"\b(no|not|isn't|isnt|aren't|arent|doesn't|doesnt|cannot|can't)\b", (text or "").lower()))


def answers_confirm(answers):
    """A hedge or a negative does not confirm. One re-ask may still confirm."""
    if not answers:
        return False
    if not is_hedged(answers[0]) and not is_negative(answers[0]):
        return True
    if len(answers) < 2:
        return False
    return not is_hedged(answers[1]) and not is_negative(answers[1])


def distance_confirmed(text):
    """Rule (8) alone: a numeric estimate strictly below 1.5 m. 'about' does not block it."""
    import re
    numbers = [float(value) for value in re.findall(r"(\d+(?:\.\d+)?)\s*(?:meters|meter|m)\b", (text or "").lower())]
    return bool(numbers) and all(value < 1.5 for value in numbers)


def _pairs(observations):
    pairs = []
    for block in observations or []:
        question, _, answer = block.partition("\n")
        if question.startswith("Q: "):
            question = question[3:]
        if answer.startswith("A: "):
            answer = answer[3:]
        pairs.append((question.strip(), answer.strip()))
    return pairs


def _is_distance_question(question):
    low = question.lower()
    return "how far" in low or "meter" in low or "distance" in low


def _is_contrastive(question):
    low = question.lower()
    return "definitely" in low and ("similar shape" in low or "not another" in low)


def _clear_yes(answer):
    import re
    if is_hedged(answer) or is_negative(answer):
        return False
    return bool(re.search(r"\byes\b", (answer or "").lower()))


def history_allows_stop(observations):
    pairs = _pairs(observations)
    if not any(_is_distance_question(question) and distance_confirmed(answer) for question, answer in pairs):
        return False
    if not any(_is_contrastive(question) and _clear_yes(answer) for question, answer in pairs):
        return False
    index = 0
    while index < len(pairs):
        question, answer = pairs[index]
        if _is_distance_question(question):
            index += 1
            continue
        if is_hedged(answer) or is_negative(answer):
            if index + 1 >= len(pairs) or is_hedged(pairs[index + 1][1]) or is_negative(pairs[index + 1][1]):
                return False
            index += 2
        else:
            index += 1
    return True


def _status_code(exc):
    status = getattr(exc, "status_code", None)
    if status is None and getattr(exc, "response", None) is not None:
        status = getattr(exc.response, "status_code", None)
    try:
        return int(status)
    except (TypeError, ValueError):
        return None


def _retryable(status):
    return status == 429 or (status is not None and 500 <= status <= 599)


def _usage_value(usage, name):
    if usage is None:
        return None
    if isinstance(usage, dict):
        return usage.get(name)
    return getattr(usage, name, None)


def complete(client, model, messages, role, sleep=time.sleep, extra_body=None):
    """One chat call. Retry 429 and 5xx; a successful response is returned immediately."""
    payload = wire_messages(messages)
    delay = 2.0
    last = None
    for attempt in range(8):
        started = time.perf_counter()
        kwargs = {
            "model": model,
            "messages": payload,
            "temperature": 0,
            "stream": False,
        }
        if extra_body is not None:
            kwargs["extra_body"] = extra_body
        try:
            response = client.chat.completions.create(**kwargs)
        except Exception as exc:
            if not _retryable(_status_code(exc)):
                raise
            last = exc
            if attempt == 7:
                break
            sleep(min(delay, 60.0))
            delay = min(delay * 2.0, 60.0)
            continue
        usage = getattr(response, "usage", None)
        content = response.choices[0].message.content
        raw = "" if content is None else content if isinstance(content, str) else str(content)
        return {
            "role": role,
            "raw": raw,
            "prompt_tokens": _usage_value(usage, "prompt_tokens"),
            "completion_tokens": _usage_value(usage, "completion_tokens"),
            "latency": time.perf_counter() - started,
        }
    return {
        "role": role,
        "raw": "",
        "error": repr(last)[:300] if last else None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "latency": 0.0,
    }


def _caller(http, client, model, role, extra_body=None):
    if http is not None:
        return http

    def call(messages, _max_tokens):
        return complete(client or dashscope_client(), model, messages, role, extra_body=extra_body)

    return call


def _timed(http, messages, role):
    started = time.perf_counter()
    result = http(messages, None) or {}
    prompt = result.get("prompt_tokens")
    completion = result.get("completion_tokens")
    latency = result.get("latency")
    if latency is None:
        latency = time.perf_counter() - started
    return {
        "role": result.get("role") or role,
        "raw": result.get("raw") or "",
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "latency": latency,
        "parsed": None,
        "tokens": {"prompt": prompt, "completion": completion},
    }


def _token_total(calls):
    total = 0
    for call in calls:
        tokens = call.get("tokens") or {}
        total += tokens.get("prompt") or 0
        total += tokens.get("completion") or 0
    return total


def verify_fixed(episode, frame, http=None, client=None, model=None, extra_body=None, step=None):
    prompt, n_items = fixed_prompt(episode)
    messages = [{"role": "user", "content": [
        {"type": "image_path", "path": str(frame)},
        {"type": "text", "text": prompt},
    ]}]
    call = _timed(_caller(http, client, model, "fixed", extra_body), messages, "fixed")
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
            "rounds": 1,
            "decision": "stop" if accept else "continue",
            "parse_fail": parse_fail,
        },
    }


def verify_gt(episode, frame, http=None, client=None, model=None, extra_body=None, step=None):
    """Accept when this step's target is in view and within 1.5 m. No API."""
    from run_live import CLOSE_M, IN_VIEW_PX
    info = ((step or {}).get("roles") or {}).get("target") or {}
    dist = info.get("dist")
    accept = (info.get("px") or 0) >= IN_VIEW_PX and dist is not None and float(dist) <= CLOSE_M
    return {
        "accept": accept,
        "log": {
            "calls": [],
            "tokens": 0,
            "latency": 0.0,
            "raw": "",
            "rounds": 0,
            "decision": "stop" if accept else "continue",
            "parse_fail": False,
        },
    }


def verify_active(episode, frame, http=None, client=None, model=None, extra_body=None, step=None):
    system = _prompt("active_perception_system.txt")
    query = _prompt("active_perception_query.txt")
    answerer = _prompt("gpt-vision-active_perception_system.txt")
    ask = _caller(http, client, model, "questioner", extra_body)
    answer = _caller(http, client, model, "answerer", extra_body)
    observations = []
    calls = []
    accept = False
    parse_fail = False
    rounds = 0
    for round_index in range(ACTIVE_ROUNDS):
        current = "\n".join(observations) if observations else "No observations yet."
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": query.format(
                task_text=episode.get("task_text") or "",
                qa_history=current,
            )},
        ]
        rounds += 1
        call = _timed(ask, messages, "questioner")
        status, question = parse_status(call["raw"])
        call["parsed"] = None if status is None else str(status)
        call["parse_fail"] = status not in (0, 1, 2, 3)
        calls.append(call)
        if call["parse_fail"]:
            parse_fail = True
            break
        if status == 2:
            accept = history_allows_stop(observations)
            break
        if status in (0, 3):
            break
        if round_index == ACTIVE_ROUNDS - 1:
            break
        answered = _timed(answer, [
            {"role": "system", "content": answerer},
            {"role": "user", "content": [
                {"type": "image_path", "path": str(frame)},
                {"type": "text", "text": question},
            ]},
        ], "answerer")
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
            "rounds": rounds,
            "decision": "stop" if accept else "continue",
            "parse_fail": parse_fail,
        },
    }


VERIFIERS = {"fixed": verify_fixed, "active": verify_active, "gt": verify_gt}
