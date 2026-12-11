"""Offline verifiers. Tests inject a client; the default client is built only when a run asks for one."""

import base64
import json
import math
import re
import os
import time
from pathlib import Path

from build_general import phrase_parts, type_word

# MP5's activate_perception loop is `while True` and has no round cap.
# The questioner prompt allows 7 answered questions, then one final status.
ACTIVE_ROUNDS = 8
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
            elif part.get("type") == "image_bytes":
                encoded = base64.b64encode(part["data"]).decode()
                mime = part.get("mime") or "image/jpeg"
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{encoded}"},
                })
            else:
                parts.append(part)
        wired.append({"role": message["role"], "content": parts})
    return wired


def _llm_endpoint():
    """OpenAI-compatible endpoint. All three variables are required; otherwise DashScope stays in use."""
    base = (os.environ.get("LLM_BASE_URL") or "").strip()
    key = (os.environ.get("LLM_API_KEY") or "").strip()
    model = (os.environ.get("LLM_MODEL") or "").strip()
    if base and key and model:
        return base, key, model
    return None


def dashscope_client():
    from openai import OpenAI
    endpoint = _llm_endpoint()
    if endpoint:
        base, key, _model = endpoint
        return OpenAI(api_key=key, base_url=base)
    key = os.environ.get("VLM_API_KEY") or os.environ.get("DASHSCOPE_API_KEY")
    base_url = os.environ.get("VLM_BASE_URL") or os.environ.get("DASHSCOPE_BASE_URL")
    return OpenAI(api_key=key, base_url=base_url)


def _request_model(model):
    endpoint = _llm_endpoint()
    if endpoint:
        return endpoint[2]
    return model


def _request_extra(extra_body):
    """Drop DashScope thinking flags and attach reasoning effort only for the alternate endpoint."""
    if _llm_endpoint() is None:
        return extra_body
    body = dict(extra_body or {})
    body.pop("enable_thinking", None)
    effort = (os.environ.get("LLM_REASONING_EFFORT") or "").strip()
    if effort:
        body["reasoning"] = {"effort": effort}
    return body or None


def _starts(text, label):
    body = (text or "").lstrip().lower()
    if not body.startswith(label):
        return False
    rest = body[len(label):]
    return rest == "" or not rest[0].isalpha()


def answers_confirm(answers):
    """A leading Yes confirms, including when the sentence also says appears."""
    if not answers:
        return False
    if not _starts(answers[0], "uncertain"):
        return not _starts(answers[0], "no")
    if len(answers) < 2:
        return False
    return not _starts(answers[1], "uncertain") and not _starts(answers[1], "no")


def distance_confirmed(text):
    """Rule (8) alone: a numeric estimate strictly below 1.5 m. 'about' does not block it."""
    import re
    numbers = [float(value) for value in re.findall(r"(\d+(?:\.\d+)?)\s*(?:meters|meter|m)\b", (text or "").lower())]
    return bool(numbers) and all(value < 1.5 for value in numbers)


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


def _timeout_or_connection(exc):
    """OpenAI timeouts and connection errors, including the httpx timeout underneath."""
    current = exc
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for cls in type(current).mro():
            name = cls.__name__
            module = getattr(cls, "__module__", "") or ""
            if name in ("APITimeoutError", "APIConnectionError") and "openai" in module:
                return True
            if ("httpx" in module or "httpcore" in module) and "Timeout" in name:
                return True
        current = current.__cause__
    return False


def _usage_value(usage, name):
    if usage is None:
        return None
    if isinstance(usage, dict):
        return usage.get(name)
    return getattr(usage, name, None)


def _reasoning_tokens(usage):
    """Reasoning tokens when the response reports them, otherwise None."""
    if usage is None:
        return None
    direct = _usage_value(usage, "reasoning_tokens")
    if direct is not None:
        return direct
    for name in ("completion_tokens_details", "output_tokens_details"):
        value = _usage_value(_usage_value(usage, name), "reasoning_tokens")
        if value is not None:
            return value
    extra = _usage_value(usage, "model_extra")
    if isinstance(extra, dict):
        if extra.get("reasoning_tokens") is not None:
            return extra.get("reasoning_tokens")
        details = extra.get("completion_tokens_details") or extra.get("output_tokens_details") or {}
        if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
            return details.get("reasoning_tokens")
    return None


def complete(client, model, messages, role, sleep=time.sleep, extra_body=None, max_tokens=None):
    """One chat call. Retry 429, 5xx, timeouts, and connection errors; a success returns immediately."""
    payload = wire_messages(messages)
    model = _request_model(model)
    extra_body = _request_extra(extra_body)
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
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if extra_body is not None:
            kwargs["extra_body"] = extra_body
        try:
            response = client.chat.completions.create(**kwargs)
        except Exception as exc:
            if not (_retryable(_status_code(exc)) or _timeout_or_connection(exc)):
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
            "reasoning_tokens": _reasoning_tokens(usage),
            "latency": time.perf_counter() - started,
        }
    return {
        "role": role,
        "raw": "",
        "error": repr(last)[:300] if last else None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
        "latency": 0.0,
    }


def _caller(http, client, model, role, extra_body=None):
    if http is not None:
        return http

    def call(messages, max_tokens):
        return complete(client or dashscope_client(), model, messages, role, extra_body=extra_body, max_tokens=max_tokens)

    return call


def _timed(http, messages, role, max_tokens=None):
    started = time.perf_counter()
    result = http(messages, max_tokens) or {}
    prompt = result.get("prompt_tokens")
    completion = result.get("completion_tokens")
    reasoning = result.get("reasoning_tokens")
    latency = result.get("latency")
    if latency is None:
        latency = time.perf_counter() - started
    timed = {
        "role": result.get("role") or role,
        "raw": result.get("raw") or "",
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "latency": latency,
        "parsed": None,
        "tokens": {"prompt": prompt, "completion": completion, "reasoning": reasoning},
    }
    if result.get("error"):
        timed["error"] = result["error"]
    return timed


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


_NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
_DISTANCE_QUESTION = re.compile(r"\b(?:distance|how (?:far|close|many met(?:er|re)s)|within|far away)\b", re.I)
_OBSERVER = re.compile(r"\b(?:camera|you|your|observer|agent|viewer|here|robot)\b", re.I)
_METRIC = re.compile(rf"(?<![\w.+-])({_NUMBER})\s*(cm|centimet(?:er|re)s?|m|met(?:er|re)s?)\b", re.I)
_BARE = re.compile(rf"\s*(?:(?:about|approximately|roughly)\s+|~\s*)?({_NUMBER})\s*[.!]?\s*", re.I)


def answer_distance(question, answer):
    """Read a point estimate in metres from the answer to a camera-distance question."""
    if not _DISTANCE_QUESTION.search(question):
        return None
    reference = re.sub(r"\b(?:closest|nearest) to (?:you|the camera)\b", "", question, flags=re.I)
    if not _OBSERVER.search(reference) and re.search(r"\b(?:from|between|apart)\b", question, re.I):
        return None
    if re.search(rf"{_NUMBER}\s*(?:m(?:eters?)?\s*)?(?:[-–]|\bto\b)\s*{_NUMBER}", answer, re.I):
        return None
    estimates = []
    for match in _METRIC.finditer(answer):
        if re.search(r"(?:[<>≤≥]|\b(?:within|under|over|than|at least|at most))\s*$", answer[:match.start()], re.I):
            continue
        value = float(match[1]) / (100 if match[2].lower().startswith('c') else 1)
        if math.isfinite(value):
            estimates.append(value)
    if len(estimates) == 1:
        return estimates[0]
    bare = _BARE.fullmatch(answer)
    if bare and math.isfinite(float(bare[1])):
        return float(bare[1])
    return None


def question_dimension(question):
    """First matching keyword rule. The order keeps placement off the toggle word."""
    text = question or ""
    rules = (
        ("distance", r"\b(?:how far|how close|distance|met(?:er|re)s?|within\s+\d|far away)\b"),
        ("open", r"\b(?:open|closed|ajar)\b"),
        ("dirty", r"\b(?:dirty|clean)\b"),
        ("filled", r"\b(?:filled|empty|liquid)\b"),
        ("on", r"\b(?:turned on|turned off|switched on|switched off|toggled|on or off)\b"),
        ("near", r"\b(?:next to|beside|nearby|near)\b"),
        ("support", r"\b(?:on the|counter|sink|table|sofa|bed|desk|shelf|cabinet|dresser|island|nightstand)\b"),
        ("object", r"\b(?:which|visible|definitely a|what objects|is there a)\b"),
    )
    for name, pattern in rules:
        if re.search(pattern, text, re.I):
            return name
    return "other"


def verify_active(episode, frame, http=None, client=None, model=None, extra_body=None, step=None,
                  system_name="active_perception_system.txt", query_name="active_perception_query.txt",
                  final_decision=False, answerer_name="gpt-vision-active_perception_system.txt",
                  image_bytes=None):
    system = _prompt(system_name)
    query = _prompt(query_name)
    answerer = _prompt(answerer_name)
    image_part = (
        {"type": "image_bytes", "data": image_bytes, "mime": "image/jpeg"}
        if image_bytes is not None else
        {"type": "image_path", "path": str(frame)}
    )
    ask = _caller(http, client, model, "questioner", extra_body)
    answer = _caller(http, client, model, "answerer", extra_body)
    observations = []
    qa_trace = []
    estimated_distance = None
    calls = []
    accept = False
    parse_fail = False
    rounds = 0
    capped_open = False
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
            capped_open = final_decision and round_index == ACTIVE_ROUNDS - 1
            break
        if status == 2:
            accept = True
            break
        if status in (0, 3) or round_index == ACTIVE_ROUNDS - 1:
            capped_open = final_decision and round_index == ACTIVE_ROUNDS - 1 and status == 1
            break
        answered = _timed(answer, [
            {"role": "system", "content": answerer},
            {"role": "user", "content": [
                image_part,
                {"type": "text", "text": question},
            ]},
        ], "answerer")
        answered["parsed"] = "answer"
        answered["parse_fail"] = False
        calls.append(answered)
        qa_trace.append({"question": question, "answer": answered["raw"]})
        estimate = answer_distance(question, answered["raw"])
        if estimate is not None:
            estimated_distance = estimate
        observations.append(f"Q: {question}\nA: {answered['raw']}")
    final_status = None
    if capped_open:
        current = "\n".join(observations) if observations else "No observations yet."
        instruction = _prompt("c1_final_decision.txt").strip()
        call = _timed(ask, [
            {"role": "system", "content": system},
            {"role": "user", "content": query.format(
                task_text=episode.get("task_text") or "",
                qa_history=current,
            ) + "\n\n" + instruction},
        ], "final")
        call["role"] = "final"
        status, _question = parse_status(call["raw"])
        call["parsed"] = None if status is None else str(status)
        call["parse_fail"] = status not in (0, 1, 2, 3)
        calls.append(call)
        if status not in (0, 1, 2, 3):
            status = 0
            parse_fail = True
        else:
            parse_fail = False
        final_status = status
        accept = status == 2
    log = {
        "calls": calls,
        "tokens": _token_total(calls),
        "latency": sum(call["latency"] for call in calls),
        "raw": calls[-1]["raw"] if calls else "",
        "rounds": rounds,
        "decision": "stop" if accept else "continue",
        "parse_fail": parse_fail,
    }
    if final_decision:
        log["final_decision"] = capped_open
        log["final_status"] = final_status
    return {
        "estimated_distance": estimated_distance, "qa_trace": qa_trace,
        "accept": accept,
        "log": log,
    }


def verify_gated_active(episode, frame, http=None, client=None, model=None, extra_body=None, step=None,
                        system_name="active_perception_system.txt", query_name="active_perception_query.txt",
                        final_decision=False):
    category = type_word(episode["type"])
    prompt = f"Is a {category} clearly visible and close to the camera (about 1.5 m or less)? Reply only yes or no."
    messages = [{"role": "user", "content": [
        {"type": "image_path", "path": str(frame)}, {"type": "text", "text": prompt},
    ]}]
    gate = _timed(_caller(http, client, model, "gate", extra_body), messages, "gate", max_tokens=8)
    answer = gate["raw"].strip().lower()
    gate["parsed"] = answer if answer in ("yes", "no") else None
    gate["parse_fail"] = gate["parsed"] is None
    passed = answer == "yes"
    if passed:
        result = verify_active(
            episode, frame, http=http, client=client, model=model, extra_body=extra_body, step=step,
            system_name=system_name, query_name=query_name, final_decision=final_decision,
        )
        log = result["log"]
    else:
        log = dict(calls=[], tokens=0, latency=0.0, rounds=0, decision="continue",
                   raw=gate["raw"], parse_fail=gate["parse_fail"])
        if final_decision:
            log["final_decision"] = False
            log["final_status"] = None
        result = {"accept": False, "log": log, "estimated_distance": None, "qa_trace": []}
    log["calls"].insert(0, gate)
    log["tokens"] += _token_total([gate])
    log["latency"] += gate["latency"]
    log["gate_passed"] = passed
    log["gate_answer"] = gate["raw"].strip()
    return result


def _strip_fences(raw):
    return re.sub(r"```(?:json|JSON)?", "", raw or "").strip()


def _box_coords(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        coords = [float(value) for value in box]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in coords):
        return None
    return coords


def parse_boxes(raw, limit=3):
    """Normalized boxes, largest first. None means the reply was not box JSON."""
    text = _strip_fences(raw)
    starts = [index for index in (text.find("{"), text.find("[")) if index >= 0]
    if not starts:
        return None
    try:
        data, _end = json.JSONDecoder().raw_decode(text[min(starts):])
    except json.JSONDecodeError:
        return None
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict) and isinstance(data.get("objects"), list):
        items = data["objects"]
    elif isinstance(data, dict) and "bbox_2d" in data:
        items = [data]
    else:
        return None
    boxes = []
    for item in items:
        if not isinstance(item, dict):
            continue
        coords = _box_coords(item.get("bbox_2d"))
        if coords is not None:
            boxes.append(coords)
    boxes.sort(key=lambda box: abs((box[2] - box[0]) * (box[3] - box[1])), reverse=True)
    return boxes[:limit]


def _pixel(value, limit):
    pixel = int(round(float(value) / 1000.0 * limit))
    return max(0, min(limit - 1, pixel))


def boxed_image(frame, box):
    """Copy of the frame with one red rectangle. No other mark is drawn."""
    from PIL import Image, ImageDraw
    image = Image.open(frame).convert("RGB")
    width, height = image.size
    left, right = sorted((_pixel(box[0], width), _pixel(box[2], width)))
    top, bottom = sorted((_pixel(box[1], height), _pixel(box[3], height)))
    ImageDraw.Draw(image).rectangle([left, top, right, bottom], outline=(255, 0, 0), width=3)
    return image


def boxed_jpeg(frame, box):
    import io
    buffer = io.BytesIO()
    boxed_image(frame, box).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def _questioner_status(log):
    found = None
    for call in log.get("calls") or []:
        if call.get("role") != "questioner":
            continue
        parsed = call.get("parsed")
        found = None if parsed is None else int(parsed)
    return found


def _first_error(calls):
    for call in calls or []:
        if call.get("error"):
            return call["error"]
    return None


def _c2_shell(calls, gate, **fields):
    log = {
        "calls": calls, "tokens": _token_total(calls),
        "latency": sum(call["latency"] for call in calls),
        "raw": fields.pop("raw", ""),
        "rounds": sum(1 for call in calls if call.get("role") == "questioner"),
        "decision": "continue", "parse_fail": False, "gate_passed": fields.pop("gate_passed"),
        "gate_answer": gate["raw"].strip(), "localized": fields.pop("localized"),
        "boxes": [], "box_results": [], "accepted_box": None,
        "no_box": False, "boxes_judged": 0, "fallback": False,
    }
    log.update(fields)
    return log


def localize_prompt(category):
    """The C2 localize request. The category word is the only substitution."""
    return (
        "Find every " + category + " in the image. Reply with JSON only: "
        + '{"objects": [{"bbox_2d": [x1, y1, x2, y2]}]}. '
        + 'Coordinates are 0-1000 normalized. If there is none, reply {"objects": []}.'
    )


def grounding_prompt(category):
    """Qwen-style grounding request. The category word is the only substitution."""
    return (
        "Locate every " + category + " in the image and output their bounding boxes in JSON "
        + 'as a list of objects, each with "bbox_2d" (0-1000 normalized) and "label".'
    )


def image_box_prompt(category):
    """2D image boxes only. The category word is the only substitution."""
    return (
        "Locate every " + category + " in the image. Output 2D image boxes only. "
        + "Reply with JSON only, as a list of objects, each with "
        + '"bbox_2d" and "label". '
        + '"bbox_2d" must be exactly four numbers [x1, y1, x2, y2], 0-1000 normalized, with x1 < x2 and y1 < y2. '
        + "Do not output 3D boxes."
    )


def c2_localize_prompt(category):
    """2D grounding request. The category word is the only substitution."""
    return (
        "Locate every " + category + " in this image and output the bbox coordinates in JSON format. "
        + "Use 2D image boxes only: each bbox_2d is exactly four numbers [x1, y1, x2, y2], 0-1000 normalized. "
        + 'Example reply for a different image: [{"bbox_2d": [412, 380, 530, 560], "label": "mug"}]. '
        + "If there is none, reply []."
    )


LOCALIZE_REASK = (
    "Your reply contains boxes that are not 2D image boxes. "
    "Reply again with 2D boxes only: each bbox_2d is exactly four numbers "
    "[x1, y1, x2, y2], 0-1000 normalized, x1 < x2, y1 < y2."
)


def _ordered_2d(raw, limit=3):
    """Class, whether every box is a valid 2D image box, those boxes, and any 9-number boxes."""
    from localize_recall import classify_reply
    label, vectors = classify_reply(raw)
    nines = [box for box in vectors if len(box) == 9]
    if label == "empty":
        return label, True, [], nines
    if label != "2d":
        return label, False, [], nines
    ordered = []
    for box in vectors:
        if not (box[0] < box[2] and box[1] < box[3]):
            return label, False, [], nines
        ordered.append(box)
    ordered.sort(key=lambda box: (box[2] - box[0]) * (box[3] - box[1]), reverse=True)
    return label, True, ordered[:limit], nines


def verify_c2(episode, frame, http=None, client=None, model=None, extra_body=None, step=None):
    """Gate, then localize. Boxed C Q&A, or the frozen full-frame Q&A when localize finds nothing."""
    category = type_word(episode["type"])
    gate_prompt = f"Is a {category} clearly visible and close to the camera (about 1.5 m or less)? Reply only yes or no."
    gate = _timed(_caller(http, client, model, "gate", extra_body), [
        {"role": "user", "content": [
            {"type": "image_path", "path": str(frame)}, {"type": "text", "text": gate_prompt},
        ]},
    ], "gate", max_tokens=8)
    answer = gate["raw"].strip().lower()
    gate["parsed"] = answer if answer in ("yes", "no") else None
    gate["parse_fail"] = gate["parsed"] is None
    calls = [gate]
    if gate.get("error"):
        log = _c2_shell(calls, gate, gate_passed=False, localized=False, raw=gate["raw"], frame_error=gate["error"])
        return {"accept": False, "log": log, "estimated_distance": None, "qa_trace": []}
    if answer != "yes":
        log = _c2_shell(
            calls, gate, gate_passed=False, localized=False, raw=gate["raw"], parse_fail=gate["parse_fail"],
        )
        return {"accept": False, "log": log, "estimated_distance": None, "qa_trace": []}
    localize_text = c2_localize_prompt(category)
    messages = [{"role": "user", "content": [
        {"type": "image_path", "path": str(frame)}, {"type": "text", "text": localize_text},
    ]}]
    attempts = []
    three_d = []
    localize = None
    valid = False
    boxes = []
    for turn in range(3):
        localize = _timed(_caller(http, client, model, "localize", extra_body), messages, "localize")
        calls.append(localize)
        if localize.get("error"):
            log = _c2_shell(
                calls, gate, gate_passed=True, localized=True, raw=localize["raw"],
                frame_error=localize["error"], localize_raw=localize["raw"],
                localize_attempts=attempts, localize_reasks=max(0, len(calls) - 2),
                localize_3d=three_d,
            )
            return {"accept": False, "log": log, "estimated_distance": None, "qa_trace": []}
        label, valid, boxes, nines = _ordered_2d(localize["raw"])
        attempts.append(label)
        if nines:
            three_d.append({"raw": localize["raw"], "boxes": nines})
        localize["parsed"] = label
        localize["parse_fail"] = label == "parse_fail"
        if valid or turn == 2:
            break
        messages = messages + [
            {"role": "assistant", "content": localize["raw"]},
            {"role": "user", "content": LOCALIZE_REASK},
        ]
    reasks = len(attempts) - 1
    final = attempts[-1]
    if valid and boxes:
        localize_status = "boxes"
    elif valid:
        localize_status = "empty"
    else:
        localize_status = "invalid_after_retry"
    localize_fields = dict(
        localize_status=localize_status, localize_raw=localize["raw"],
        localize_attempts=attempts, localize_reasks=reasks, localize_final=final,
        localize_3d=three_d, invalid_after_retry=localize_status == "invalid_after_retry",
    )
    if localize_status != "boxes":
        result = verify_active(
            episode, frame, http=http, client=client, model=model, extra_body=extra_body, step=step,
        )
        calls.extend(result["log"].get("calls") or [])
        error = _first_error(calls)
        accept = bool(result["accept"]) and error is None
        log = _c2_shell(
            calls, gate, gate_passed=True, localized=True, raw=result["log"].get("raw") or "",
            parse_fail=result["log"].get("parse_fail", False),
            decision="stop" if accept else "continue",
            no_box=localize_status == "empty", fallback=True, **localize_fields,
        )
        if error:
            log["frame_error"] = error
        return {
            "accept": accept, "log": log,
            "estimated_distance": None if error else result.get("estimated_distance"),
            "qa_trace": [] if error else (result.get("qa_trace") or []),
        }
    box_results = []
    accepted_box = None
    qa_trace = []
    estimated_distance = None
    accept = False
    parse_fail = False
    raw = ""
    error = None
    for index, box in enumerate(boxes):
        result = verify_active(
            episode, frame, http=http, client=client, model=model, extra_body=extra_body, step=step,
            system_name="c2_perception_system.txt", answerer_name="c2_answerer_system.txt",
            image_bytes=boxed_jpeg(frame, box),
        )
        status = _questioner_status(result["log"])
        box_results.append({
            "bbox_2d": box, "status": status, "accepted": bool(result["accept"]),
            "qa": result.get("qa_trace") or [],
        })
        calls.extend(result["log"].get("calls") or [])
        qa_trace = result.get("qa_trace") or []
        estimated_distance = result.get("estimated_distance")
        parse_fail = result["log"].get("parse_fail", False)
        raw = result["log"].get("raw") or ""
        error = _first_error(result["log"].get("calls") or [])
        if error:
            accept = False
            break
        if result["accept"]:
            accept = True
            accepted_box = {"index": index, "bbox_2d": box}
            break
    log = _c2_shell(
        calls, gate, gate_passed=True, localized=True, raw=raw, parse_fail=parse_fail,
        decision="stop" if accept else "continue",
        boxes=boxes, box_results=box_results, accepted_box=accepted_box,
        boxes_judged=len(box_results), **localize_fields,
    )
    if error:
        log["frame_error"] = error
        accept = False
        log["decision"] = "continue"
    return {"accept": accept, "log": log, "estimated_distance": estimated_distance, "qa_trace": qa_trace}


def verify_c1(episode, frame, http=None, client=None, model=None, extra_body=None, step=None):
    """Gate, then C's questioner without the contrastive check, plus one capped final decision."""
    return verify_gated_active(
        episode, frame, http=http, client=client, model=model, extra_body=extra_body, step=step,
        system_name="c1_perception_system.txt", final_decision=True,
    )


def verify_gated_nodist(episode, frame, http=None, client=None, model=None, extra_body=None, step=None):
    """Gate, then the questioner who is told not to ask about distance."""
    category = type_word(episode["type"])
    prompt = f"Is a {category} clearly visible and close to the camera (about 1.5 m or less)? Reply only yes or no."
    messages = [{"role": "user", "content": [
        {"type": "image_path", "path": str(frame)}, {"type": "text", "text": prompt},
    ]}]
    gate = _timed(_caller(http, client, model, "gate", extra_body), messages, "gate", max_tokens=8)
    answer = gate["raw"].strip().lower()
    gate["parsed"] = answer if answer in ("yes", "no") else None
    gate["parse_fail"] = gate["parsed"] is None
    passed = answer == "yes"
    if passed:
        result = verify_active(
            episode, frame, http=http, client=client, model=model, extra_body=extra_body, step=step,
            system_name="gated_nodist_system.txt", query_name="gated_nodist_query.txt",
        )
        log = result["log"]
    else:
        log = dict(calls=[], tokens=0, latency=0.0, rounds=0, decision="continue",
                   raw=gate["raw"], parse_fail=gate["parse_fail"])
        result = {"accept": False, "log": log, "estimated_distance": None, "qa_trace": []}
    log["calls"].insert(0, gate)
    log["tokens"] += _token_total([gate])
    log["latency"] += gate["latency"]
    log["gate_passed"] = passed
    log["gate_answer"] = gate["raw"].strip()
    log["distance_questions"] = [
        item["question"] for item in result.get("qa_trace") or []
        if question_dimension(item.get("question")) == "distance"
    ]
    return result


VERIFIERS = {
    "fixed": verify_fixed,
    "active": verify_active,
    "gt": verify_gt,
    "gated": verify_gated_active,
    "c1": verify_c1,
    "c2": verify_c2,
    "gated_nodist": verify_gated_nodist,
}
