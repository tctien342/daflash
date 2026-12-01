#!/usr/bin/env python3
"""Physical Chat acceptance *client* for API-01/API-04/SLT-04/DEV-02.

Single standard-library file: it is uploaded and run beside a preloaded serving
binary, so it imports nothing from this repository.

Two streams against an explicitly configured loopback port:

1. Open a stream, read only the `role` frame, then close the connection. What
   this proves is limited to what the wire shows: the frame arrived and the client
   closed. Whether the internal step was cancelled or drained is **not observable**
   here, and a different response ID later does not establish absence of carryover.
2. Open a new stream: bounded retries on a pre-200 `429` while draining the error
   body, then a strict ordered check of role -> deltas -> finish -> usage -> DONE
   -> EOF under one absolute monotonic deadline.

Two separate outcomes are reported, because they answer different questions:

* ``protocol_ok`` — the stream was structurally conformant and terminated cleanly.
* ``text_qualified`` — nonempty generated text actually arrived. A legal
  immediate stop commits nothing, so it is a valid protocol outcome and *not*
  evidence of text; it leaves ``text_qualified`` false and the CLI exits 1.

Whitespace is text. Counts are strict integers (a bool or a float is a failure).
``finish_reason`` "length" must report ``completion_tokens == max_tokens``.
No throughput or latency is measured, and the client never claims a clean
terminal state when its own deadline fired instead of observing EOF.

    python3 check_cpu_chat.py --port 41234 [--expect-prompt-tokens 54] --binary /path/to/daflash
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import socket
import sys
import time
import unicodedata

MODEL = "qwen3.8-flash-next"
PATH = "/v1/chat/completions"
MAX_TOKENS = 2
QUALITY_HEADER = "X-Engine-Quality"
QUALITY_VALUE = "lossless"

SERVER_GENERATION_BUDGET = 30 * 60      # chat.rs GENERATION_BUDGET, unchanged
GATE_TIMEOUT = SERVER_GENERATION_BUDGET + 60
RETRY_LIMIT = 6
RETRY_BACKOFF = 0.5

# Bounds so a hostile or broken peer cannot grow this process without limit.
MAX_HEAD_BYTES = 64 * 1024
MAX_FRAME_BYTES = 256 * 1024
MAX_TOTAL_BYTES = 16 * 1024 * 1024
MAX_FRAMES = 100_000
STORE_LIMIT = 4096                      # bounded diagnostic copy only

PHASE_ROLE = "expect_role"
PHASE_DELTAS = "deltas"
PHASE_FINISH = "expect_finish"
PHASE_USAGE = "expect_usage"
PHASE_DONE = "done"


class WireFailure(Exception):
    """A violated condition with a stable machine-readable code."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


class Recorder:
    def __init__(self):
        self.checks: dict[str, bool] = {}

    def require(self, name: str, condition: bool, detail: str = "") -> None:
        self.checks[name] = bool(condition)
        if not condition:
            raise WireFailure(name, detail)

    def record(self, name: str, value: bool) -> None:
        self.checks[name] = bool(value)


def strict_int(value) -> bool:
    """True only for a JSON integer: bool and float are not counts."""
    return type(value) is int


def remaining(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise WireFailure("gate_timeout", "absolute deadline passed")
    return left


def require_loopback(host: str) -> str:
    """Accept only a loopback IP literal, never a hostname that may resolve away."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        raise WireFailure("host_not_a_literal",
                          f"{host!r} is not an IP literal")
    if not address.is_loopback:
        raise WireFailure("host_not_loopback", host)
    return host


def build_request(model: str, content: str, max_tokens: int,
                  include_usage: bool, host: str = "127.0.0.1") -> bytes:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "stream": True,
    }
    if include_usage:
        body["stream_options"] = {"include_usage": True}
    encoded = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode()
    head = (
        f"POST {PATH} HTTP/1.1\r\n"
        f"Host: {host}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(encoded)}\r\n"
        f"{QUALITY_HEADER}: {QUALITY_VALUE}\r\n"
        f"\r\n"
    ).encode()
    return head + encoded


def connect(host: str, port: int, deadline: float) -> socket.socket:
    sock = socket.create_connection((host, port), timeout=min(10.0, remaining(deadline)))
    sock.settimeout(remaining(deadline))
    return sock


def read_head(sock: socket.socket, deadline: float) -> tuple[int, dict[str, str], bytes]:
    buffer = b""
    while b"\r\n\r\n" not in buffer:
        if len(buffer) > MAX_HEAD_BYTES:
            raise WireFailure("response_head_too_large")
        sock.settimeout(remaining(deadline))
        chunk = sock.recv(4096)
        if not chunk:
            raise WireFailure("connection_closed_before_head", f"{len(buffer)} bytes")
        buffer += chunk
    head, _, rest = buffer.partition(b"\r\n\r\n")
    if len(head) > MAX_HEAD_BYTES:
        raise WireFailure("response_head_too_large")
    lines = head.split(b"\r\n")
    try:
        version, status, *_ = lines[0].decode("latin-1").split(" ", 2)
        status_code = int(status)
    except (ValueError, IndexError):
        raise WireFailure("malformed_status_line", lines[0][:80].decode("latin-1"))
    if version != "HTTP/1.1":
        raise WireFailure("unexpected_http_version", version)
    headers = {}
    for line in lines[1:]:
        name, _, value = line.decode("latin-1").partition(":")
        headers[name.strip().lower()] = value.strip()
    return status_code, headers, rest


def read_body(sock: socket.socket, headers: dict[str, str], already: bytes,
              deadline: float) -> bytes:
    raw = headers.get("content-length", "0")
    if not raw.isdigit():
        raise WireFailure("malformed_content_length", raw)
    length = int(raw)
    if length > MAX_TOTAL_BYTES:
        raise WireFailure("error_body_too_large", str(length))
    body = bytearray(already)
    while len(body) < length:
        sock.settimeout(remaining(deadline))
        chunk = sock.recv(min(65536, length - len(body)))
        if not chunk:
            raise WireFailure("error_body_truncated", f"{len(body)} of {length}")
        body.extend(chunk)
    return bytes(body[:length])


def decode_frame(raw: bytes) -> tuple[str, dict | None]:
    try:
        text = raw.decode("utf-8", "strict")
    except UnicodeDecodeError as exc:
        raise WireFailure("frame_not_utf8", str(exc))
    if not text.startswith("data: "):
        raise WireFailure("frame_not_data_field", text[:60])
    payload = text[len("data: "):]
    if payload == "[DONE]":
        return "done", None
    try:
        value = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise WireFailure("frame_not_json", f"{exc.msg} in {payload[:60]}")
    if not isinstance(value, dict):
        raise WireFailure("frame_payload_not_object")
    return "chunk", value


def delta_channel(delta: dict) -> str | None:
    """Exactly one typed channel, or None for the role and empty finish deltas."""
    if not delta:
        return None
    keys = set(delta)
    if keys == {"content"}:
        return "content"
    if keys == {"reasoning_content"}:
        return "reasoning"
    if keys == {"role"}:
        return None
    raise WireFailure("delta_not_typed", ",".join(sorted(keys)))


def pump(sock: socket.socket, buffer: bytes, deadline: float, state: dict):
    """Yield complete frames, then return once the peer closes (EOF)."""
    pending = bytearray(buffer)
    while True:
        while b"\n\n" in pending:
            frame, _, rest = bytes(pending).partition(b"\n\n")
            pending = bytearray(rest)
            state["frames"] += 1
            state["total"] += len(frame) + 2
            if state["frames"] > MAX_FRAMES:
                raise WireFailure("too_many_frames", str(state["frames"]))
            if state["total"] > MAX_TOTAL_BYTES:
                raise WireFailure("response_too_large", str(state["total"]))
            state["digest"].update(frame + b"\n\n")
            if len(state["stored"]) < STORE_LIMIT:
                room = STORE_LIMIT - len(state["stored"])
                state["stored"] += frame[:room]
            yield frame
        sock.settimeout(remaining(deadline))
        chunk = sock.recv(65536)
        if not chunk:
            if pending:
                raise WireFailure("unterminated_frame_at_eof", f"{len(pending)} bytes")
            state["eof"] = True
            return
        pending.extend(chunk)
        if len(pending) > MAX_FRAME_BYTES:
            raise WireFailure("frame_too_large", str(len(pending)))


# --------------------------------------------------------------------- stream 1
def cancel_after_role_frame(host: str, port: int, model: str, content: str,
                            max_tokens: int, record: Recorder,
                            deadline: float) -> dict:
    request = build_request(model, content, max_tokens, include_usage=False,
                            host=host)
    sock = connect(host, port, deadline)
    observed = {"role_frame_index": None, "id": None, "frames_read": 0,
                "request_sha256": hashlib.sha256(request).hexdigest(), "closed_by": "client",
                "eof_observed": False}
    try:
        sock.sendall(request)
        status, headers, rest = read_head(sock, deadline)
        record.require("cancelled_stream_status_200", status == 200, f"status {status}")
        record.require("cancelled_stream_is_sse",
                       headers.get("content-type", "").startswith("text/event-stream"),
                       headers.get("content-type", ""))
        state = {"frames": 0, "total": len(rest), "digest": hashlib.sha256(),
                 "stored": bytearray(), "eof": False}
        for frame in pump(sock, rest, deadline, state):
            observed["frames_read"] = state["frames"]
            event, payload = decode_frame(frame)
            if event == "done":
                raise WireFailure("cancelled_stream_completed_before_role_frame")
            choices = payload.get("choices")
            record.require("cancelled_stream_single_choice", isinstance(choices, list)
                           and len(choices) == 1 and isinstance(choices[0], dict))
            delta = choices[0].get("delta")
            record.require("cancelled_stream_delta_object", isinstance(delta, dict))
            if observed["id"] is None:
                observed["id"] = payload.get("id")
            if delta.get("role") == "assistant":
                observed["role_frame_index"] = state["frames"]
                observed["role_frame_has_no_text"] = not (
                    {"content", "reasoning_content"} & set(delta))
                break
            if state["frames"] > 4:
                raise WireFailure("role_frame_not_reached", "no role frame in 4 frames")
        observed["eof_observed"] = state["eof"]
        record.require("cancelled_stream_role_frame_seen",
                       observed["role_frame_index"] == 1,
                       f"index {observed['role_frame_index']}")
        record.require("cancelled_stream_role_frame_has_no_text",
                       observed.get("role_frame_has_no_text") is True)
        record.require("cancelled_stream_identity_present", isinstance(observed["id"], str)
                       and bool(observed["id"]))
    finally:
        sock.close()
    observed["terminal_state"] = "closed_by_client_after_role_frame"
    observed["active_step_cancellation_observable"] = False
    return observed


# --------------------------------------------------------------------- stream 2
def new_stream(host: str, port: int, model: str, content: str, max_tokens: int,
               record: Recorder, cancelled_id: str | None, deadline: float,
               retry_limit: int, retry_backoff: float, include_usage: bool = True,
               sleep=time.sleep, observed: dict | None = None) -> dict:
    request = build_request(model, content, max_tokens, include_usage, host=host)
    observed = observed if observed is not None else {}
    observed.update({"attempts": 0, "retry_statuses": [], "drained_error_bytes": [],
                "id": None, "model_echo": None, "frames": 0,
                "deltas": {"content": 0, "reasoning": 0}, "content": "",
                "reasoning": "", "finish_reasons": [], "usage": None,
                "done_count": 0, "after_done_frames": 0, "eof_observed": False,
                "request_sha256": hashlib.sha256(request).hexdigest(),
                "raw_sha256": None, "terminal_state": "incomplete"})
    sock = None
    status, headers = None, {}
    try:
        for attempt in range(1, retry_limit + 1):
            observed["attempts"] = attempt
            sock = connect(host, port, deadline)
            sock.sendall(request)
            status, headers, rest = read_head(sock, deadline)
            if status != 429:
                break
            observed["retry_statuses"].append(429)
            body = read_body(sock, headers, rest, deadline)
            observed["drained_error_bytes"].append(len(body))
            try:
                code = json.loads(body).get("error", {}).get("code")
            except (json.JSONDecodeError, AttributeError):
                code = None
            observed.setdefault("retry_error_codes", []).append(code)
            record.require("retries_were_slot_full", code == "slot_full")
            sock.close()
            sock = None
            if attempt < retry_limit and retry_backoff:
                sleep(min(remaining(deadline), retry_backoff * attempt))
        record.require("retry_budget_respected", sock is not None,
                       f"{retry_limit} attempts all 429")
        record.require("retries_were_slot_full",
                       all(code == "slot_full"
                           for code in observed.get("retry_error_codes", [])))
        record.require("second_stream_status_200", status == 200, f"status {status}")
        record.require("second_stream_is_sse",
                       headers.get("content-type", "").startswith("text/event-stream"),
                       headers.get("content-type", ""))
        state = {"frames": 0, "total": len(rest), "digest": hashlib.sha256(),
                 "stored": bytearray(), "eof": False}
        phase = _consume_stream(sock, rest, deadline, state, record, observed,
                               cancelled_id, include_usage)
        observed["frames"] = state["frames"]
        observed["raw_sha256"] = state["digest"].hexdigest()
        record.require("done_frame_seen", phase == PHASE_DONE, phase)
        # `pump` only returns after the peer closed, so this EOF is observed
        # rather than substituted by a timeout.
        observed["eof_observed"] = True
        observed["terminal_state"] = "eof_after_done"
        record.require("terminal_state_clean",
                       observed["terminal_state"] == "eof_after_done")
    except WireFailure:
        if sock is not None:
            sock.close()
        raise
    finally:
        if sock is not None:
            sock.close()
    _finish_checks(observed, record, max_tokens, include_usage)
    return observed


def _consume_stream(sock, rest, deadline, state, record, observed, cancelled_id,
                    include_usage) -> str:
    phase = PHASE_ROLE
    seen_usage_expected = include_usage
    for frame in pump(sock, rest, deadline, state):
        observed["frames"] = state["frames"]   # published while consuming
        if observed["done_count"]:
            observed["after_done_frames"] += 1
            raise WireFailure("frame_after_done")
        event, payload = decode_frame(frame)
        if event == "done":
            expected = PHASE_USAGE if seen_usage_expected else PHASE_FINISH
            record.require("done_after_usage_or_finish", phase == expected,
                           f"phase {phase}, expected {expected}")
            observed["done_count"] += 1
            phase = PHASE_DONE
            continue
        phase = _consume_chunk(payload, observed, record, cancelled_id, phase,
                               seen_usage_expected)
    return phase


def _consume_chunk(payload, observed, record, cancelled_id, phase,
                   usage_expected) -> str:
    first = observed["id"] is None
    if first:
        observed["id"] = payload.get("id")
        record.require("response_identity_present",
                       isinstance(observed["id"], str) and bool(observed["id"]))
        # A distinct ID is a protocol observation only. It does not establish
        # that no state carried over from the cancelled stream.
        record.record("response_identity_differs_from_cancelled",
                      observed["id"] != cancelled_id)
    else:
        record.require("single_id_across_frames", payload.get("id") == observed["id"],
                       f"{payload.get('id')} != {observed['id']}")
    if observed["model_echo"] is None:
        observed["model_echo"] = payload.get("model")
    record.require("object_is_chat_completion_chunk",
                   payload.get("object") == "chat.completion.chunk",
                   str(payload.get("object")))
    record.require("created_is_integer", strict_int(payload.get("created")),
                   repr(payload.get("created")))
    usage = payload.get("usage")
    choices = payload.get("choices")
    if usage is not None:
        record.require("usage_after_finish_only", phase == PHASE_FINISH,
                       f"usage in phase {phase}")
        record.require("usage_frame_has_no_choices", choices == [], f"{choices!r}")
        observed["usage"] = usage
        return PHASE_USAGE
    record.require("choices_is_single_element",
                   isinstance(choices, list) and len(choices) == 1,
                   repr(choices)[:60])
    choice = choices[0]
    record.require("choice_is_object", isinstance(choice, dict))
    record.require("choice_index_zero", strict_int(choice.get("index")) and choice["index"] == 0)
    delta = choice.get("delta")
    record.require("delta_is_object", isinstance(delta, dict))
    channel = delta_channel(delta)
    finish = choice.get("finish_reason")
    if finish is not None:
        record.require("finish_after_role_only", phase == PHASE_DELTAS,
                       f"finish in phase {phase}")
        record.require("finish_reason_supported", finish in ("stop", "length"),
                       str(finish))
        record.require("finish_frame_has_empty_delta", not delta,
                       f"delta on finish frame: {delta!r}")
        observed["finish_reasons"].append(finish)
        return PHASE_FINISH
    if channel is None:
        record.require("role_frame_is_first", phase == PHASE_ROLE
                       and observed["frames"] == 1,
                       f"role delta in phase {phase}")
        record.require("role_delta_is_assistant", delta.get("role") == "assistant",
                       str(delta.get("role")))
        observed["role_frame_seen"] = True
        return PHASE_DELTAS
    if phase == PHASE_ROLE:
        record.require("role_frame_is_first", False,
                       "text delta arrived before the role frame")
    record.require("text_delta_after_role", phase == PHASE_DELTAS, f"phase {phase}")
    key = "reasoning_content" if channel == "reasoning" else channel
    text = delta[key]
    record.require(f"{channel}_delta_is_text", isinstance(text, str))
    if channel == "content":
        observed["content"] += text
    else:
        observed["reasoning"] += text
    observed["deltas"][channel] += 1
    return PHASE_DELTAS


def _finish_checks(observed, record, max_tokens, include_usage) -> None:
    record.require("role_frame_seen", observed.get("role_frame_seen") is True)
    record.require("exactly_one_finish_frame", len(observed["finish_reasons"]) == 1,
                   f"{len(observed['finish_reasons'])} finish frames")
    record.require("done_exactly_once", observed["done_count"] == 1,
                   f"{observed['done_count']} done frames")
    usage = observed["usage"]
    if include_usage:
        record.require("usage_present", isinstance(usage, dict),
                       "include_usage was requested")
    if not isinstance(usage, dict):
        return
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    record.require("usage_prompt_tokens_is_integer", strict_int(prompt), repr(prompt))
    record.require("usage_completion_tokens_is_integer", strict_int(completion),
                   repr(completion))
    record.require("usage_total_tokens_is_integer", strict_int(total), repr(total))
    record.require("usage_counts_nonnegative",
                   isinstance(prompt, int) and isinstance(completion, int)
                   and not isinstance(prompt, bool) and not isinstance(completion, bool)
                   and prompt >= 0 and completion >= 0,
                   f"{prompt}/{completion}")
    finish = observed["finish_reasons"][0] if observed["finish_reasons"] else None
    if finish == "length":
        record.require("length_finish_consumed_the_requested_bound",
                       strict_int(completion) and completion == max_tokens,
                       f"completion {completion} != max_tokens {max_tokens}")
    record.require("completion_within_requested_bound",
                   strict_int(completion) and 0 <= completion <= max_tokens,
                   f"{completion} outside 0..={max_tokens}")
    both = strict_int(prompt) and strict_int(completion)
    record.require("usage_total_equals_prompt_plus_completion",
                   both and total == prompt + completion,
                   f"{total} != {prompt} + {completion}" if both else "non-integer counts")
    details = usage.get("prompt_tokens_details")
    record.require("usage_reports_cache_details",
                   isinstance(details, dict) and strict_int(details.get("cached_tokens")),
                   repr(details))
    record.require("cold_stream_has_no_cached_tokens", details["cached_tokens"] == 0)
    text = observed["content"] + observed["reasoning"]
    record.require("text_requires_committed_token", not text or completion > 0)
    record.require("utf8_text_is_wellformed", _utf8_ok(text), "invalid text")
    observed["completion_tokens"] = completion
    observed["prompt_tokens"] = prompt
    observed["generated_bytes"] = len(text.encode("utf-8"))
    # Whitespace is text. Only a zero-length generation channel is "no text".
    observed["text_present"] = len(text) > 0
    observed["protocol_outcome"] = "valid_immediate_stop" if observed[
        "completion_tokens"] == 0 else "valid_text_generation"
    observed["cross_request_carryover_observable"] = False


def _utf8_ok(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return all(unicodedata.category(c) != "Cs" for c in text)


# ------------------------------------------------------------------------ entry
def check(host: str, port: int, model: str = MODEL, content: str = "Hello?",
          max_tokens: int = MAX_TOKENS, retry_limit: int = RETRY_LIMIT,
          retry_backoff: float = RETRY_BACKOFF, sleep=time.sleep,
          expect_prompt_tokens: int | None = None,
          gate_timeout: float = GATE_TIMEOUT,
          identities: dict | None = None) -> dict:
    record = Recorder()
    deadline = time.monotonic() + gate_timeout
    receipt = {"ok": False, "protocol_ok": False, "text_qualified": False,
               "checks": record.checks, "observations": {}, "failure": None,
               "identities": identities or {},
               "limits": {"gate_timeout_seconds": gate_timeout,
                          "server_generation_budget_seconds": SERVER_GENERATION_BUDGET,
                          "gate_covers_server_budget":
                              gate_timeout > SERVER_GENERATION_BUDGET,
                          "throughput_or_latency_measured": False,
                          "max_tokens": max_tokens,
                          "retry_limit": retry_limit,
                          "prompt_tokens_expectation":
                              expect_prompt_tokens if expect_prompt_tokens
                              else "not-pinned"},
               "wire": {"endpoint": PATH, "model": model,
                        "quality_header": {QUALITY_HEADER: QUALITY_VALUE}}}
    try:
        require_loopback(host)
        first = cancel_after_role_frame(host, port, model, content, max_tokens,
                                        record, deadline)
        receipt["observations"]["cancelled_stream"] = first
        stream = receipt["observations"].setdefault("second_stream", {})
        second = new_stream(host, port, model, content, max_tokens, record,
                            first["id"], deadline, retry_limit, retry_backoff,
                            sleep=sleep, observed=stream)
        if expect_prompt_tokens is not None:
            record.require("usage_prompt_tokens_match_configured",
                           second.get("prompt_tokens") == expect_prompt_tokens,
                           f"{second.get('prompt_tokens')} != {expect_prompt_tokens}")
        receipt["protocol_ok"] = all(record.checks.values())
        receipt["text_qualified"] = bool(second.get("text_present"))
        if receipt["protocol_ok"] and not receipt["text_qualified"]:
            receipt["failure"] = {"code": "text_absent",
                                  "detail": "protocol valid but no generated text; "
                                            "an immediate stop is not evidence of text"}
        elif not receipt["protocol_ok"]:
            receipt["failure"] = {"code": "check_failed",
                                  "detail": ",".join(k for k, v in record.checks.items()
                                                     if not v)}
        receipt["ok"] = receipt["protocol_ok"] and receipt["text_qualified"]
    except (WireFailure, socket.timeout, OSError) as failure:
        if isinstance(failure, WireFailure):
            code, detail = failure.code, failure.detail
        elif isinstance(failure, socket.timeout):
            code, detail = "gate_timeout", f"no progress within {gate_timeout}s"
        else:
            code, detail = "socket_error", str(failure)
        receipt["failure"] = {"code": code, "detail": detail}
        stream = receipt["observations"].get("second_stream")
        receipt["text_qualified"] = bool(stream and stream.get("text_present"))
        # A stream that never reached a validated terminal state must not keep a
        # clean label; a deadline is recorded as such, never as EOF.
        if stream is not None and stream.get("terminal_state") == "incomplete":
            stream["terminal_state"] = (
                "deadline_before_eof"
                if code in {"gate_timeout", "eof_not_observed"} else "failed")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1",
                        help="loopback IP literal; hostnames are rejected")
    parser.add_argument("--port", type=int, required=True,
                        help="explicitly configured loopback ephemeral port")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--content", default="Hello?")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--retry-limit", type=int, default=RETRY_LIMIT)
    parser.add_argument("--expect-prompt-tokens", type=int, default=None,
                        help="pin the rendered prompt length; omit to only record it")
    parser.add_argument("--binary", help="serving binary path, hashed for identity")
    parser.add_argument("--out", help="also write the receipt to this path")
    args = parser.parse_args()
    if args.out:
        from pathlib import Path
        if Path(args.out).exists():
            parser.error("receipt path already exists")
    if not 1 <= args.port <= 65535 or args.retry_limit < 1:
        parser.error("invalid port or retry limit")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.expect_prompt_tokens is not None and args.expect_prompt_tokens < 1:
        parser.error("--expect-prompt-tokens must be positive")
    identities = {"model": args.model, "host_port": f"{args.host}:{args.port}",
                  "client_sha256": hashlib.sha256(
                      open(__file__, "rb").read()).hexdigest(),
                  "python": sys.version.split()[0]}
    if args.binary:
        from pathlib import Path
        identities["binary_path"] = args.binary
        identities["binary_sha256"] = hashlib.sha256(
            Path(args.binary).read_bytes()).hexdigest()
    receipt = check(args.host, args.port, args.model, args.content,
                    args.max_tokens, args.retry_limit,
                    expect_prompt_tokens=args.expect_prompt_tokens,
                    identities=identities)
    text = json.dumps(receipt, indent=2)
    if args.out:
        from pathlib import Path
        with Path(args.out).open("x", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
