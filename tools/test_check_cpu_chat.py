"""Tests for the Chat acceptance client against a controlled local fixture.

The fixture is a real loopback socket server driven by scripted behaviours, so the
client is exercised exactly as it would be beside the serving binary: HTTP/1.1 in,
SSE out. No model, no serving binary and no guest access is involved. Deadlines
are injected short so every failure path is reachable in milliseconds.
"""
import json
import socket
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

import check_cpu_chat as client

MODEL = client.MODEL
CREATED = 1_700_000_000
SHORT_GATE = 3.0


# --------------------------------------------------------------------- fixture
def read_request(conn):
    conn.settimeout(5)
    buffer = b""
    while b"\r\n\r\n" not in buffer:
        chunk = conn.recv(4096)
        if not chunk:
            raise AssertionError("client closed before sending headers")
        buffer += chunk
    head, _, body = buffer.partition(b"\r\n\r\n")
    lines = head.split(b"\r\n")
    headers = {}
    for line in lines[1:]:
        name, _, value = line.decode("latin-1").partition(":")
        headers[name.strip().lower()] = value.strip()
    length = int(headers["content-length"])
    while len(body) < length:
        body += conn.recv(4096)
    return {"line": lines[0].decode("latin-1"), "headers": headers,
            "body": json.loads(body[:length])}


def sse_head(conn):
    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                 b"Connection: close\r\nCache-Control: no-store\r\n\r\n")


def error_response(conn, status, code, kind="rate_limit_error"):
    body = json.dumps({"error": {"message": "busy", "type": kind,
                                 "code": code}}).encode()
    conn.sendall((f"HTTP/1.1 {status} Error\r\nContent-Type: application/json\r\n"
                  f"Content-Length: {len(body)}\r\n\r\n").encode())
    conn.sendall(body)


def chunk(frame_id, delta, finish=None, created=CREATED, model=MODEL,
          object_type="chat.completion.chunk"):
    return (b"data: " + json.dumps({
        "id": frame_id, "object": object_type, "created": created, "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }, separators=(",", ":")).encode() + b"\n\n")


def usage_chunk(frame_id, prompt=54, completion=2, total=None, cached=0,
                choices=None, key_on=False):
    details = {"cached_tokens": cached}
    if key_on:
        details = {"cached": cached}
    payload = {"id": frame_id, "object": "chat.completion.chunk",
               "created": CREATED, "model": MODEL,
               "choices": [] if choices is None else choices,
               "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                         "total_tokens": (total if total is not None
                                          else (prompt + completion
                                                if type(prompt) is int
                                                and type(completion) is int else 0)),
                         "prompt_tokens_details": details}}
    return b"data: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n"


def done_frame():
    return b"data: [DONE]\n\n"


def cancel_handler(fixture, conn, request, index):
    fixture.cancel_requests.append(request)
    if fixture.cancel_emits_done:
        sse_head(conn)
        conn.sendall(done_frame())
        return
    sse_head(conn)
    if fixture.cancel_first_delta is not None:
        conn.sendall(chunk(fixture.cancel_id, fixture.cancel_first_delta))
    conn.sendall(chunk(fixture.cancel_id, {"role": "assistant"}))
    conn.settimeout(5)
    try:
        fixture.cancel_client_closed = conn.recv(1) == b""
    except (socket.timeout, OSError):
        fixture.cancel_client_closed = False


def stream_handler(options):
    def handle(fixture, conn, request, index):
        fixture.stream_requests.append(request)
        if index - 2 < options.get("retries", 0):
            error_response(conn, 429, options.get("retry_code", "slot_full"))
            return
        if options.get("status"):
            error_response(conn, options["status"], "generation_failed",
                           kind="server_error")
            return
        frame_id = options.get("id") or f"chatcmpl-df-{index:x}-{index:x}"
        if options.get("reuse_first_id"):
            frame_id = fixture.cancel_id
        sse_head(conn)
        if options.get("frame_too_large"):
            conn.sendall(b"data: " + b"x" * (client.MAX_FRAME_BYTES + 4096))
            return
        if options.get("trickle"):
            while True:
                conn.sendall(b"x")
                time.sleep(0.04)
        conn.sendall(chunk(frame_id, options.get("first_delta", {"role": "assistant"}),
                           created=options.get("created", CREATED)))
        for channel, text in options.get("deltas", [("content", "Hi"),
                                                    ("reasoning", "ok")]):
            key = "reasoning_content" if channel == "reasoning" else channel
            conn.sendall(chunk(frame_id, {key: text}))
        if options.get("usage_first"):
            conn.sendall(usage_chunk(frame_id, prompt=options.get("prompt", 54),
                                     completion=options.get("completion", 2)))
        if options.get("done_first"):
            conn.sendall(done_frame())
            return
        for reason in options.get("finish_reasons", ["stop"]):
            conn.sendall(chunk(frame_id, {}, finish=reason))
        if options.get("delta_after_finish"):
            conn.sendall(chunk(frame_id, {"content": "late"}))
        usage_mode = options.get("usage", "normal")
        if usage_mode == "normal":
            conn.sendall(usage_chunk(
                frame_id, prompt=options.get("prompt", 54),
                completion=options.get("completion", 2),
                total=options.get("total"), cached=options.get("cached", 0),
                choices=options.get("usage_choices"), key_on=options.get("key_on")))
        elif usage_mode == "twice":
            conn.sendall(usage_chunk(frame_id))
            conn.sendall(usage_chunk(frame_id))
        for _ in range(options.get("done_count", 1)):
            conn.sendall(done_frame())
        if options.get("frame_after_done"):
            conn.sendall(chunk(frame_id, {"content": "late"}))
        if options.get("trailing_byte"):
            conn.sendall(b"x")
        if options.get("no_eof"):
            # Hold the connection open: the client must not call this clean.
            time.sleep(options.get("no_eof_seconds", 3.0))
    return handle


class Fixture:
    def __init__(self, stream_options, cancel_options=None):
        self.cancel_requests = []
        self.stream_requests = []
        self.cancel_emits_done = (cancel_options or {}).get("emits_done", False)
        self.cancel_first_delta = (cancel_options or {}).get("first_delta")
        self.cancel_id = (cancel_options or {}).get("id", "chatcmpl-df-cancel-1")
        self.cancel_client_closed = None
        self.stream_handler = stream_handler(stream_options)
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self._stop = False
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        index = 0
        while not self._stop:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            index += 1
            try:
                request = read_request(conn)
                handler = cancel_handler if index == 1 else self.stream_handler
                handler(self, conn, request, index)
            except (AssertionError, OSError):
                # A client that closes early is the point of several tests.
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def close(self):
        self._stop = True
        try:
            self.sock.close()
        except OSError:
            pass


def run(options=None, cancel_options=None, gate=SHORT_GATE, **kwargs):
    fixture = Fixture(options or {}, cancel_options)
    try:
        receipt = client.check("127.0.0.1", fixture.port, MODEL, "Hello",
                               kwargs.pop("max_tokens", client.MAX_TOKENS),
                               kwargs.pop("retry_limit", client.RETRY_LIMIT),
                               retry_backoff=0, sleep=lambda _s: None,
                               gate_timeout=gate, **kwargs)
    finally:
        fixture.close()
    return receipt, fixture


# ------------------------------------------------------------------ happy paths
class HappyPathTest(unittest.TestCase):
    def test_complete_stream_passes_protocol_and_text(self):
        receipt, _ = run()
        self.assertTrue(receipt["ok"], receipt["failure"])
        self.assertTrue(receipt["protocol_ok"])
        self.assertTrue(receipt["text_qualified"])
        second = receipt["observations"]["second_stream"]
        self.assertEqual(second["terminal_state"], "eof_after_done")
        self.assertTrue(second["eof_observed"])
        self.assertEqual(second["done_count"], 1)
        self.assertEqual(second["content"], "Hi")
        self.assertEqual(second["reasoning"], "ok")
        self.assertEqual(second["protocol_outcome"], "valid_text_generation")
        self.assertEqual(len(second["raw_sha256"]), 64)
        self.assertEqual(len(second["request_sha256"]), 64)

    def test_whitespace_only_text_qualifies_and_is_not_stripped(self):
        receipt, _ = run({"deltas": [("content", " ")], "completion": 1})
        self.assertTrue(receipt["ok"], receipt["failure"])
        self.assertTrue(receipt["text_qualified"])
        self.assertEqual(receipt["observations"]["second_stream"]["content"], " ")
        self.assertEqual(receipt["observations"]["second_stream"]["generated_bytes"], 1)

    def test_cancelled_stream_closes_after_the_role_frame(self):
        receipt, fixture = run()
        first = receipt["observations"]["cancelled_stream"]
        self.assertEqual(first["role_frame_index"], 1)
        self.assertEqual(first["terminal_state"], "closed_by_client_after_role_frame")
        self.assertIs(first["active_step_cancellation_observable"], False)
        self.assertTrue(fixture.cancel_client_closed)
        self.assertIs(
            receipt["observations"]["second_stream"]["cross_request_carryover_observable"],
            False)

    def test_request_shape_matches_the_wire_contract(self):
        _, fixture = run()
        first = fixture.cancel_requests[0]
        second = fixture.stream_requests[0]
        self.assertEqual(first["line"], "POST /v1/chat/completions HTTP/1.1")
        self.assertEqual(first["headers"]["host"], "127.0.0.1")
        self.assertEqual(first["headers"]["x-engine-quality"], "lossless")
        self.assertNotIn("stream_options", first["body"])
        self.assertEqual(second["body"]["stream_options"], {"include_usage": True})
        self.assertEqual(second["body"]["messages"],
                         [{"role": "user", "content": "Hello"}])
        self.assertEqual(int(second["headers"]["content-length"]), len(json.dumps(
            second["body"], separators=(",", ":"), ensure_ascii=False).encode()))

    def test_receipt_measures_nothing_and_documents_the_budget(self):
        receipt, _ = run()
        measured = {"checks": receipt["checks"], "observations": receipt["observations"]}
        text = json.dumps(measured).lower()
        for forbidden in ("tok/s", "throughput", "latency", "elapsed", "duration"):
            self.assertNotIn(forbidden, text)
        self.assertEqual(receipt["limits"]["server_generation_budget_seconds"], 1800)
        self.assertEqual(receipt["limits"]["gate_timeout_seconds"], SHORT_GATE)
        self.assertIs(receipt["limits"]["throughput_or_latency_measured"], False)

    def test_default_gate_covers_the_unchanged_server_budget(self):
        self.assertGreater(client.GATE_TIMEOUT, client.SERVER_GENERATION_BUDGET)
        self.assertEqual(client.SERVER_GENERATION_BUDGET, 1800)

    def test_prompt_tokens_are_recorded_and_only_pinned_on_request(self):
        unpinned, _ = run()
        self.assertTrue(unpinned["ok"])
        self.assertEqual(unpinned["limits"]["prompt_tokens_expectation"], "not-pinned")
        self.assertEqual(unpinned["observations"]["second_stream"]["prompt_tokens"], 54)
        pinned, _ = run(expect_prompt_tokens=54)
        self.assertTrue(pinned["ok"], pinned["failure"])
        self.assertTrue(pinned["checks"]["usage_prompt_tokens_match_configured"])
        wrong, _ = run(expect_prompt_tokens=53)
        self.assertFalse(wrong["ok"])
        self.assertEqual(wrong["failure"]["code"], "usage_prompt_tokens_match_configured")


class TextGateTest(unittest.TestCase):
    def test_a_valid_immediate_stop_is_a_protocol_outcome_not_text_evidence(self):
        receipt, _ = run({"deltas": [], "completion": 0})
        second = receipt["observations"]["second_stream"]
        self.assertTrue(receipt["protocol_ok"], receipt["failure"])
        self.assertFalse(receipt["text_qualified"])
        self.assertFalse(receipt["ok"])
        self.assertEqual(receipt["failure"]["code"], "text_absent")
        self.assertEqual(second["protocol_outcome"], "valid_immediate_stop")
        self.assertFalse(second["text_present"])
        self.assertEqual(second["terminal_state"], "eof_after_done")

    def test_cli_exits_nonzero_when_only_a_stop_arrived(self):
        fixture = Fixture({"deltas": [], "completion": 0})
        try:
            result = subprocess.run(
                [sys.executable, str(Path(client.__file__)), "--port", str(fixture.port)],
                capture_output=True, text=True, timeout=120)
        finally:
            fixture.close()
        self.assertEqual(result.returncode, 1, result.stderr)
        receipt = json.loads(result.stdout)
        self.assertFalse(receipt["ok"])
        self.assertEqual(receipt["failure"]["code"], "text_absent")


# --------------------------------------------------------------------- retries
class RetryTest(unittest.TestCase):
    def test_retries_a_pre_stream_429_after_draining(self):
        receipt, fixture = run({"retries": 2})
        self.assertTrue(receipt["ok"], receipt["failure"])
        second = receipt["observations"]["second_stream"]
        self.assertEqual(second["attempts"], 3)
        self.assertEqual(second["retry_error_codes"], ["slot_full", "slot_full"])
        self.assertTrue(all(size > 0 for size in second["drained_error_bytes"]))
        self.assertEqual(len(fixture.stream_requests), 3)

    def test_exhausting_the_retry_budget_fails(self):
        receipt, _ = run({"retries": 10}, retry_limit=3)
        self.assertEqual(receipt["failure"]["code"], "retry_budget_respected")

    def test_a_429_with_another_code_is_not_a_slot_retry(self):
        receipt, fixture = run({"retries": 1, "retry_code": "invalid_request_error"})
        self.assertEqual(len(fixture.stream_requests), 1)
        self.assertEqual(receipt["failure"]["code"], "retries_were_slot_full")

    def test_a_non_429_error_is_not_retried(self):
        receipt, fixture = run({"status": 500})
        self.assertEqual(receipt["failure"]["code"], "second_stream_status_200")
        self.assertEqual(len(fixture.stream_requests), 1)


# ----------------------------------------------------------------- deadlines
class DeadlineTest(unittest.TestCase):
    def test_missing_eof_is_not_reported_as_a_clean_terminal(self):
        receipt, _ = run({"no_eof": True, "no_eof_seconds": 2.0},
                         gate=0.6, cancel_options=None)
        self.assertFalse(receipt["ok"])
        self.assertEqual(receipt["failure"]["code"], "gate_timeout")
        second = receipt["observations"]["second_stream"]
        self.assertEqual(second["terminal_state"], "deadline_before_eof")
        self.assertFalse(second["eof_observed"])

    def test_trickling_bytes_cannot_defeat_the_absolute_deadline(self):
        started = time.monotonic()
        receipt, _ = run({"trickle": True}, gate=0.6)
        self.assertFalse(receipt["ok"])
        self.assertEqual(receipt["failure"]["code"], "gate_timeout")
        self.assertEqual(receipt["observations"]["second_stream"]["terminal_state"],
                         "deadline_before_eof")
        self.assertLess(time.monotonic() - started, 10.0)

    def test_frame_cap_stops_an_unbounded_line(self):
        receipt, _ = run({"frame_too_large": True}, gate=5.0)
        self.assertEqual(receipt["failure"]["code"], "frame_too_large")


# ------------------------------------------------------------- strictness tests
class NumericStrictnessTest(unittest.TestCase):
    def assert_failure(self, options, code, **kwargs):
        receipt, _ = run(options, **kwargs)
        self.assertFalse(receipt["ok"])
        self.assertEqual(receipt["failure"]["code"], code, receipt["failure"])
        return receipt

    def test_string_counts_are_rejected(self):
        self.assert_failure({"prompt": "54"}, "usage_prompt_tokens_is_integer")
        self.assert_failure({"completion": "2"}, "usage_completion_tokens_is_integer")
        self.assert_failure({"total": "56"}, "usage_total_tokens_is_integer")

    def test_float_counts_are_rejected(self):
        self.assert_failure({"prompt": 54.0}, "usage_prompt_tokens_is_integer")
        self.assert_failure({"completion": 2.0}, "usage_completion_tokens_is_integer")

    def test_boolean_counts_are_rejected(self):
        self.assert_failure({"prompt": True}, "usage_prompt_tokens_is_integer")
        self.assert_failure({"completion": False}, "usage_completion_tokens_is_integer")

    def test_boolean_created_is_rejected(self):
        self.assert_failure({"created": True}, "created_is_integer")

    def test_length_finish_must_consume_the_bound(self):
        self.assert_failure({"finish_reasons": ["length"], "completion": 1},
                            "length_finish_consumed_the_requested_bound")
        receipt, _ = run({"finish_reasons": ["length"], "completion": 2})
        self.assertTrue(receipt["ok"], receipt["failure"])

    def test_completion_beyond_the_bound(self):
        self.assert_failure({"completion": 3}, "completion_within_requested_bound")

    def test_total_must_be_prompt_plus_completion(self):
        self.assert_failure({"total": 99}, "usage_total_equals_prompt_plus_completion")

    def test_cold_route_rejects_cache_hits(self):
        self.assert_failure({"cached": 1}, "cold_stream_has_no_cached_tokens")

    def test_text_with_zero_committed_tokens_is_not_a_stop(self):
        self.assert_failure({"completion": 0}, "text_requires_committed_token")

    def test_trailing_partial_frame_at_eof_is_not_clean(self):
        self.assert_failure({"trailing_byte": True}, "unterminated_frame_at_eof")

    def test_cache_details_must_be_present_and_integer(self):
        self.assert_failure({"key_on": True}, "usage_reports_cache_details")

    def test_usage_frame_must_not_carry_choices(self):
        self.assert_failure({"usage_choices": [{"index": 0, "delta": {}}]},
                            "usage_frame_has_no_choices")


class OrderingTest(unittest.TestCase):
    def assert_failure(self, options, code, **kwargs):
        receipt, _ = run(options, **kwargs)
        self.assertFalse(receipt["ok"])
        self.assertEqual(receipt["failure"]["code"], code, receipt["failure"])
        return receipt

    def test_usage_before_finish_is_rejected(self):
        self.assert_failure({"usage_first": True}, "usage_after_finish_only")

    def test_done_before_finish_is_rejected(self):
        self.assert_failure({"done_first": True}, "done_after_usage_or_finish")

    def test_delta_after_finish_is_rejected(self):
        self.assert_failure({"delta_after_finish": True}, "text_delta_after_role")

    def test_frame_after_done_is_rejected(self):
        self.assert_failure({"frame_after_done": True}, "frame_after_done")

    def test_duplicate_done_is_rejected(self):
        self.assert_failure({"done_count": 2}, "frame_after_done")

    def test_text_before_the_role_frame_is_rejected(self):
        self.assert_failure({"first_delta": {"content": "early"}},
                            "role_frame_is_first")
        self.assert_failure({"first_delta": {"content": "early"}, "deltas": []},
                            "role_frame_is_first")

    def test_finish_without_a_role_frame_is_rejected(self):
        self.assert_failure({"first_delta": {}, "deltas": []},
                            "role_delta_is_assistant")

    def test_missing_finish_is_an_ordering_violation(self):
        # The next frame after the deltas is usage, which may only follow finish.
        self.assert_failure({"finish_reasons": []}, "usage_after_finish_only")
        self.assert_failure({"finish_reasons": [], "usage": "missing"},
                            "done_after_usage_or_finish")

    def test_duplicate_finish_frame_is_rejected(self):
        self.assert_failure({"finish_reasons": ["stop", "stop"]},
                            "finish_after_role_only")

    def test_unsupported_finish_reason(self):
        self.assert_failure({"finish_reasons": ["tool_calls"]},
                            "finish_reason_supported")


class PayloadTest(unittest.TestCase):
    def assert_failure(self, options, code):
        receipt, _ = run(options)
        self.assertFalse(receipt["ok"])
        self.assertEqual(receipt["failure"]["code"], code, receipt["failure"])

    def test_usage_twice_is_rejected(self):
        self.assert_failure({"usage": "twice"}, "usage_after_finish_only")

    def test_missing_usage_is_rejected(self):
        # Without the usage frame, DONE arrives one phase too early.
        self.assert_failure({"usage": "missing"}, "done_after_usage_or_finish")

    def test_untyped_delta_key_is_rejected(self):
        self.assert_failure({"deltas": [("text", "hi")]}, "delta_not_typed")

    def test_non_text_content_delta_is_rejected(self):
        self.assert_failure({"deltas": [("content", 7)]}, "content_delta_is_text")

    def test_lone_surrogate_text_is_rejected(self):
        self.assert_failure({"deltas": [("content", "\ud800")]},
                            "utf8_text_is_wellformed")

    def test_identity_must_be_stable_within_a_stream(self):
        fixture = Fixture({"deltas": [("content", "a")]})

        def tamper(self_, conn, request, index):
            sse_head(conn)
            conn.sendall(chunk("id-one", {"role": "assistant"}))
            conn.sendall(chunk("id-two", {"content": "a"}))
            conn.sendall(chunk("id-two", {}, finish="stop"))
            conn.sendall(usage_chunk("id-two", prompt=54, completion=1))
            conn.sendall(done_frame())

        fixture.stream_handler = tamper
        try:
            receipt = client.check("127.0.0.1", fixture.port, MODEL, "Hello", 2,
                                   retry_backoff=0, sleep=lambda _s: None,
                                   gate_timeout=SHORT_GATE)
        finally:
            fixture.close()
        self.assertEqual(receipt["failure"]["code"], "single_id_across_frames")

    def test_reusing_the_cancelled_identity_is_recorded_not_asserted(self):
        # Distinct IDs are a protocol observation; this asserts the observation
        # fires, not that reuse implies carryover.
        receipt, _ = run({"reuse_first_id": True})
        self.assertFalse(receipt["checks"]["response_identity_differs_from_cancelled"])
        self.assertFalse(receipt["ok"])


class TransportTest(unittest.TestCase):
    def test_cancelled_stream_finishing_before_the_role_frame(self):
        receipt, _ = run(cancel_options={"emits_done": True})
        self.assertEqual(receipt["failure"]["code"],
                         "cancelled_stream_completed_before_role_frame")

    def test_refused_connection_reports_socket_error(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        receipt = client.check("127.0.0.1", port, MODEL, "Hello", 2, retry_limit=1,
                               retry_backoff=0, sleep=lambda _s: None,
                               gate_timeout=SHORT_GATE)
        self.assertEqual(receipt["failure"]["code"], "socket_error")

    def test_hostname_and_foreign_addresses_are_refused(self):
        receipt = client.check("localhost", 1, MODEL, "Hello", 2,
                               gate_timeout=SHORT_GATE)
        self.assertEqual(receipt["failure"]["code"], "host_not_a_literal")
        receipt = client.check("10.0.0.1", 1, MODEL, "Hello", 2,
                               gate_timeout=SHORT_GATE)
        self.assertEqual(receipt["failure"]["code"], "host_not_loopback")

    def test_ipv6_loopback_is_accepted_by_the_guard(self):
        self.assertEqual(client.require_loopback("::1"), "::1")


class RequestTest(unittest.TestCase):
    def test_request_bytes_are_deterministic_and_framed(self):
        first = client.build_request(MODEL, "Hello", 2, True)
        self.assertEqual(first, client.build_request(MODEL, "Hello", 2, True))
        head, _, body = first.partition(b"\r\n\r\n")
        self.assertTrue(head.startswith(b"POST /v1/chat/completions HTTP/1.1\r\n"))
        self.assertIn(b"X-Engine-Quality: lossless", head)
        self.assertIn(b"Host: 127.0.0.1", head)
        length = int(head.split(b"Content-Length: ")[1].split(b"\r\n")[0])
        self.assertEqual(length, len(body))

    def test_usage_option_is_omitted_when_not_requested(self):
        _, _, body = client.build_request(MODEL, "Hello", 2, False).partition(
            b"\r\n\r\n")
        self.assertNotIn("stream_options", json.loads(body))


if __name__ == "__main__":
    unittest.main()
