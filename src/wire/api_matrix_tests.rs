//! API-05: the exact cells of the served-versus-roadmap matrix in
//! `modules/protocols/api-matrix.md`.
//!
//! Each fixture here pins one rated cell of that document: the exact status,
//! provider type, local code and static message a request receives at a named
//! path and version, or a request header the route provably ignores. Success
//! schemas, usage fields and event order stay with the older fixtures the matrix
//! cites, so this module adds only what those do not assert. Version-dependent
//! Messages cells loop over both served `anthropic-version` dates.

use super::*;
use serde_json::{Value, json};

// A valid 1×1 PNG. These probes test the part type, not malformed media.
pub(super) const PNG_BASE64: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC";

/// A local (Chat/Responses) rejection: the exact status, envelope, code and
/// static message, plus the identifier echo every recognized target fixes.
fn local_rejection(server: &Fixture, raw: &str, message: &str) {
    let response = server.raw(raw);
    let (head, payload) = split(&response, 400);
    assert!(
        head.lines()
            .any(|line| line.starts_with("x-request-id: req_df_")),
        "{head}"
    );
    assert_eq!(
        serde_json::from_str::<Value>(payload).unwrap(),
        json!({"error": {"message": message, "type": "invalid_request_error",
            "code": "invalid_request"}}),
        "{raw:.240}"
    );
}

/// An Anthropic-shaped rejection: the exact provider type and static message on
/// the existing envelope helper, so the request id echo is asserted too.
fn provider_rejection(server: &Fixture, raw: &str, message: &str) {
    let error = provider_error(&server.raw(raw), 400, "invalid_request_error");
    assert_eq!(error["error"]["message"], message, "{raw:.240}");
}

#[test]
fn chat_ignores_unread_headers_and_rejects_unsupported_fields_and_media() {
    let engine = Arc::new(FixtureEngine::one_credit());
    let server = Fixture::new(Arc::clone(&engine));
    // This binding has no principal: an Anthropic credential and an OpenAI
    // bearer are unread headers, not rejected ones.
    let raw = request(
        &body(false),
        "x-api-key: sk-ant-api03-ignored\r\nAuthorization: Bearer ignored\r\n\
         anthropic-version: 2023-06-01\r\n",
    );
    let response = server.raw(&raw);
    let (head, payload) = split(&response, 200);
    assert!(
        head.lines()
            .any(|line| line.starts_with("x-request-id: req_df_")),
        "{head}"
    );
    let plain = server.call(&body(false));
    let (_, plain) = split(&plain, 200);
    let normalize = |body: &str| {
        let mut value: Value = serde_json::from_str(body).unwrap();
        let id = value.as_object_mut().unwrap().remove("id").unwrap();
        assert!(id.as_str().unwrap().starts_with("chatcmpl-df-"));
        let created = value.as_object_mut().unwrap().remove("created").unwrap();
        assert!(created.is_u64());
        (id, value)
    };
    let (id, with_headers) = normalize(payload);
    let (plain_id, without_headers) = normalize(plain);
    assert_ne!(id, plain_id);
    assert_eq!(with_headers, without_headers);
    assert_eq!(engine.starts.load(Ordering::Relaxed), 2);
    // Without `stream_options.include_usage` no chunk carries a usage member and
    // the sentinel is still the last frame.
    let response = server.raw(&request(&body(true), ""));
    let (_, payload) = split(&response, 200);
    let frames = sse(payload);
    assert_eq!(frames.last(), Some(&"[DONE]"));
    for frame in &frames[..frames.len() - 1] {
        let chunk: Value = serde_json::from_str(frame).unwrap();
        assert!(chunk.get("usage").is_none(), "{chunk}");
        assert_eq!(chunk["object"], "chat.completion.chunk");
    }

    for (field, value, message) in [
        ("stop", json!(["\n"]), "unsupported Chat field \"stop\""),
        ("n", json!(1), "unsupported Chat field \"n\""),
        (
            "response_format",
            json!({"type": "json_object"}),
            "unsupported Chat field \"response_format\"",
        ),
    ] {
        let mut rejected = body(false);
        rejected[field] = value;
        local_rejection(&server, &request(&rejected, ""), message);
    }
    // A well-formed inline PNG reaches the opt-in hook, which is off here.
    let mut media = body(false);
    media["messages"] = json!([{"role": "user", "content": [
        {"type": "text", "text": "What is in this image?"},
        {"type": "image_url",
            "image_url": {"url": format!("data:image/png;base64,{PNG_BASE64}"), "detail": "auto"}}]}]);
    let response = server.call(&media);
    let (_, payload) = split(&response, 503);
    let error: Value = serde_json::from_str(payload).unwrap();
    assert_eq!(error["error"]["code"], "model_unavailable");
    assert_eq!(error["error"]["message"], "inline PNG input is not enabled");
    media["tools"] = json!([{"type": "function", "function": {"name": "get_weather"}}]);
    local_rejection(
        &server,
        &request(&media, ""),
        "image input does not support tools or conversation history",
    );
    // Rejections never reach the engine: only the three accepted probes did.
    assert_eq!(engine.starts.load(Ordering::Relaxed), 3);
    assert_eq!(engine.admits.load(Ordering::Relaxed), 3);
}

#[test]
fn chat_schema_cells_carry_static_messages() {
    let server = Fixture::new(Arc::new(FixtureEngine::default()));
    for (body, message) in [
        (json!({}), "model must be a string"),
        (
            json!({"model": " ", "messages": [{"role": "user", "content": "Hello?"}]}),
            "model must be nonblank and at most 256 bytes",
        ),
        (
            json!({"model": "x".repeat(257), "messages": [{"role": "user", "content": "Hello?"}]}),
            "model must be nonblank and at most 256 bytes",
        ),
        (
            json!({"model": "local-test", "messages": []}),
            "messages must contain one user, optionally preceded by one system message",
        ),
        (
            json!({"model": "local-test", "messages": [
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": "Hello?"}]}),
            "an assistant message must carry the calls it made",
        ),
        (
            json!({"model": "local-test", "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "user", "content": "Hello?"}]}),
            "only [user] or [system, user] is supported",
        ),
        (
            json!({"model": "local-test", "messages": [{"role": "user"}]}),
            "content must be a string",
        ),
        (
            json!({"model": "local-test",
                "messages": [{"role": "user", "content": "Hello?", "name": "Alice"}]}),
            "unsupported message field \"name\"",
        ),
        (
            json!({"model": "local-test", "messages": [{"content": "Hello?"}]}),
            "role must be a string",
        ),
        (
            json!({"model": "local-test", "messages": ["Hello?"]}),
            "each message must be an object",
        ),
        (
            json!({"model": "local-test", "messages": [{"role": "user", "content": "Hello?"}],
                "context_limit": 0}),
            "context_limit must be a positive integer",
        ),
        (
            json!({"model": "local-test", "messages": [{"role": "user", "content": "Hello?"}],
                "max_tokens": 0}),
            "the output token limit must be an integer from 1 to 4096",
        ),
        (
            json!({"model": "local-test", "messages": [{"role": "user", "content": "Hello?"}],
                "max_tokens": 1, "max_completion_tokens": 1}),
            "use only one of max_tokens and max_completion_tokens",
        ),
        (
            json!({"model": "local-test", "messages": [{"role": "user", "content": "Hello?"}],
                "temperature": 0.5}),
            "only temperature=0 (greedy) is supported",
        ),
        (
            json!({"model": "local-test", "messages": [{"role": "user", "content": "Hello?"}],
                "stream": null}),
            "stream must be a boolean",
        ),
        (
            json!({"model": "local-test", "messages": [{"role": "user", "content": "Hello?"}],
                "stream_options": {"include_usage": true}}),
            "stream_options must be an object and requires stream=true",
        ),
        (
            json!({"model": "local-test", "messages": [{"role": "user", "content": "Hello?"}],
                "stream": true, "stream_options": {"include_usage": "yes"}}),
            "include_usage must be a boolean",
        ),
        (
            json!({"model": "local-test", "messages": [{"role": "user", "content": "Hello?"}],
                "stream": true, "stream_options": {"new_field": true}}),
            "unsupported stream_options field \"new_field\"",
        ),
    ] {
        local_rejection(&server, &request(&body, ""), message);
    }
    local_rejection(
        &server,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 1\r\n\r\n{",
        "expected a valid JSON object",
    );
}

#[test]
fn chat_tool_schema_rejections_are_exact() {
    let engine = Arc::new(FixtureEngine::default());
    let server = Fixture::new(Arc::clone(&engine));
    let tool = json!({"type": "function", "function": {"name": "get_weather"}});
    let mut strict = tool.clone();
    strict["function"]["strict"] = json!(true);
    for (field, value, message) in [
        (
            "tools",
            json!([]),
            "tools must be an array of one to 64 functions",
        ),
        (
            "tools",
            json!(vec![tool.clone(); 65]),
            "tools must be an array of one to 64 functions",
        ),
        (
            "tools",
            json!([{"type": "web_search"}]),
            "only function tools are supported",
        ),
        (
            "tools",
            json!([strict]),
            "unsupported function field \"strict\"",
        ),
        (
            "tool_choice",
            json!("required"),
            "a required or named tool choice needs at least one definition",
        ),
        (
            "tool_choice",
            json!({"type": "function", "function": {"name": "get_weather"}}),
            "a required or named tool choice needs at least one definition",
        ),
        (
            "tool_choice",
            json!("maybe"),
            "tool_choice must be auto, none, required or a named function",
        ),
        (
            "parallel_tool_calls",
            json!("yes"),
            "parallel_tool_calls must be a boolean",
        ),
    ] {
        let mut invalid = body(false);
        invalid[field] = value;
        local_rejection(&server, &request(&invalid, ""), message);
    }
    let unknown = json!({
        "model": "local-test",
        "messages": [{"role":"user","content":"Hello?"}],
        "tools": [tool],
        "tool_choice": {"type":"function","function":{"name":"other"}}
    });
    local_rejection(
        &server,
        &request(&unknown, ""),
        "tool_choice names a function the request does not advertise",
    );
    assert_eq!(engine.starts.load(Ordering::Relaxed), 0);
    assert_eq!(engine.admits.load(Ordering::Relaxed), 0);
}

#[test]
fn chat_system_and_user_reach_the_renderer() {
    let server = Fixture::new(Arc::new(FixtureEngine::one_credit()));
    let mut req = body(false);
    req.as_object_mut().unwrap().remove("stream");
    req["max_tokens"] = json!(3);
    req["messages"] = json!([
        {"role": "system", "content": SYSTEM_TEXT},
        {"role": "user", "content": UNICODE_USER},
    ]);
    let response = server.call(&req);
    let (_, payload) = split(&response, 200);
    let result: Value = serde_json::from_str(payload).unwrap();
    assert_eq!(result["object"], "chat.completion");
    assert_eq!(result["choices"][0]["finish_reason"], "length");
    assert_eq!(
        result["usage"],
        json!({"prompt_tokens":259,"completion_tokens":3,
        "total_tokens":262,"prompt_tokens_details":{"cached_tokens":0}})
    );
}

#[test]
fn messages_sampling_cells_differ_by_version() {
    let engine = Arc::new(FixtureEngine::one_credit());
    let server = Fixture::new(Arc::clone(&engine));
    let create = |headers: &str, body: &Value| messages_request(MESSAGES, body, headers);

    // 2023-06-01 serves one greedy request control: an explicit temperature=0.
    let mut greedy = messages_body();
    greedy["temperature"] = json!(0);
    let response = server.raw(&create(V2023, &greedy));
    split(&response, 200);

    for (field, value, older) in [
        (
            "temperature",
            json!(0.5),
            "only temperature=0 (greedy) is supported",
        ),
        (
            "top_p",
            json!(1),
            "only greedy sampling is supported on this route",
        ),
        (
            "top_k",
            json!(5),
            "only greedy sampling is supported on this route",
        ),
    ] {
        let mut body = messages_body();
        body[field] = value;
        provider_rejection(&server, &create(V2023, &body), older);
        // 2026-10-21 names all three controls in one refusal, probed here one
        // field at a time in its provider shape.
        provider_rejection(
            &server,
            &create(V2026, &body),
            "temperature, top_p and top_k are not accepted with anthropic-version 2026-10-21",
        );
    }
    // Even the greedy value is a sampling control under 2026-10-21.
    provider_rejection(
        &server,
        &create(V2026, &greedy),
        "temperature, top_p and top_k are not accepted with anthropic-version 2026-10-21",
    );
    assert_eq!(engine.starts.load(Ordering::Relaxed), 1);
}

#[test]
fn messages_version_and_credential_header_cells() {
    let engine = Arc::new(FixtureEngine::one_credit());
    let server = Fixture::new(Arc::clone(&engine));
    let missing = "anthropic-version must be exactly one 2023-06-01 or 2026-10-21 value";

    // Header names are matched case-insensitively; the value is exact.
    let response = server.raw(&messages_request(
        MESSAGES,
        &messages_body(),
        "Anthropic-Version: 2023-06-01\r\n",
    ));
    split(&response, 200);

    for path in [MESSAGES, COUNT] {
        provider_rejection(
            &server,
            &messages_request(path, &messages_body(), ""),
            missing,
        );
        provider_rejection(
            &server,
            &messages_request(path, &messages_body(), "anthropic-version: 2022-06-01\r\n"),
            missing,
        );
        provider_rejection(
            &server,
            &messages_request(
                path,
                &messages_body(),
                "anthropic-version: 2023-06-01\r\nanthropic-version: 2026-10-21\r\n",
            ),
            "duplicate anthropic-version header",
        );
        for beta in [
            "anthropic-beta: prompt-caching-2024-07-31\r\n",
            // An empty beta is still a beta field.
            "anthropic-beta:\r\n",
        ] {
            let headers = format!("{V2023}{beta}");
            provider_rejection(
                &server,
                &messages_request(path, &messages_body(), &headers),
                "anthropic-beta is not supported",
            );
        }
    }

    // x-api-key is ignored on this local unauthenticated route: the same body
    // with and without a bogus credential produces the same outcome, differing
    // only in its dynamic message identifier. Probed on both targets and dates.
    fn create_value(server: &Fixture, headers: &str) -> Value {
        let response = server.raw(&messages_request(MESSAGES, &messages_body(), headers));
        let (_, payload) = split(&response, 200);
        let mut value: Value = serde_json::from_str(payload).unwrap();
        assert!(value.as_object_mut().unwrap().remove("id").is_some());
        value
    }
    let mut count_body = messages_body();
    count_body.as_object_mut().unwrap().remove("max_tokens");
    for version in [V2023, V2026] {
        let credentialed = format!("{version}x-api-key: sk-ant-api03-ignored\r\n");
        let plain = server.raw(&messages_request(COUNT, &count_body, version));
        let keyed = server.raw(&messages_request(COUNT, &count_body, &credentialed));
        assert_eq!(split(&plain, 200).1, split(&keyed, 200).1);
        assert_eq!(
            create_value(&server, version),
            create_value(&server, &credentialed)
        );
    }
    assert_eq!(engine.starts.load(Ordering::Relaxed), 5);
    assert_eq!(engine.counts.load(Ordering::Relaxed), 4);
}

#[test]
fn messages_tools_and_media_cells_match_the_provider_shape() {
    let engine = Arc::new(FixtureEngine::default());
    let server = Fixture::new(Arc::clone(&engine));
    let tool = json!([{"name": "get_weather", "description": "Get the current weather",
        "input_schema": {"type": "object", "properties": {"location": {"type": "string"}},
            "required": ["location"]}}]);
    for version in [V2023, V2026] {
        let create = |body: &Value| messages_request(MESSAGES, body, version);

        let mut tools = messages_body();
        tools["tools"] = tool.clone();
        provider_rejection(
            &server,
            &create(&tools),
            "unsupported Messages field \"tools\"",
        );

        let mut choice = messages_body();
        choice["tool_choice"] = json!({"type": "auto", "disable_parallel_tool_use": false});
        provider_rejection(
            &server,
            &create(&choice),
            "unsupported Messages field \"tool_choice\"",
        );

        // Extended thinking is a request control this subset does not implement.
        let mut thinking = messages_body();
        thinking["thinking"] = json!({"type": "enabled", "budget_tokens": 1024});
        provider_rejection(
            &server,
            &create(&thinking),
            "unsupported Messages field \"thinking\"",
        );

        let mut stops = messages_body();
        stops["stop_sequences"] = json!(["\n"]);
        provider_rejection(
            &server,
            &create(&stops),
            "unsupported Messages field \"stop_sequences\"",
        );

        let mut image = messages_body();
        image["messages"] = json!([{"role":"user","content":[
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":PNG_BASE64}}
        ]}]);
        let response = server.raw(&create(&image));
        let error = provider_error(&response, 503, "api_error");
        assert_eq!(error["error"]["message"], "inline PNG input is not enabled");
        image.as_object_mut().unwrap().remove("max_tokens");
        let response = server.raw(&messages_request(COUNT, &image, version));
        let error = provider_error(&response, 503, "api_error");
        assert_eq!(error["error"]["message"], "inline PNG input is not enabled");

        // Other non-text blocks still go through the text-block reader.
        for block in [
            json!({"type": "tool_use", "id": "toolu_01A", "name": "get_weather",
                "input": {"location": "Hanoi"}}),
            json!({"type": "tool_result", "tool_use_id": "toolu_01A", "content": "31 C"}),
            json!({"type": "document", "source": {"type": "base64",
                "media_type": "application/pdf", "data": "JVBERi0="}}),
        ] {
            let mut body = messages_body();
            body["messages"] = json!([{"role": "user", "content": [block]}]);
            provider_rejection(
                &server,
                &create(&body),
                "only text content blocks are supported",
            );
            // The count target decodes the same prompt and refuses the same block.
            let mut counted = body.clone();
            counted.as_object_mut().unwrap().remove("max_tokens");
            provider_rejection(
                &server,
                &messages_request(COUNT, &counted, version),
                "only text content blocks are supported",
            );
        }

        // A text block that carries a cache directive is not a plain text block.
        let mut cached = messages_body();
        cached["system"] = json!([{"type": "text", "text": "Write short.",
            "cache_control": {"type": "ephemeral"}}]);
        provider_rejection(
            &server,
            &create(&cached),
            "unsupported content block field \"cache_control\"",
        );

        // Multi-turn history is outside this subset: the array holds exactly one
        // user message, and any other role is named.
        let mut history = messages_body();
        history["messages"] = json!([
            {"role": "user", "content": "Hi"},
            {"role": "user", "content": "Hello?"}]);
        provider_rejection(
            &server,
            &create(&history),
            "messages must contain exactly one user message",
        );
        let mut assistant = messages_body();
        assistant["messages"] = json!([{"role": "assistant", "content": "Hello!"}]);
        provider_rejection(
            &server,
            &create(&assistant),
            "only one user message is supported; use the top-level system field",
        );
    }
    assert_eq!(engine.starts.load(Ordering::Relaxed), 0);
}

#[test]
fn messages_schema_cells_carry_static_messages() {
    let engine = Arc::new(FixtureEngine::default());
    let server = Fixture::new(Arc::clone(&engine));
    // Fields both Messages targets decode: one body is refused with the same
    // static message on create and count, at both dates.
    let shared = [
        (json!({}), "model must be a string"),
        (
            json!({"model": " ", "messages": [{"role": "user", "content": "Hello?"}]}),
            "model must be nonblank and at most 256 bytes",
        ),
        (
            json!({"model": "x".repeat(257),
                "messages": [{"role": "user", "content": "Hello?"}]}),
            "model must be nonblank and at most 256 bytes",
        ),
        (
            json!({"model": "local-test", "messages": "Hello?"}),
            "messages must be an array with exactly one user message",
        ),
        (
            json!({"model": "local-test", "messages": [
                {"role": "user", "content": "Hello?"},
                {"role": "user", "content": "Hello?"}]}),
            "messages must contain exactly one user message",
        ),
        (
            json!({"model": "local-test", "messages": ["Hello?"]}),
            "each message must be an object",
        ),
        (
            json!({"model": "local-test", "messages": [{"content": "Hello?"}]}),
            "role must be a string",
        ),
        (
            json!({"model": "local-test", "messages": [{"role": "user"}]}),
            "content is required",
        ),
        (
            json!({"model": "local-test", "messages": [{"role": "user", "content": []}]}),
            "content must be a string or a nonempty array of text blocks",
        ),
        (
            json!({"model": "local-test",
                "messages": [{"role": "user", "content": [{"type": "text"}]}]}),
            "text must be a string",
        ),
        (
            json!({"model": "local-test",
                "messages": [{"role": "user", "content": "Hello?", "name": "Alice"}]}),
            "unsupported message field \"name\"",
        ),
        (
            json!({"model": "local-test", "system": 17,
                "messages": [{"role": "user", "content": "Hello?"}]}),
            "system must be a string or a nonempty array of text blocks",
        ),
        (
            json!({"model": "local-test", "system": null,
                "messages": [{"role": "user", "content": "Hello?"}]}),
            "system must be a string or a nonempty array of text blocks",
        ),
    ];
    for version in [V2023, V2026] {
        for path in [MESSAGES, COUNT] {
            for (body, message) in &shared {
                provider_rejection(&server, &messages_request(path, body, version), message);
            }
            // A malformed body never reaches a field decoder.
            let raw = format!(
                "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
                 {version}Content-Length: 1\r\n\r\n{{"
            );
            provider_rejection(&server, &raw, "expected a valid JSON object");
        }
        // Create-only decode cells: the required allowance, the stream flag and
        // an unknown top-level field.
        for (body, message) in [
            (
                json!({"model": "local-test", "system": "Write short.",
                    "messages": [{"role": "user", "content": "Hello?"}]}),
                "max_tokens is required",
            ),
            (
                json!({"model": "local-test", "max_tokens": 0,
                    "messages": [{"role": "user", "content": "Hello?"}]}),
                "max_tokens must be an integer from 1 to 4096",
            ),
            (
                json!({"model": "local-test", "max_tokens": 3, "stream": "yes",
                    "messages": [{"role": "user", "content": "Hello?"}]}),
                "stream must be a boolean",
            ),
            (
                json!({"model": "local-test", "max_tokens": 3, "metadata": {"user_id": "u1"},
                    "messages": [{"role": "user", "content": "Hello?"}]}),
                "unsupported Messages field \"metadata\"",
            ),
        ] {
            provider_rejection(
                &server,
                &messages_request(MESSAGES, &body, version),
                message,
            );
        }
    }
    assert_eq!(engine.starts.load(Ordering::Relaxed), 0);
    assert_eq!(engine.counts.load(Ordering::Relaxed), 0);
}

#[test]
fn messages_model_resolution_holds_at_both_dates() {
    let engine = Arc::new(FixtureEngine::default());
    let server = Fixture::new(Arc::clone(&engine));
    for version in [V2023, V2026] {
        let mut count = messages_body();
        count.as_object_mut().unwrap().remove("max_tokens");
        for (body, path) in [(&messages_body(), MESSAGES), (&count, COUNT)] {
            for (model, status, kind) in [
                ("unknown-model", 404, "not_found_error"),
                ("unready-test", 503, "api_error"),
            ] {
                let mut body = body.clone();
                body["model"] = json!(model);
                provider_error(
                    &server.raw(&messages_request(path, &body, version)),
                    status,
                    kind,
                );
            }
        }
    }
    assert_eq!(engine.admits.load(Ordering::Relaxed), 0);
}

#[test]
fn messages_count_takes_no_generation_field_at_either_version() {
    let engine = Arc::new(FixtureEngine::default());
    let server = Fixture::new(Arc::clone(&engine));
    // The header value selects nothing here: one body counts to the same
    // 245-token golden the create/count agreement fixture pins at both dates.
    let golden = r#"{"input_tokens":245}"#;
    for version in [V2023, V2026] {
        let body = json!({"model": "local-test",
            "messages": [{"role": "user", "content": UNICODE_USER}]});
        let response = server.raw(&messages_request(COUNT, &body, version));
        let (_, payload) = split(&response, 200);
        assert_eq!(payload, golden, "{version}");

        // The ordered text-block form concatenates to the same prompt.
        let blocked = json!({"model": "local-test", "messages": [{"role": "user",
            "content": [{"type": "text", "text": "\u{a0}aaa"},
                {"type": "text", "text": " café\u{2003}"}]}]});
        let response = server.raw(&messages_request(COUNT, &blocked, version));
        let (_, payload) = split(&response, 200);
        assert_eq!(payload, golden, "block form at {version}");

        for (field, value) in [
            ("max_tokens", json!(3)),
            ("stream", json!(true)),
            ("temperature", json!(0)),
            ("top_p", json!(1)),
            ("top_k", json!(5)),
        ] {
            let mut body = json!({"model": "local-test",
                "messages": [{"role": "user", "content": "Hello?"}]});
            body[field] = value;
            let message = format!("unsupported Messages count field \"{field}\"");
            provider_rejection(&server, &messages_request(COUNT, &body, version), &message);
        }
        for system in [
            json!(SYSTEM_TEXT),
            text_blocks(&[" \tWrite short.", "\u{1c} "]),
        ] {
            let mut with_system = blocked.clone();
            with_system["system"] = system;
            let response = server.raw(&messages_request(COUNT, &with_system, version));
            assert_eq!(split(&response, 200).1, r#"{"input_tokens":259}"#);
            with_system["max_tokens"] = json!(3);
            let response = server.raw(&messages_request(MESSAGES, &with_system, version));
            let result: Value = serde_json::from_str(split(&response, 200).1).unwrap();
            assert_eq!(
                result["usage"],
                json!({"input_tokens":259,"output_tokens":3})
            );
        }
        // The count still resolves the model: an unknown identity is the
        // engine's 404 in the Anthropic envelope.
        let unknown = json!({"model": "other-model",
            "messages": [{"role": "user", "content": "Hello?"}]});
        provider_error(
            &server.raw(&messages_request(COUNT, &unknown, version)),
            404,
            "not_found_error",
        );
    }
    assert_eq!(engine.counts.load(Ordering::Relaxed), 10);
    assert_eq!(engine.starts.load(Ordering::Relaxed), 4);
}

#[test]
fn messages_count_checks_context_at_both_dates() {
    let engine = Arc::new(FixtureEngine::one_credit().ceiling(244));
    let server = Fixture::new(Arc::clone(&engine));
    let body = json!({"model": "local-test",
        "messages": [{"role": "user", "content": UNICODE_USER}]});
    for version in [V2023, V2026] {
        provider_rejection(
            &server,
            &messages_request(COUNT, &body, version),
            "prompt and output require 245 tokens, exceeding context ceiling 244",
        );
    }
    assert_eq!(engine.counts.load(Ordering::Relaxed), 2);
    assert_eq!(engine.starts.load(Ordering::Relaxed), 0);
}

#[test]
fn messages_terminal_cells_hold_at_both_dates() {
    for version in [V2023, V2026] {
        let engine = Arc::new(FixtureEngine::one_credit());
        let server = Fixture::new(Arc::clone(&engine));
        let mut stream = messages_body();
        stream["stream"] = json!(true);

        // The default fixture job exhausts `max_tokens: 3`: a success terminal
        // that maps the committed length to `max_tokens`.
        let response = server.raw(&messages_request(MESSAGES, &stream, version));
        let (_, payload) = split(&response, 200);
        let events = named_sse(payload);
        let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(
            names,
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
        assert_eq!(
            events[8].1,
            json!({"type": "message_delta",
                "delta": {"stop_reason": "max_tokens", "stop_sequence": null},
                "usage": {"output_tokens": 3}})
        );
        assert_eq!(events[9].1, json!({"type": "message_stop"}));

        let response = server.raw(&messages_request(MESSAGES, &messages_body(), version));
        let (_, payload) = split(&response, 200);
        let result: Value = serde_json::from_str(payload).unwrap();
        assert_eq!(result["stop_reason"], "max_tokens");
        assert_eq!(result["stop_sequence"], Value::Null);
        assert_eq!(
            result["usage"],
            json!({"input_tokens": FIXTURE_PROMPT_TOKENS, "output_tokens": 3})
        );
        assert_eq!(
            result["content"],
            json!([
                {"type": "thinking", "thinking": "思考\n", "signature": ""},
                {"type": "text", "text": "Hi 🌱"},
            ])
        );

        // A runtime failure after the stream opened is an error event without a
        // success terminal; the buffered form is the provider's 500 envelope.
        engine.job(|_| ChatEnd::Failed("CPU step failed".into()));
        let response = server.raw(&messages_request(MESSAGES, &stream, version));
        let (_, payload) = split(&response, 200);
        let events = named_sse(payload);
        let (name, error) = events.last().unwrap();
        assert_eq!(name, "error");
        assert_eq!(error["type"], "error");
        assert_eq!(error["error"]["type"], "api_error");
        assert!(error.get("request_id").is_none());
        assert!(!payload.contains("message_delta"));
        assert!(!payload.contains("message_stop"));

        engine.job(|_| ChatEnd::Failed("CPU step failed".into()));
        let response = server.raw(&messages_request(MESSAGES, &messages_body(), version));
        provider_error(&response, 500, "api_error");
        assert_eq!(engine.starts.load(Ordering::Relaxed), 4);
    }
}

#[test]
fn responses_schema_cells_carry_static_messages() {
    let engine = Arc::new(FixtureEngine::default());
    let server = Fixture::new(Arc::clone(&engine));
    for (body, message) in [
        (json!({"input": "Hello?"}), "model is required"),
        (
            json!({"model": null, "input": "Hello?"}),
            "model is required",
        ),
        (
            json!({"model": 17, "input": "Hello?"}),
            "model must be a string or null",
        ),
        (
            json!({"model": "local-test", "instructions": 17, "input": "Hello?"}),
            "instructions must be a string or null",
        ),
        (json!({"model": "local-test"}), "input is required"),
        (
            json!({"model": "local-test", "input": 17}),
            "input must be a string or an array with one user message item",
        ),
        (
            json!({"model": "local-test", "input": []}),
            "input must contain exactly one user message item",
        ),
        (
            json!({"model": "local-test", "input": ["Hello?"]}),
            "each input item must be an object",
        ),
        (
            json!({"model": "local-test", "input": [
                {"role": "assistant", "content": "Hi"}]}),
            "only one user message input item is supported; use instructions for a system message",
        ),
        (
            json!({"model": "local-test", "input": [
                {"type": "message", "role": "user"}]}),
            "content is required",
        ),
        (
            json!({"model": "local-test", "input": [
                {"role": "user", "content": []}]}),
            "content must be a string or a nonempty array of input_text blocks",
        ),
        (
            json!({"model": "local-test", "input": [
                {"role": "user", "content": [{"type": "input_text"}]}]}),
            "text must be a string",
        ),
        (
            json!({"model": "local-test", "input": "Hello?", "max_output_tokens": 0}),
            "max_output_tokens must be an integer from 1 to 4096",
        ),
        (
            json!({"model": "local-test", "input": "Hello?", "stream": "yes"}),
            "stream must be a boolean",
        ),
    ] {
        local_rejection(
            &server,
            &responses_request(RESPONSES, &body.to_string()),
            message,
        );
    }
    // Count names each generation, sampling and roadmap field in its own context.
    for (field, value) in [
        ("max_output_tokens", json!(4)),
        ("stream", json!(true)),
        ("context_limit", json!(1024)),
        ("store", json!(true)),
        ("background", json!(true)),
        ("tools", json!([])),
        ("previous_response_id", json!("resp_674a")),
    ] {
        let mut body = json!({"model": "local-test", "input": "Hello?"});
        body[field] = value;
        let message = format!("unsupported Responses count field \"{field}\"");
        local_rejection(
            &server,
            &responses_request(RESPONSES_COUNT, &body.to_string()),
            &message,
        );
    }
    assert_eq!(engine.starts.load(Ordering::Relaxed), 0);
    assert_eq!(engine.counts.load(Ordering::Relaxed), 0);
}

#[test]
fn responses_nullable_and_omitted_forms_succeed() {
    let engine = Arc::new(FixtureEngine::one_credit());
    let server = Fixture::new(Arc::clone(&engine));
    // An input item's `type` is optional: omitting it is the same user message.
    let omitted = json!({"model": "local-test",
        "input": [{"role": "user", "content": "Hello?"}]});
    let response = server.raw(&responses_request(RESPONSES, &omitted.to_string()));
    let (_, payload) = split(&response, 200);
    let result: Value = serde_json::from_str(payload).unwrap();
    assert_eq!(result["object"], "response");
    assert_eq!(result["instructions"], Value::Null);
    let text = result["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["type"] == "message")
        .map(|item| item["content"][0]["text"].clone());
    assert_eq!(text, Some(json!("Hi 🌱")));

    // `instructions: null` is the absent form and is echoed as null.
    let nulled = json!({"model": "local-test", "instructions": null,
        "input": [{"type": "message", "role": "user", "content": "Hello?"}]});
    let response = server.raw(&responses_request(RESPONSES, &nulled.to_string()));
    let (_, payload) = split(&response, 200);
    let result: Value = serde_json::from_str(payload).unwrap();
    assert_eq!(result["status"], "completed");
    assert_eq!(result["instructions"], Value::Null);

    // Count treats an omitted model and an explicit null model alike, and null
    // instructions adds no system turn: the two bodies are identical.
    let plain = server.raw(&responses_request(
        RESPONSES_COUNT,
        &json!({"input": "Hello?"}).to_string(),
    ));
    let nullable = server.raw(&responses_request(
        RESPONSES_COUNT,
        &json!({"model": null, "instructions": null, "input": "Hello?"}).to_string(),
    ));
    assert_eq!(split(&plain, 200).1, split(&nullable, 200).1);
    assert_eq!(engine.starts.load(Ordering::Relaxed), 2);
    assert_eq!(engine.counts.load(Ordering::Relaxed), 2);
}

#[test]
fn responses_roadmap_cells_are_rejected_by_name() {
    let engine = Arc::new(FixtureEngine::default());
    let server = Fixture::new(Arc::clone(&engine));
    let create = |body: &Value| responses_request(RESPONSES, &body.to_string());
    let reject = |raw: &str, message: &str| {
        let error = responses_error(&server, raw, 400, "invalid_request");
        assert_eq!(error["error"]["message"], message, "{raw:.240}");
    };

    // Tools, server-side storage and chaining are outside this subset: each
    // field is refused by name in its provider shape.
    let tools = json!([{"type": "function", "name": "get_weather",
        "description": "Get the current weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
            "required": ["city"]},
        "strict": true}]);
    for (field, value) in [
        ("tools", tools),
        ("previous_response_id", json!("resp_674a")),
        ("store", json!(true)),
        ("background", json!(true)),
    ] {
        let mut body = json!({"model": "local-test", "input": "Hello?"});
        body[field] = value;
        let message = format!("unsupported Responses field \"{field}\"");
        reject(&create(&body), &message);
    }

    // A provider image part and a function-call item are refused by item and
    // part kind, one each; the count target decodes and refuses the same part.
    let image = json!([{"type": "message", "role": "user", "content": [
        {"type": "input_text", "text": "What is in this image?"},
        {"type": "input_image", "image_url": "https://example.invalid/cat.png",
            "detail": "auto"}]}]);
    reject(
        &create(&json!({"model": "local-test", "input": image.clone()})),
        "only input_text content blocks are supported",
    );
    reject(
        &responses_request(RESPONSES_COUNT, &json!({"input": image}).to_string()),
        "only input_text content blocks are supported",
    );
    let call = json!({"model": "local-test", "input": [
        {"type": "function_call", "call_id": "call_1", "name": "get_weather",
            "arguments": "{\"city\":\"Hanoi\"}"}]});
    reject(
        &create(&call),
        "only one user message input item is supported",
    );

    // The count route names the same roadmap field in its own context.
    let count = json!({"model": "local-test", "input": "Hello?",
        "previous_response_id": "resp_674a"});
    reject(
        &responses_request(RESPONSES_COUNT, &count.to_string()),
        "unsupported Responses count field \"previous_response_id\"",
    );
    // The unauthenticated local route ignores a provider credential header.
    let body = json!({"input": "Hello?"}).to_string();
    let raw = format!(
        "POST {RESPONSES_COUNT} HTTP/1.1\r\nHost: localhost\r\n\
         Content-Type: application/json\r\nx-api-key: sk-ant-api03-ignored\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let with_key = server.raw(&raw);
    let without_key = server.raw(&responses_request(RESPONSES_COUNT, &body));
    assert_eq!(split(&with_key, 200).1, split(&without_key, 200).1);
    assert_eq!(engine.starts.load(Ordering::Relaxed), 0);
    assert_eq!(engine.counts.load(Ordering::Relaxed), 2);
}
