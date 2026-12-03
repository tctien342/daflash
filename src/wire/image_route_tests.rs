//! API-01/API-03/API-05 image adapter fixtures with no model asset.
use super::api_matrix::PNG_BASE64;
use super::*;
use crate::{
    model::{self, render_image_chat},
    request::{ImageChat, ImagePart, ImagePrompt},
    vision::{Limits, plan, png_input},
};
use std::num::NonZeroUsize;

#[derive(Default)]
struct ImageEngine {
    creates: AtomicUsize,
    counts: AtomicUsize,
    pool: SlotPool<Delta, ChatEnd>,
}

impl ImageEngine {
    fn render(input: ImagePrompt) -> usize {
        assert_eq!(input.model, "local-test");
        let [
            ImagePart::Text(left),
            ImagePart::Png(bytes),
            ImagePart::Text(right),
        ] = input.user.as_slice()
        else {
            panic!("expected ordered text, image, text");
        };
        let rgb = png_input::decode(bytes, 1).unwrap();
        let plan = plan(
            &rgb.rgb,
            rgb.width,
            rgb.height,
            Limits {
                min_tokens: 1,
                max_tokens: 88,
            },
        )
        .unwrap();
        assert_eq!(plan.grid.tokens(), 1);
        assert_eq!((left.as_str(), right.as_str()), ("left", "right"));
        let rendered = render_image_chat(
            &text_chat_tokenizer(),
            input.system.as_deref(),
            &[
                model::ImagePart::Text(left),
                model::ImagePart::Image(NonZeroUsize::new(plan.grid.tokens()).unwrap()),
                model::ImagePart::Text(right),
            ],
        )
        .unwrap();
        assert_eq!(rendered.images[0].len(), plan.grid.tokens());
        rendered.ids.len()
    }
}

impl ChatEngine for ImageEngine {
    fn start(&self, _: ChatRequest) -> Result<Generation, StartError> {
        panic!("image dispatched as plain text");
    }

    fn start_image_chat_with(
        &self,
        request: ImageChat,
        preflight: Preflight,
    ) -> Result<Generation, StartError> {
        assert!(!preflight.expired());
        self.creates.fetch_add(1, Ordering::Relaxed);
        Ok(Generation {
            prompt_tokens: Self::render(request.prompt),
            events: self
                .pool
                .try_submit(move_job(None, request.max_tokens))
                .unwrap(),
        })
    }

    fn count_image_tokens_with(
        &self,
        request: ImagePrompt,
        preflight: Preflight,
    ) -> Result<usize, StartError> {
        assert!(!preflight.expired());
        self.counts.fetch_add(1, Ordering::Relaxed);
        Ok(Self::render(request))
    }
}

#[test]
fn image_chat_and_messages_use_typed_hooks_and_expanded_usage() {
    let engine = Arc::new(ImageEngine {
        pool: SlotPool::new(1, 1),
        ..ImageEngine::default()
    });
    let server = Server::bind("127.0.0.1:0".parse().unwrap(), engine.clone()).unwrap();
    let fixture = Fixture::spawn(server.local_addr().unwrap(), move |stop| server.serve(stop));
    let mut messages = json!({"model":"local-test","messages":[{"role":"user","content":[
        {"type":"text","text":"left"},
        {"type":"image","source":{"type":"base64","media_type":"image/png","data":PNG_BASE64}},
        {"type":"text","text":"right"}
    ]}]});
    let result = fixture.raw(&messages_request(COUNT, &messages, V2023));
    let count: Value = serde_json::from_str(split(&result, 200).1).unwrap();
    let expanded = count["input_tokens"].as_u64().unwrap();
    assert_eq!(engine.creates.load(Ordering::Relaxed), 0);
    messages["max_tokens"] = json!(3);
    let result = fixture.raw(&messages_request(MESSAGES, &messages, V2023));
    let body: Value = serde_json::from_str(split(&result, 200).1).unwrap();
    assert_eq!(body["usage"]["input_tokens"], expanded);
    messages["messages"][0]["content"][1] = json!({
        "type":"image_url","image_url":{"url":format!("data:image/png;base64,{PNG_BASE64}")}
    });
    let result = fixture.call(&messages);
    let body: Value = serde_json::from_str(split(&result, 200).1).unwrap();
    assert_eq!(body["usage"]["prompt_tokens"], expanded);
    let mut remote = messages.clone();
    remote["messages"][0]["content"][1]["image_url"]["url"] =
        json!("https://example.invalid/a.png");
    split(&fixture.call(&remote), 400);
    let mut wrong_type = messages.clone();
    wrong_type["messages"][0]["content"][1] = json!({"type":"image","source":{
        "type":"base64","media_type":"image/jpeg","data":PNG_BASE64
    }});
    wrong_type.as_object_mut().unwrap().remove("max_tokens");
    split(
        &fixture.raw(&messages_request(COUNT, &wrong_type, V2026)),
        400,
    );
    messages["tools"] = json!([]);
    split(&fixture.call(&messages), 400);
    assert_eq!(engine.creates.load(Ordering::Relaxed), 2);
    assert_eq!(engine.counts.load(Ordering::Relaxed), 1);
}
