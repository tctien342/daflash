//! Shared preflight for counting and generating one opted-in QFN image prompt.
use std::num::NonZeroUsize;

use super::*;
use crate::{
    request::{ImageChat, ImagePart, ImagePrompt},
    vision::{
        VisionError,
        service::{
            MAX_COMPRESSED_BYTES, MAX_DECODED_PIXELS, MAX_IMAGES, PreparedImage, VisionService,
        },
    },
};

impl CpuCoordinator {
    pub(in crate::serving) fn attach_vision(&mut self, vision: VisionService) {
        self.vision = Some(vision);
    }

    pub(in crate::serving) fn count_image_tokens(
        &self,
        request: ImagePrompt,
        preflight: Preflight,
    ) -> Result<usize, StartError> {
        let (_, tokenizer) = self.family.qfn()?;
        let (profile, request) = self.prepare_image_prompt(tokenizer, &request, None, preflight)?;
        prompt_count(&profile, request.prompt.ids)
    }

    pub(in crate::serving) fn offer_image_chat(
        &self,
        chat: ImageChat,
        preflight: Preflight,
    ) -> Result<Generation, StartError> {
        let (pack, tokenizer) = self.family.qfn()?;
        let observation = self.stats.clone().map(|stats| (stats, Instant::now()));
        let (profile, planned) =
            self.prepare_image_prompt(tokenizer, &chat.prompt, chat.context_limit, preflight)?;
        profile
            .check_budget(planned.prompt.ids.len(), chat.max_tokens)
            .map_err(start_error)?;
        let vision = self.vision()?;
        let embeddings = within_deadline(preflight, Instant::now, || {
            planned
                .images
                .into_iter()
                .map(|image| {
                    vision
                        .encode(image, preflight.deadline)
                        .map_err(|e| match e {
                            VisionError::QueueFull => StartError::Full,
                            VisionError::Cancelled if preflight.expired() => StartError::Deadline,
                            _ => StartError::Unavailable(e.to_string()),
                        })
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        let media = super::super::prefill::media::Media::new(
            planned.prompt.ids.len(),
            planned.prompt.images,
            embeddings,
        )
        .map_err(StartError::Unavailable)?;
        if preflight.expired() {
            return Err(StartError::Deadline);
        }
        let checked = CheckedOffer {
            prompt: planned.prompt.ids,
            limit: chat.max_tokens,
        };
        let execution = self.execution.clone();
        launch_with(
            &self.pool,
            Arc::clone(tokenizer),
            checked,
            || CpuAdmission::reserve(Arc::clone(pack), execution, &self.state_budget),
            CpuAdmission::bind,
            observation,
            |cpu, tok, prompt, limit, slot| {
                let target = super::super::prefill::media::MediaTarget::new(cpu, media);
                generate_for_target(target, tok, prompt, limit, slot)
            },
        )
    }

    fn vision(&self) -> Result<&VisionService, StartError> {
        self.vision.as_ref().ok_or_else(|| {
            StartError::Unavailable("inline PNG input requires an enabled CPU projector".into())
        })
    }

    fn prepare_image_prompt(
        &self,
        tokenizer: &QfnTokenizer,
        request: &ImagePrompt,
        context_limit: Option<usize>,
        preflight: Preflight,
    ) -> Result<(ResolvedProfile, Planned), StartError> {
        within_deadline(preflight, Instant::now, || {
            let profile = self
                .policy
                .resolve(
                    &request.model,
                    context_limit,
                    preflight.quality.map(Quality::name),
                )
                .map_err(start_error)?;
            let vision = self.vision()?;
            let planned = plan(vision, tokenizer, request, preflight)?;
            Ok((profile, planned))
        })
    }
}

struct Planned {
    prompt: model::ImagePrompt,
    images: Vec<PreparedImage>,
}

fn plan(
    vision: &VisionService,
    tokenizer: &QfnTokenizer,
    request: &ImagePrompt,
    preflight: Preflight,
) -> Result<Planned, StartError> {
    let mut parts = Vec::with_capacity(request.user.len());
    let mut images = Vec::new();
    let mut compressed = MAX_COMPRESSED_BYTES;
    let mut pixels = MAX_DECODED_PIXELS;
    let mut image_tokens = vision.max_image_tokens();
    for part in &request.user {
        if preflight.expired() {
            return Err(StartError::Deadline);
        }
        match part {
            ImagePart::Text(text) => parts.push(model::ImagePart::Text(text)),
            ImagePart::Png(png) => {
                if images.len() == MAX_IMAGES {
                    return Err(StartError::Invalid("too many inline images".into()));
                }
                compressed = compressed.checked_sub(png.len()).ok_or_else(|| {
                    StartError::Invalid("combined inline PNG byte limit exceeded".into())
                })?;
                let prepared = vision
                    .prepare_png(png, pixels)
                    .map_err(|e| StartError::Invalid(e.to_string()))?;
                pixels = pixels.checked_sub(prepared.pixels()).ok_or_else(|| {
                    StartError::Invalid("combined decoded pixel limit exceeded".into())
                })?;
                let tokens = NonZeroUsize::new(prepared.plan.grid.tokens())
                    .expect("vision plan has positive token count");
                image_tokens = image_tokens.checked_sub(tokens.get()).ok_or_else(|| {
                    StartError::Invalid("combined image token limit exceeded".into())
                })?;
                parts.push(model::ImagePart::Image(tokens));
                images.push(prepared);
            }
        }
    }
    let prompt = model::render_image_chat(tokenizer, request.system.as_deref(), &parts)
        .map_err(StartError::Invalid)?;
    Ok(Planned { prompt, images })
}
