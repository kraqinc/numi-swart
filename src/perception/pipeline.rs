use thiserror::Error;

use super::{
    config::PerceptionConfig,
    input::{AudioInput, DocumentInput, ImageInput, Input, MediaPayload, VideoInput},
    observation::{Modality, PerceptionResult},
    spatial::infer_missing_spatial_relations,
};

/// Adapter implemented by a real model backend. It receives validated inputs
/// and returns structured observations; this crate deliberately contains no
/// fake vision model.
pub trait PerceptionBackend: Send + Sync {
    fn analyze(&self, input: &Input) -> Result<PerceptionResult, String>;
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PerceptionError {
    #[error("{0:?} perception is disabled in configuration")]
    Disabled(Modality),
    #[error("invalid perception input: {0}")]
    InvalidInput(String),
    #[error("perception input is {actual} bytes; the limit is {limit} bytes")]
    PayloadTooLarge { actual: usize, limit: usize },
    #[error("perception backend failed: {0}")]
    Backend(String),
    #[error("invalid perception backend output: {0}")]
    InvalidOutput(String),
}

/// Validates modality gates and resource limits before calling model inference.
pub struct PerceptionPipeline<B> {
    backend: B,
    config: PerceptionConfig,
}

impl<B> PerceptionPipeline<B> {
    pub fn new(backend: B, config: PerceptionConfig) -> Self {
        Self { backend, config }
    }

    pub fn config(&self) -> &PerceptionConfig {
        &self.config
    }
}

impl<B: PerceptionBackend> PerceptionPipeline<B> {
    pub fn process(&self, input: &Input) -> Result<PerceptionResult, PerceptionError> {
        self.config
            .validate()
            .map_err(|reason| PerceptionError::InvalidInput(reason.into()))?;

        let modality = input.modality();
        if !self.config.supports(modality) {
            return Err(PerceptionError::Disabled(modality));
        }

        validate_input(input, &self.config)?;
        let mut result = self
            .backend
            .analyze(input)
            .map_err(PerceptionError::Backend)?;

        if result.modality != modality {
            return Err(PerceptionError::InvalidOutput(
                "backend modality does not match the submitted input".into(),
            ));
        }

        infer_missing_spatial_relations(
            &mut result,
            self.config.limits.max_observations,
        );

        result
            .validate(
                self.config.limits.max_observations,
                self.config.limits.max_text_bytes,
            )
            .map_err(PerceptionError::InvalidOutput)?;

        Ok(result)
    }
}

fn validate_input(input: &Input, config: &PerceptionConfig) -> Result<(), PerceptionError> {
    let limits = &config.limits;
    match input {
        Input::Text(text) => {
            if text.trim().is_empty() {
                return Err(PerceptionError::InvalidInput("text cannot be empty".into()));
            }
            if text.len() > limits.max_text_bytes {
                return Err(PerceptionError::PayloadTooLarge {
                    actual: text.len(),
                    limit: limits.max_text_bytes,
                });
            }
        }
        Input::Image(image) => {
            validate_image(image, limits.max_payload_bytes, limits.max_text_bytes)?;
        }
        Input::Audio(audio) => {
            validate_audio(audio, limits.max_payload_bytes, limits.max_duration_ms)?;
        }
        Input::Video(video) => {
            validate_video(video, config)?;
        }
        Input::Screen(screen) => {
            validate_image_payload(&screen.image, limits.max_payload_bytes, "screen")?;
            for value in [&screen.application, &screen.window_title].into_iter().flatten() {
                if value.len() > limits.max_text_bytes {
                    return Err(PerceptionError::PayloadTooLarge {
                        actual: value.len(),
                        limit: limits.max_text_bytes,
                    });
                }
            }
        }
        Input::Document(document) => {
            validate_document(document, limits.max_payload_bytes, limits.max_text_bytes)?;
        }
    }
    Ok(())
}

fn validate_video(video: &VideoInput, config: &PerceptionConfig) -> Result<(), PerceptionError> {
    let limits = &config.limits;
    if video.duration_ms == 0 || video.duration_ms > limits.max_duration_ms {
        return Err(PerceptionError::InvalidInput(format!(
            "video duration must be between 1 and {} ms",
            limits.max_duration_ms
        )));
    }
    if video.frames.is_empty() {
        return Err(PerceptionError::InvalidInput("video must contain at least one frame".into()));
    }
    if video.frames.len() > limits.max_video_frames {
        return Err(PerceptionError::InvalidInput(format!(
            "video contains {} frames; the limit is {}",
            video.frames.len(),
            limits.max_video_frames
        )));
    }

    let mut previous_timestamp = None;
    let mut total_bytes = 0usize;
    for frame in &video.frames {
        if frame.timestamp_ms > video.duration_ms
            || previous_timestamp.is_some_and(|previous| frame.timestamp_ms <= previous)
        {
            return Err(PerceptionError::InvalidInput(
                "video frame timestamps must be strictly increasing and within the duration".into(),
            ));
        }
        previous_timestamp = Some(frame.timestamp_ms);
        validate_image_payload(&frame.image, limits.max_payload_bytes, "video frame")?;
        total_bytes = total_bytes.saturating_add(frame.image.byte_len());
    }

    if let Some(audio) = &video.audio {
        if audio.duration_ms > video.duration_ms {
            return Err(PerceptionError::InvalidInput(
                "video audio duration cannot exceed the video duration".into(),
            ));
        }
        validate_audio(audio, limits.max_payload_bytes, limits.max_duration_ms)?;
        total_bytes = total_bytes.saturating_add(audio.media.byte_len());
    }
    ensure_payload_limit(total_bytes, limits.max_payload_bytes)
}

fn validate_image(
    image: &ImageInput,
    max_payload_bytes: usize,
    max_text_bytes: usize,
) -> Result<(), PerceptionError> {
    validate_image_payload(&image.media, max_payload_bytes, "image")?;
    if let Some(alt_text) = &image.alt_text {
        if alt_text.len() > max_text_bytes {
            return Err(PerceptionError::PayloadTooLarge {
                actual: alt_text.len(),
                limit: max_text_bytes,
            });
        }
    }
    Ok(())
}

fn validate_image_payload(
    media: &MediaPayload,
    max_bytes: usize,
    label: &str,
) -> Result<(), PerceptionError> {
    ensure_non_empty(media)?;
    let mime = normalized_mime(&media.mime_type);
    if !matches!(mime.as_str(), "image/png" | "image/jpeg" | "image/webp" | "image/avif") {
        return Err(PerceptionError::InvalidInput(format!(
            "unsupported {label} MIME type '{}'",
            media.mime_type
        )));
    }
    ensure_payload_limit(media.byte_len(), max_bytes)
}

fn validate_audio(
    audio: &AudioInput,
    max_bytes: usize,
    max_duration_ms: u64,
) -> Result<(), PerceptionError> {
    ensure_non_empty(&audio.media)?;
    let mime = normalized_mime(&audio.media.mime_type);
    if !matches!(
        mime.as_str(),
        "audio/wav" | "audio/x-wav" | "audio/mpeg" | "audio/mp4"
            | "audio/ogg" | "audio/flac" | "audio/webm"
    ) {
        return Err(PerceptionError::InvalidInput(format!(
            "unsupported audio MIME type '{}'",
            audio.media.mime_type
        )));
    }
    if !(8_000..=192_000).contains(&audio.sample_rate_hz) || !(1..=8).contains(&audio.channels) {
        return Err(PerceptionError::InvalidInput(
            "audio sample rate or channel count is outside supported bounds".into(),
        ));
    }
    if audio.duration_ms == 0 || audio.duration_ms > max_duration_ms {
        return Err(PerceptionError::InvalidInput(format!(
            "audio duration must be between 1 and {max_duration_ms} ms"
        )));
    }
    ensure_payload_limit(audio.media.byte_len(), max_bytes)
}

fn validate_document(
    document: &DocumentInput,
    max_bytes: usize,
    max_text_bytes: usize,
) -> Result<(), PerceptionError> {
    ensure_non_empty(&document.media)?;
    let mime = normalized_mime(&document.media.mime_type);
    if !matches!(
        mime.as_str(),
        "application/pdf"
            | "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            | "text/plain"
            | "text/markdown"
            | "text/html"
            | "text/csv"
    ) {
        return Err(PerceptionError::InvalidInput(format!(
            "unsupported document MIME type '{}'",
            document.media.mime_type
        )));
    }
    if document.filename.as_ref().is_some_and(|name| name.len() > max_text_bytes) {
        return Err(PerceptionError::InvalidInput("document filename is too long".into()));
    }
    if document.page_count == Some(0) {
        return Err(PerceptionError::InvalidInput(
            "document page_count must be greater than zero".into(),
        ));
    }
    ensure_payload_limit(document.media.byte_len(), max_bytes)
}

fn ensure_non_empty(media: &MediaPayload) -> Result<(), PerceptionError> {
    if media.bytes.is_empty() || media.mime_type.trim().is_empty() {
        return Err(PerceptionError::InvalidInput(
            "media bytes and MIME type must not be empty".into(),
        ));
    }
    Ok(())
}

fn ensure_payload_limit(actual: usize, limit: usize) -> Result<(), PerceptionError> {
    if actual > limit {
        return Err(PerceptionError::PayloadTooLarge { actual, limit });
    }
    Ok(())
}

fn normalized_mime(mime_type: &str) -> String {
    mime_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perception::{
        BoundingBox, Observation, ObservationKind, SpatialRelation, SpatialRelationKind,
        TemporalEvent, VideoFrame,
    };

    struct TestBackend;

    impl PerceptionBackend for TestBackend {
        fn analyze(&self, input: &Input) -> Result<PerceptionResult, String> {
            let modality = input.modality();
            Ok(PerceptionResult {
                modality,
                summary: "Test observation".into(),
                observations: vec![
                    Observation {
                        id: "object-a".into(),
                        kind: ObservationKind::Object,
                        content: "A visible object".into(),
                        confidence: 0.95,
                        timestamp_ms: Some(0),
                        region: Some(BoundingBox {
                            x: 0.1,
                            y: 0.1,
                            width: 0.2,
                            height: 0.2,
                        }),
                    },
                    Observation {
                        id: "object-b".into(),
                        kind: ObservationKind::Object,
                        content: "A second visible object".into(),
                        confidence: 0.9,
                        timestamp_ms: Some(10),
                        region: None,
                    },
                ],
                spatial_relations: vec![SpatialRelation {
                    from_observation: "object-a".into(),
                    relation: SpatialRelationKind::LeftOf,
                    to_observation: "object-b".into(),
                    confidence: 0.8,
                }],
                timeline: vec![TemporalEvent {
                    label: "Objects observed".into(),
                    start_ms: 0,
                    end_ms: 10,
                    observation_ids: vec!["object-a".into(), "object-b".into()],
                }],
                warnings: Vec::new(),
            })
        }
    }

    fn enabled_config() -> PerceptionConfig {
        PerceptionConfig {
            enabled: true,
            images_enabled: true,
            audio_enabled: true,
            video_enabled: true,
            screen_enabled: true,
            documents_enabled: true,
            ..PerceptionConfig::default()
        }
    }

    #[test]
    fn validates_media_then_returns_typed_spatial_and_temporal_observations() {
        let pipeline = PerceptionPipeline::new(TestBackend, enabled_config());
        let input = Input::Image(ImageInput {
            media: MediaPayload::new("image/jpeg", vec![1, 2, 3]),
            captured_at_ms: Some(5),
            alt_text: None,
        });

        let result = pipeline.process(&input).expect("valid image");
        assert_eq!(result.modality, Modality::Image);
        assert_eq!(result.spatial_relations.len(), 1);
        assert_eq!(result.timeline.len(), 1);
    }

    #[test]
    fn non_text_modalities_are_disabled_by_default() {
        let pipeline = PerceptionPipeline::new(TestBackend, PerceptionConfig::default());
        let input = Input::Image(ImageInput {
            media: MediaPayload::new("image/png", vec![1]),
            captured_at_ms: None,
            alt_text: None,
        });

        assert_eq!(
            pipeline.process(&input).unwrap_err(),
            PerceptionError::Disabled(Modality::Image)
        );
    }

    #[test]
    fn rejects_video_with_non_monotonic_timestamps() {
        let pipeline = PerceptionPipeline::new(TestBackend, enabled_config());
        let input = Input::Video(VideoInput {
            frames: vec![
                VideoFrame {
                    timestamp_ms: 20,
                    image: MediaPayload::new("image/jpeg", vec![1]),
                },
                VideoFrame {
                    timestamp_ms: 10,
                    image: MediaPayload::new("image/jpeg", vec![2]),
                },
            ],
            audio: None,
            duration_ms: 30,
        });

        assert!(matches!(
            pipeline.process(&input),
            Err(PerceptionError::InvalidInput(message))
                if message.contains("timestamps")
        ));
    }


    #[test]
    fn image_alt_text_uses_the_text_budget_not_the_media_budget() {
        let config = PerceptionConfig {
            enabled: true,
            images_enabled: true,
            limits: crate::perception::PerceptionLimits {
                max_payload_bytes: 1024,
                max_text_bytes: 4,
                ..crate::perception::PerceptionLimits::default()
            },
            ..PerceptionConfig::default()
        };
        let pipeline = PerceptionPipeline::new(TestBackend, config);
        let input = Input::Image(ImageInput {
            media: MediaPayload::new("image/png", vec![1, 2, 3]),
            captured_at_ms: None,
            alt_text: Some("too long".into()),
        });

        assert_eq!(
            pipeline.process(&input).unwrap_err(),
            PerceptionError::PayloadTooLarge {
                actual: 8,
                limit: 4
            }
        );
    }

    #[test]
    fn rejects_audio_track_longer_than_its_video() {
        let pipeline = PerceptionPipeline::new(TestBackend, enabled_config());
        let input = Input::Video(VideoInput {
            frames: vec![VideoFrame {
                timestamp_ms: 10,
                image: MediaPayload::new("image/jpeg", vec![1]),
            }],
            audio: Some(AudioInput {
                media: MediaPayload::new("audio/wav", vec![2]),
                sample_rate_hz: 16_000,
                channels: 1,
                duration_ms: 40,
                captured_at_ms: Some(0),
            }),
            duration_ms: 30,
        });

        assert!(matches!(
            pipeline.process(&input),
            Err(PerceptionError::InvalidInput(message))
                if message.contains("audio duration")
        ));
    }

    #[test]
    fn rejects_backend_output_with_unknown_spatial_reference() {
        struct BrokenBackend;
        impl PerceptionBackend for BrokenBackend {
            fn analyze(&self, input: &Input) -> Result<PerceptionResult, String> {
                let mut output = TestBackend.analyze(input)?;
                output.spatial_relations[0].to_observation = "missing".into();
                Ok(output)
            }
        }

        let pipeline = PerceptionPipeline::new(BrokenBackend, enabled_config());
        let input = Input::Text("inspect this".into());
        assert!(matches!(
            pipeline.process(&input),
            Err(PerceptionError::InvalidOutput(message))
                if message.contains("unknown observation")
        ));
    }

    #[test]
    fn derives_spatial_relations_from_backend_regions() {
        struct BoxBackend;

        impl PerceptionBackend for BoxBackend {
            fn analyze(&self, input: &Input) -> Result<PerceptionResult, String> {
                let mut result = TestBackend.analyze(input)?;
                result.spatial_relations.clear();
                result.observations[0].region = Some(BoundingBox {
                    x: 0.1, y: 0.1, width: 0.1, height: 0.1,
                });
                result.observations[1].region = Some(BoundingBox {
                    x: 0.8, y: 0.1, width: 0.1, height: 0.1,
                });
                Ok(result)
            }
        }

        let pipeline = PerceptionPipeline::new(BoxBackend, enabled_config());
        let result = pipeline.process(&Input::Text("test".into())).expect("valid result");
        assert_eq!(result.spatial_relations[0].relation, SpatialRelationKind::LeftOf);
    }
}
