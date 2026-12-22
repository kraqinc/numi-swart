//! Remote multimodal inference adapters.
//!
//! The backend uses OpenAI-compatible Hugging Face endpoints by default. It
//! sends validated media only after the caller explicitly invokes the pipeline.

use std::{collections::HashMap, env, io::Read, time::Duration};

use base64::{engine::general_purpose::STANDARD, Engine as _};
use reqwest::blocking::{
    multipart::{Form, Part},
    Client, RequestBuilder, Response,
};
use serde::Deserialize;
use serde_json::{json, Value};

use super::{
    input::{AudioInput, DocumentInput, Input, MediaPayload, ScreenInput, VideoInput},
    observation::{Modality, Observation, ObservationKind, PerceptionResult, TemporalEvent},
    pipeline::PerceptionBackend,
};

const DEFAULT_VISION_ENDPOINT: &str =
    "https://router.huggingface.co/v1/chat/completions";
const DEFAULT_AUDIO_ENDPOINT: &str =
    "https://router.huggingface.co/v1/audio/transcriptions";
const DEFAULT_VISION_MODEL: &str = "Qwen/Qwen3-VL-8B-Instruct";
const DEFAULT_AUDIO_MODEL: &str = "openai/whisper-large-v3";
const MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Remote endpoint configuration. The same adapter can target Hugging Face or
/// any local server exposing compatible chat-completion/transcription routes.
#[derive(Clone, Debug)]
pub struct RemotePerceptionConfig {
    pub vision_endpoint: String,
    pub vision_model: String,
    pub audio_transcription_endpoint: String,
    pub audio_model: String,
    pub api_token: Option<String>,
    pub timeout: Duration,
    /// Maximum number of uniformly sampled video frames sent in one request.
    pub max_video_frames_per_request: usize,
}

impl Default for RemotePerceptionConfig {
    fn default() -> Self {
        Self {
            vision_endpoint: DEFAULT_VISION_ENDPOINT.into(),
            vision_model: DEFAULT_VISION_MODEL.into(),
            audio_transcription_endpoint: DEFAULT_AUDIO_ENDPOINT.into(),
            audio_model: DEFAULT_AUDIO_MODEL.into(),
            api_token: None,
            timeout: Duration::from_secs(120),
            max_video_frames_per_request: 12,
        }
    }
}

impl RemotePerceptionConfig {
    /// Loads provider settings from environment variables. A missing token is
    /// allowed for local endpoints; hosted Hugging Face calls require HF_TOKEN.
    pub fn from_env() -> Result<Self, String> {
        let mut config = Self::default();
        config.vision_endpoint = env_value("NUMI_VISION_ENDPOINT", &config.vision_endpoint);
        config.vision_model = env_value("NUMI_VISION_MODEL", &config.vision_model);
        config.audio_transcription_endpoint = env_value(
            "NUMI_AUDIO_TRANSCRIPTION_ENDPOINT",
            &config.audio_transcription_endpoint,
        );
        config.audio_model = env_value("NUMI_AUDIO_MODEL", &config.audio_model);
        config.api_token = env::var("HF_TOKEN")
            .or_else(|_| env::var("HUGGINGFACE_HUB_TOKEN"))
            .ok()
            .filter(|token| !token.trim().is_empty());

        if let Ok(value) = env::var("NUMI_PERCEPTION_TIMEOUT_SECS") {
            let seconds = value
                .parse::<u64>()
                .map_err(|_| "NUMI_PERCEPTION_TIMEOUT_SECS must be a positive integer")?;
            if seconds == 0 {
                return Err("NUMI_PERCEPTION_TIMEOUT_SECS must be greater than zero".into());
            }
            config.timeout = Duration::from_secs(seconds);
        }

        if let Ok(value) = env::var("NUMI_PERCEPTION_VIDEO_FRAMES") {
            let frames = value
                .parse::<usize>()
                .map_err(|_| "NUMI_PERCEPTION_VIDEO_FRAMES must be a positive integer")?;
            if frames == 0 || frames > 96 {
                return Err("NUMI_PERCEPTION_VIDEO_FRAMES must be between 1 and 96".into());
            }
            config.max_video_frames_per_request = frames;
        }

        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        if self.vision_endpoint.trim().is_empty()
            || self.vision_model.trim().is_empty()
            || self.audio_transcription_endpoint.trim().is_empty()
            || self.audio_model.trim().is_empty()
        {
            return Err("perception endpoints and model IDs must not be empty".into());
        }
        if self.timeout.is_zero() {
            return Err("perception timeout must be greater than zero".into());
        }
        if self.max_video_frames_per_request == 0
            || self.max_video_frames_per_request > 96
        {
            return Err("video frame budget must be between 1 and 96".into());
        }
        Ok(())
    }
}

/// Qwen3-VL vision adapter plus Whisper-compatible audio transcription.
pub struct RemotePerceptionBackend {
    config: RemotePerceptionConfig,
    client: Client,
}

impl RemotePerceptionBackend {
    pub fn new(config: RemotePerceptionConfig) -> Result<Self, String> {
        config.validate()?;
        let client = Client::builder()
            .timeout(config.timeout)
            .build()
            .map_err(|error| format!("could not build perception HTTP client: {error}"))?;
        Ok(Self { config, client })
    }

    pub fn from_env() -> Result<Self, String> {
        Self::new(RemotePerceptionConfig::from_env()?)
    }

    pub fn config(&self) -> &RemotePerceptionConfig {
        &self.config
    }

    fn authorized(&self, request: RequestBuilder, endpoint: &str) -> RequestBuilder {
        match self.config.api_token.as_deref() {
            Some(token) if is_trusted_hf_endpoint(endpoint) => request.bearer_auth(token),
            _ => request,
        }
    }

    fn analyze_visual<'a>(
        &self,
        modality: Modality,
        task: &str,
        metadata: &str,
        media: Vec<(String, Option<u64>, &'a MediaPayload)>,
        mut warnings: Vec<String>,
    ) -> Result<PerceptionResult, String> {
        if media.is_empty() {
            return Err("visual perception requires at least one image".into());
        }

        let mut content = vec![json!({
            "type": "text",
            "text": visual_prompt(modality, task, metadata)
        })];

        for (label, timestamp_ms, image) in media {
            let mime = normalized_mime(&image.mime_type);
            let encoded = STANDARD.encode(&image.bytes);
            let data_url = format!("data:{mime};base64,{encoded}");
            let timestamp = timestamp_ms
                .map(|value| format!(" at timestamp {value} ms"))
                .unwrap_or_default();
            content.push(json!({
                "type": "text",
                "text": format!("{label}{timestamp}")
            }));
            content.push(json!({
                "type": "image_url",
                "image_url": { "url": data_url }
            }));
        }

        let body = json!({
            "model": self.config.vision_model,
            "temperature": 0.0,
            "max_tokens": 4096,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a careful visual perception component. Return only a JSON object matching the requested schema. Never invent unreadable text, objects, coordinates, or events. Confidence is an estimate, not a calibrated probability."
                },
                {
                    "role": "user",
                    "content": content
                }
            ]
        });

        let response = self
            .authorized(self.client.post(&self.config.vision_endpoint), &self.config.vision_endpoint)
            .json(&body)
            .send()
            .map_err(|error| format!("vision request failed: {error}"))?;
        let response_body = read_response(response, "vision")?;
        let text = extract_chat_text(&response_body)?;
        let mut result = parse_structured_result(&text, modality)?;
        result.warnings.append(&mut warnings);
        Ok(result)
    }

    fn analyze_text_document(&self, document: &DocumentInput) -> Result<PerceptionResult, String> {
        let mime = normalized_mime(&document.media.mime_type);
        if !matches!(
            mime.as_str(),
            "text/plain" | "text/markdown" | "text/csv" | "text/html"
        ) {
            return Err(format!(
                "direct document extraction for '{}' is not implemented; convert PDF/DOCX pages to images or extract text in the caller adapter",
                document.media.mime_type
            ));
        }

        let text = std::str::from_utf8(&document.media.bytes)
            .map_err(|_| "text document is not valid UTF-8".to_string())?;
        let filename = document.filename.as_deref().unwrap_or("unnamed document");
        let task = format!(
            "Analyze the following {mime} document named {filename}. Extract its structure, headings, tables, chart data represented in text, important entities, and relationships. Preserve exact values and explicitly mark uncertainty.\n\nDOCUMENT CONTENT:\n{text}"
        );
        self.analyze_text_prompt(Modality::Document, &task)
    }

    fn analyze_text_prompt(
        &self,
        modality: Modality,
        task: &str,
    ) -> Result<PerceptionResult, String> {
        let body = json!({
            "model": self.config.vision_model,
            "temperature": 0.0,
            "max_tokens": 4096,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a structured document perception component. Return only a JSON object matching the requested schema. Do not invent missing facts."
                },
                {
                    "role": "user",
                    "content": format!(
                        "{task}\n\nReturn JSON with: summary, observations, spatial_relations, timeline, warnings. Observation kinds: text, text_region, object, action, scene, speech, sound, ui_element, table, chart, diagram, unknown. Use null for unavailable timestamps and regions. Use normalized 0..1 coordinates only when they are actually known."
                    )
                }
            ]
        });
        let response = self
            .authorized(self.client.post(&self.config.vision_endpoint), &self.config.vision_endpoint)
            .json(&body)
            .send()
            .map_err(|error| format!("document analysis request failed: {error}"))?;
        let response_body = read_response(response, "document")?;
        let text = extract_chat_text(&response_body)?;
        parse_structured_result(&text, modality)
    }

    fn transcribe_audio(&self, audio: &AudioInput) -> Result<PerceptionResult, String> {
        let part = Part::bytes(audio.media.bytes.clone())
            .file_name(format!("audio.{}", file_extension(&audio.media.mime_type)))
            .mime_str(&normalized_mime(&audio.media.mime_type))
            .map_err(|error| format!("invalid audio MIME type: {error}"))?;
        let form = Form::new()
            .text("model", self.config.audio_model.clone())
            .text("response_format", "verbose_json")
            .text("timestamp_granularities[]", "segment")
            .part("file", part);
        let response = self
            .authorized(
                self.client.post(&self.config.audio_transcription_endpoint),
                &self.config.audio_transcription_endpoint,
            )
            .multipart(form)
            .send()
            .map_err(|error| format!("audio transcription request failed: {error}"))?;
        let body = read_response(response, "audio transcription")?;
        let transcript: TranscriptResponse = serde_json::from_str(&body).map_err(|error| {
            format!("audio transcription endpoint returned invalid JSON: {error}")
        })?;
        Ok(transcript_to_result(transcript, audio.duration_ms))
    }

    fn analyze_video(&self, video: &VideoInput) -> Result<PerceptionResult, String> {
        let indices = sample_indices(
            video.frames.len(),
            self.config.max_video_frames_per_request,
        );
        let sampled = indices.len() < video.frames.len();
        let media = indices
            .iter()
            .map(|index| {
                let frame = &video.frames[*index];
                (
                    format!("Video frame {}", index + 1),
                    Some(frame.timestamp_ms),
                    &frame.image,
                )
            })
            .collect();
        let mut warnings = Vec::new();
        if sampled {
            warnings.push(format!(
                "Video frame sampling: analyzed {} of {} frames uniformly; brief events between sampled frames may be missed.",
                indices.len(),
                video.frames.len()
            ));
        }

        let mut result = self.analyze_visual(
            Modality::Video,
            "Analyze the video as an ordered sequence, not as unrelated still images. Identify objects, visible text, actions, state changes, scene transitions, and temporal order. Build timeline events using the supplied frame timestamps. Do not infer motion that is not supported by at least two observed frames.",
            &format!("Video duration: {} ms. Frames are listed in chronological order.", video.duration_ms),
            media,
            warnings,
        )?;

        if let Some(audio) = &video.audio {
            match self.transcribe_audio(audio) {
                Ok(audio_result) => merge_audio_timeline(&mut result, audio_result),
                Err(error) => result
                    .warnings
                    .push(format!("Video audio transcription unavailable: {error}")),
            }
        }
        Ok(result)
    }

    fn analyze_screen(&self, screen: &ScreenInput) -> Result<PerceptionResult, String> {
        let metadata = format!(
            "Application: {}. Window title: {}. Capture timestamp: {} ms.",
            screen.application.as_deref().unwrap_or("unknown"),
            screen.window_title.as_deref().unwrap_or("unknown"),
            screen.captured_at_ms
        );
        self.analyze_visual(
            Modality::Screen,
            "Analyze this application screenshot as a user interface. OCR all legible text. Identify UI elements, their labels, approximate positions, enabled/disabled states when visible, navigation structure, and likely actions. Report visual layout issues only when clearly observable; do not claim to interact with the interface.",
            &metadata,
            vec![("Screenshot".into(), Some(screen.captured_at_ms), &screen.image)],
            Vec::new(),
        )
    }
}

impl PerceptionBackend for RemotePerceptionBackend {
    fn analyze(&self, input: &Input) -> Result<PerceptionResult, String> {
        match input {
            Input::Text(text) => Ok(PerceptionResult {
                modality: Modality::Text,
                summary: text.trim().to_owned(),
                observations: vec![Observation {
                    id: "text-0".into(),
                    kind: ObservationKind::Text,
                    content: text.trim().to_owned(),
                    confidence: 1.0,
                    timestamp_ms: None,
                    region: None,
                }],
                spatial_relations: Vec::new(),
                timeline: Vec::new(),
                warnings: Vec::new(),
            }),
            Input::Image(image) => self.analyze_visual(
                Modality::Image,
                "Inspect the image carefully. Perform OCR: transcribe visible text verbatim and create text_region observations with normalized bounding boxes. Detect visible objects and their positions. Understand tables, charts, plots, and diagrams; preserve labels, axes, units, values, and connections. Do not guess illegible content.",
                image.alt_text.as_deref().unwrap_or("No caller-provided alt text."),
                vec![("Image".into(), image.captured_at_ms, &image.media)],
                Vec::new(),
            ),
            Input::Screen(screen) => self.analyze_screen(screen),
            Input::Audio(audio) => self.transcribe_audio(audio),
            Input::Video(video) => self.analyze_video(video),
            Input::Document(document) => self.analyze_text_document(document),
        }
    }
}

#[derive(Debug, Deserialize)]
struct StructuredOutput {
    summary: String,
    #[serde(default)]
    observations: Vec<Observation>,
    #[serde(default)]
    spatial_relations: Vec<super::observation::SpatialRelation>,
    #[serde(default)]
    timeline: Vec<TemporalEvent>,
    #[serde(default)]
    warnings: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct TranscriptResponse {
    #[serde(default)]
    text: String,
    #[serde(default)]
    segments: Vec<TranscriptSegment>,
}

#[derive(Debug, Deserialize)]
struct TranscriptSegment {
    start: f64,
    end: f64,
    text: String,
}

fn visual_prompt(modality: Modality, task: &str, metadata: &str) -> String {
    format!(
        "Input modality: {modality:?}.\nMetadata: {metadata}\nTask: {task}\n\nReturn exactly one JSON object with this shape:\n{{\"summary\":\"concise grounded summary\",\"observations\":[{{\"id\":\"unique-id\",\"kind\":\"text_region|object|action|scene|ui_element|table|chart|diagram|unknown\",\"content\":\"specific observation\",\"confidence\":0.0,\"timestamp_ms\":null,\"region\":{{\"x\":0.0,\"y\":0.0,\"width\":0.1,\"height\":0.1}}}}],\"spatial_relations\":[{{\"from_observation\":\"existing-id\",\"relation\":\"left_of|right_of|above|below|inside|contains|overlaps|in_front_of|behind|near|touching\",\"to_observation\":\"existing-id\",\"confidence\":0.0}}],\"timeline\":[{{\"label\":\"event\",\"start_ms\":0,\"end_ms\":1,\"observation_ids\":[\"existing-id\"]}}],\"warnings\":[]}}.\nUse normalized top-left image coordinates from 0 to 1. Region may be null when location cannot be grounded. Every referenced ID must exist. Timestamps must use supplied capture/frame times. For OCR, preserve punctuation, casing, and line breaks as closely as possible. For charts/tables, distinguish values read from the image from interpretations. For diagrams, describe nodes and directed connections. Do not identify people or infer sensitive personal traits. If something is unclear, say so in warnings.\n\n{task}"
    )
}

fn parse_structured_result(text: &str, modality: Modality) -> Result<PerceptionResult, String> {
    let json_text = extract_json_object(text)?;
    let parsed: StructuredOutput = serde_json::from_str(json_text)
        .map_err(|error| format!("model returned invalid perception JSON: {error}"))?;
    if parsed.summary.trim().is_empty() {
        return Err("model returned an empty perception summary".into());
    }
    Ok(PerceptionResult {
        modality,
        summary: parsed.summary,
        observations: parsed.observations,
        spatial_relations: parsed.spatial_relations,
        timeline: parsed.timeline,
        warnings: parsed.warnings,
    })
}

fn extract_chat_text(body: &str) -> Result<String, String> {
    let value: Value = serde_json::from_str(body)
        .map_err(|error| format!("chat endpoint returned invalid JSON: {error}"))?;
    let content = value
        .pointer("/choices/0/message/content")
        .ok_or_else(|| "chat endpoint response has no choices[0].message.content".to_string())?;
    if let Some(text) = content.as_str() {
        return Ok(text.to_owned());
    }
    if let Some(parts) = content.as_array() {
        let mut output = String::new();
        for part in parts {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                if !output.is_empty() {
                    output.push('\n');
                }
                output.push_str(text);
            }
        }
        if !output.is_empty() {
            return Ok(output);
        }
    }
    Err("chat endpoint returned an empty or unsupported message content shape".into())
}

fn extract_json_object(text: &str) -> Result<&str, String> {
    let trimmed = text.trim();
    let fence = char::from(96).to_string().repeat(3);
    let json_fence = format!("{fence}json");
    let unfenced = trimmed
        .strip_prefix(&json_fence)
        .or_else(|| trimmed.strip_prefix(&fence))
        .unwrap_or(trimmed)
        .trim_end_matches(&fence)
        .trim();
    let start = unfenced
        .find('{')
        .ok_or_else(|| "model response does not contain a JSON object".to_string())?;
    let end = unfenced
        .rfind('}')
        .ok_or_else(|| "model response contains an incomplete JSON object".to_string())?;
    if end < start {
        return Err("model response contains malformed JSON boundaries".into());
    }
    Ok(&unfenced[start..=end])
}

fn read_response(response: Response, operation: &str) -> Result<String, String> {
    let status = response.status();
    if response
        .content_length()
        .is_some_and(|length| length > MAX_RESPONSE_BYTES as u64)
    {
        return Err(format!(
            "{operation} response exceeded the {} byte limit",
            MAX_RESPONSE_BYTES
        ));
    }

    // Enforce the cap while reading, not after allocating the entire response.
    let mut limited = response.take(MAX_RESPONSE_BYTES as u64 + 1);
    let mut bytes = Vec::new();
    limited
        .read_to_end(&mut bytes)
        .map_err(|error| format!("{operation} response could not be read: {error}"))?;
    if bytes.len() > MAX_RESPONSE_BYTES {
        return Err(format!(
            "{operation} response exceeded the {} byte limit",
            MAX_RESPONSE_BYTES
        ));
    }

    let body = String::from_utf8(bytes)
        .map_err(|error| format!("{operation} response was not valid UTF-8: {error}"))?;
    if !status.is_success() {
        return Err(format!(
            "{operation} endpoint returned HTTP {status}: {}",
            truncate(&body, 1200)
        ));
    }
    Ok(body)
}

fn is_trusted_hf_endpoint(endpoint: &str) -> bool {
    reqwest::Url::parse(endpoint).ok().is_some_and(|url| {
        url.scheme() == "https"
            && url.host_str().is_some_and(|host| {
                host == "huggingface.co" || host.ends_with(".huggingface.co")
            })
    })
}

fn transcript_to_result(
    transcript: TranscriptResponse,
    duration_ms: u64,
) -> PerceptionResult {
    let text = transcript.text.trim();
    let mut observations = Vec::new();
    let mut timeline = Vec::new();
    let mut warnings = vec![
        "This endpoint performs speech transcription only; acoustic event classification is not configured.".into(),
    ];

    for (index, segment) in transcript.segments.into_iter().enumerate() {
        let segment_text = segment.text.trim();
        if segment_text.is_empty() {
            continue;
        }
        let start_ms = seconds_to_ms(segment.start).min(duration_ms);
        let end_ms = seconds_to_ms(segment.end).min(duration_ms).max(start_ms);
        let id = format!("speech-{index}");
        observations.push(Observation {
            id: id.clone(),
            kind: ObservationKind::Speech,
            content: segment_text.to_owned(),
            confidence: 0.5,
            timestamp_ms: Some(start_ms),
            region: None,
        });
        timeline.push(TemporalEvent {
            label: segment_text.to_owned(),
            start_ms,
            end_ms,
            observation_ids: vec![id],
        });
    }

    if observations.is_empty() && !text.is_empty() {
        observations.push(Observation {
            id: "speech-0".into(),
            kind: ObservationKind::Speech,
            content: text.to_owned(),
            confidence: 0.5,
            timestamp_ms: None,
            region: None,
        });
        warnings.push(
            "The transcription response did not include segment timestamps; temporal alignment is unavailable.".into(),
        );
    } else if text.is_empty() {
        warnings.push("No speech transcript was returned by the audio model.".into());
    }

    PerceptionResult {
        modality: Modality::Audio,
        summary: if text.is_empty() {
            "No speech transcript was detected.".into()
        } else {
            format!("Audio transcription: {text}")
        },
        observations,
        spatial_relations: Vec::new(),
        timeline,
        warnings,
    }
}

fn merge_audio_timeline(video: &mut PerceptionResult, mut audio: PerceptionResult) {
    let mut ids = HashMap::new();
    for observation in &mut audio.observations {
        let new_id = format!("audio-{}", observation.id);
        ids.insert(observation.id.clone(), new_id.clone());
        observation.id = new_id;
        video.observations.push(observation.clone());
    }
    for event in &mut audio.timeline {
        for id in &mut event.observation_ids {
            if let Some(mapped) = ids.get(id) {
                *id = mapped.clone();
            }
        }
        video.timeline.push(event.clone());
    }
    if !audio.summary.is_empty() {
        video.summary.push_str("\nAudio: ");
        video.summary.push_str(&audio.summary);
    }
    video.warnings.append(&mut audio.warnings);
}

fn sample_indices(total: usize, max_frames: usize) -> Vec<usize> {
    if total <= max_frames {
        return (0..total).collect();
    }
    if max_frames == 1 {
        return vec![total / 2];
    }
    (0..max_frames)
        .map(|index| index * (total - 1) / (max_frames - 1))
        .collect()
}

fn seconds_to_ms(seconds: f64) -> u64 {
    if !seconds.is_finite() || seconds <= 0.0 {
        0
    } else {
        (seconds * 1000.0).round().min(u64::MAX as f64) as u64
    }
}

fn env_value(name: &str, default: &str) -> String {
    env::var(name)
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| default.to_owned())
}

fn normalized_mime(mime_type: &str) -> String {
    mime_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
}

fn file_extension(mime_type: &str) -> &'static str {
    match normalized_mime(mime_type).as_str() {
        "audio/wav" | "audio/x-wav" => "wav",
        "audio/mpeg" => "mp3",
        "audio/mp4" => "m4a",
        "audio/ogg" => "ogg",
        "audio/flac" => "flac",
        "audio/webm" => "webm",
        _ => "bin",
    }
}

fn truncate(value: &str, max_chars: usize) -> String {
    let mut output: String = value.chars().take(max_chars).collect();
    if value.chars().count() > max_chars {
        output.push_str("...");
    }
    output
}

#[cfg(test)]
mod tests {
    use super::{
        extract_chat_text, extract_json_object, is_trusted_hf_endpoint,
        parse_structured_result, sample_indices, transcript_to_result, TranscriptResponse,
        TranscriptSegment,
    };
    use crate::perception::{Modality, ObservationKind};

    #[test]
    fn only_sends_hugging_face_tokens_to_https_hugging_face_hosts() {
        assert!(is_trusted_hf_endpoint("https://router.huggingface.co/v1/chat/completions"));
        assert!(is_trusted_hf_endpoint("https://api-inference.huggingface.co/model"));
        assert!(!is_trusted_hf_endpoint("http://router.huggingface.co/v1/chat/completions"));
        assert!(!is_trusted_hf_endpoint("https://example.com/v1/chat/completions"));
    }

    #[test]
    fn parses_fenced_structured_model_output() {
        let fence = char::from(96).to_string().repeat(3);
        let response = format!(
            "{fence}json\n{{\"summary\":\"A chart with two bars\",\"observations\":[{{\"id\":\"chart\",\"kind\":\"chart\",\"content\":\"Two bars compare values\",\"confidence\":0.9,\"timestamp_ms\":null,\"region\":null}}],\"spatial_relations\":[],\"timeline\":[],\"warnings\":[]}}\n{fence}"
        );
        let result =
            parse_structured_result(&response, Modality::Image).expect("valid model output");
        assert_eq!(result.modality, Modality::Image);
        assert_eq!(result.observations[0].kind, ObservationKind::Chart);
    }

    #[test]
    fn accepts_openai_style_content_blocks() {
        let body = r#"{"choices":[{"message":{"content":[{"type":"text","text":"{\"summary\":\"ok\"}"}]}}]}"#;
        assert_eq!(extract_chat_text(body).expect("content"), "{\"summary\":\"ok\"}");
    }

    #[test]
    fn extracts_json_when_model_adds_short_preamble() {
        assert_eq!(
            extract_json_object("Result:\n{\"summary\":\"ok\"}\nDone").expect("JSON"),
            "{\"summary\":\"ok\"}"
        );
    }

    #[test]
    fn samples_video_frames_uniformly_and_keeps_endpoints() {
        assert_eq!(sample_indices(100, 5), vec![0, 24, 49, 74, 99]);
        assert_eq!(sample_indices(4, 8), vec![0, 1, 2, 3]);
        assert_eq!(sample_indices(10, 1), vec![5]);
    }

    #[test]
    fn transcription_segments_become_timed_speech_observations() {
        let result = transcript_to_result(
            TranscriptResponse {
                text: "Turn left now".into(),
                segments: vec![TranscriptSegment {
                    start: 1.25,
                    end: 2.0,
                    text: "Turn left now".into(),
                }],
            },
            5_000,
        );
        assert_eq!(result.modality, Modality::Audio);
        assert_eq!(result.observations[0].kind, ObservationKind::Speech);
        assert_eq!(result.observations[0].timestamp_ms, Some(1_250));
        assert_eq!(result.timeline[0].end_ms, 2_000);
    }
}
