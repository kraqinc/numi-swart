# Advanced perception

This subsystem is a Rust orchestration layer, not a neural model by itself. The remote adapter is opt-in and uses configurable OpenAI-compatible endpoints.

## Build

The remote adapter is behind the optional Cargo feature:

```sh
cargo check --workspace --all-targets --all-features
cargo test --workspace --all-targets --all-features
```

## Configure

Copy `.env.example` to your local environment and set `HF_TOKEN` for hosted Hugging Face Inference Providers. Do not commit the token.

Defaults:

- Vision: `Qwen/Qwen3-VL-8B-Instruct` at `https://router.huggingface.co/v1/chat/completions`.
- Speech transcription: `openai/whisper-large-v3` at `https://router.huggingface.co/v1/audio/transcriptions`.
- Video: at most 12 frames are uniformly sampled per remote request. The sampling count can be changed with `NUMI_PERCEPTION_VIDEO_FRAMES`.
- HTTP timeout: 120 seconds by default.

The endpoints and model IDs can be overridden with `NUMI_VISION_ENDPOINT`, `NUMI_VISION_MODEL`, `NUMI_AUDIO_TRANSCRIPTION_ENDPOINT`, and `NUMI_AUDIO_MODEL`. A local OpenAI-compatible server can be used by replacing the endpoint and leaving `HF_TOKEN` unset.

## Rust usage

```rust
use numi_swart::perception::{
    ImageInput, Input, MediaPayload, PerceptionConfig,
    PerceptionPipeline, RemotePerceptionBackend,
};

fn analyze_image(bytes: Vec<u8>) -> Result<(), String> {
    let backend = RemotePerceptionBackend::from_env()?;
    let config = PerceptionConfig {
        enabled: true,
        images_enabled: true,
        ..PerceptionConfig::default()
    };
    let pipeline = PerceptionPipeline::new(backend, config);
    let input = Input::Image(ImageInput {
        media: MediaPayload::new("image/png", bytes),
        captured_at_ms: None,
        alt_text: None,
    });
    let result = pipeline.process(&input).map_err(|error| error.to_string())?;
    println!("{}", result.summary);
    Ok(())
}
```

The backend is synchronous because the existing perception contract is synchronous. Do not call it directly on an async executor thread; use a blocking worker such as Tokio's `spawn_blocking` when integrating it into an async server.

## Implemented in this stage

- Images: OCR-style transcription of visible text, normalized text regions, object descriptions, and spatial relations through Qwen3-VL.
- Screenshots: UI element and layout inspection. This analyzes a caller-supplied screenshot; it does not capture or control the device.
- Charts, tables, and diagrams: structured extraction requests with labels, values, axes, and connections. Values not legible to the model must be reported as uncertain.
- Video: caller-supplied timestamped frames, uniform frame sampling, visual timeline observations, plus audio transcription when an audio track is supplied.
- Audio: speech transcription and segment timestamps through the configured transcription endpoint.
- Documents: UTF-8 plain text, Markdown, CSV, and HTML are analyzed as text.

## Explicit limitations

- No neural encoder or model weights are bundled in this repository; the default backend sends media to the configured remote endpoint.
- The Whisper transcription route does not classify non-speech sounds. Results include a warning that acoustic event classification is not configured.
- PDF and DOCX bytes are not decoded in this stage. The caller must extract text or render document pages to images before passing them in.
- Video is sampled, not decoded or analyzed frame-by-frame in full. Short events between selected frames can be missed.
- The remote model's confidence field is an estimate and is not calibrated. Audio segments use a neutral placeholder because the transcription route does not provide per-segment confidence.
- Raw image/audio/video bytes are sent to the configured endpoint. Use only endpoints and media you are permitted to transmit.
- Perception remains disabled by default in `PerceptionConfig`; callers must explicitly enable each modality.
- There is not yet an HTTP perception route. The library pipeline is the integration point for the later API stage.
