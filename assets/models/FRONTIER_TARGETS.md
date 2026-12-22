# Frontier capability references

This file records publicly described capabilities to use as evaluation targets
for Numi-Swart. It does not claim access to proprietary weights, hidden model
internals, or private training recipes.

Checked: 2026-12-22.

## GPT-6.3 Astra

OpenAI's public description says Astra can directly perceive motion and sound,
relating speech, audio, and actions rather than relying only on transcripts or
isolated still frames. The release also describes stronger engineering and
long-running task performance.

Numi-Swart design targets inspired by those public capabilities:

- Timestamped video frames and synchronized audio in one input envelope.
- Temporal event output with references to the observations that support it.
- Explicit separation of observed facts, uncertain interpretations, and unknowns.
- A backend interface so an actual Hugging Face multimodal checkpoint can
  implement perception without coupling the Brain to a particular model.

Public reference:
https://openai.com/index/introducing-gpt-6-3-astra/

## Claude Opus 5.6

Anthropic announced Opus 5.6 on 2026-12-21. Its public release describes gains
in vision and spatial awareness, dense charts and documents, simulations,
visualizations, front-end work, 3D models, and longer engineering tasks. The
Claude Platform publishes the model identifier claude-opus-5-6.

Numi-Swart design targets:

- Normalized image regions and object observations.
- A typed spatial-relation graph (left/right, above/below, inside/overlaps,
  in-front/behind, near/touching).
- Typed document, table, chart, diagram, and interface observations.
- Validation of confidence values, bounding boxes, and evidence references
  before observations reach the Brain.

Public references:
https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6
https://platform.claude.com/docs/en/models/opus-5-6/overview

## Claude Opus 5.5

Anthropic announced Opus 5.5 on 2026-09-22. It is the preceding Opus release
and a useful comparison baseline for the 5.6 capability improvements.

Public reference:
https://claude.com/changelog/claude-opus-5-5

## Model availability boundary

Opus 5.6/5.5 and GPT Astra are proprietary hosted models, not Hugging Face
weight repositories that this project can download as its own checkpoints.
They are capability references and evaluation baselines only. Numi-Swart keeps
its configured Hugging Face provider and must use an actual compatible
open-weight multimodal repository before enabling a non-text modality.

Do not set model.repository to a Claude or Astra model name and do not report
these reference models as loaded Numi-Swart backends.

## Current implementation status

The Rust perception pipeline validates image, audio, video, screen, and
document inputs, keeps bounded temporal sessions, and forwards typed evidence
to Brain. Non-text modalities remain disabled by default.

The optional `perception-remote` feature now provides:

- **Images and screenshots:** Qwen3-VL-compatible inference for visible-text
  extraction, normalized text/object/UI regions, scene descriptions, and
  spatial relations.
- **Charts, tables, and diagrams:** structured extraction prompts that request
  axes, labels, values, nodes, and connections. Model output still needs
  evaluation against labelled examples; uncertain values must stay marked.
- **Video:** uniform sampling of caller-supplied timestamped frames (12 by
  default, configurable up to 96) and a visual event timeline. Frames are
  already decoded by the caller; no container decoder or live capture exists.
- **Audio:** Whisper-compatible speech transcription with segment timestamps.
  Non-speech acoustic-event classification is not implemented.
- **Documents:** UTF-8 plain text, Markdown, CSV, and HTML. PDF/DOCX binary
  extraction is not implemented in this stage.

The adapter uses remote endpoints by default; it does not bundle or locally
load Qwen3-VL or Whisper weights. Raw media is transmitted to the configured
endpoint when a caller invokes the perception pipeline. A separate local
multimodal model backend, privacy controls, and labelled benchmark datasets
remain future work.

The pipeline also derives geometric inside/contains, overlap, near/touching,
left/right, and above/below relations from backend-provided bounding boxes.
It never generates boxes or object labels by itself.
