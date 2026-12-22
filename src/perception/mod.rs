//! Multimodal input normalization and perception contracts.
//!
//! Perception backends receive already-captured media. This module does not
//! access cameras, microphones, filesystems, or networks by itself.

mod input;
mod observation;
mod pipeline;
mod session;
mod spatial;

#[cfg(feature = "perception-remote")]
mod remote;

pub mod brain_adapter;
pub mod config;

pub use config::{PerceptionConfig, PerceptionLimits};
pub use input::{
    AudioInput, DocumentInput, ImageInput, Input, MediaPayload, ScreenInput, VideoFrame,
    VideoInput,
};
pub use observation::{
    BoundingBox, Modality, Observation, ObservationKind, PerceptionResult, SpatialRelation,
    SpatialRelationKind, TemporalEvent,
};
pub use pipeline::{PerceptionBackend, PerceptionError, PerceptionPipeline};
pub use session::{PerceptionSession, PerceptionSessionEntry, PerceptionSessionError};

#[cfg(feature = "perception-remote")]
pub use remote::{RemotePerceptionBackend, RemotePerceptionConfig};
