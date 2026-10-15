//! The renderer: scenes in world space (their `Update`s, world/) and
//! their settings in, frames out, through the stages Pack, Draw,
//! Composite and Output that `RenderPipeline` (pipeline.rs) runs. It
//! knows nothing of signals, trees or Python. core/README.md describes
//! the architecture.
//!
//! Pack (pack/) keeps what it needs of each scene and turns it into GPU
//! records; Draw (draw/) is given only the result, a `Packet` and its
//! `Uploads` (packet/), and keeps only GPU buffers, pipelines and
//! textures.

pub mod composite;
pub mod draw;
pub mod error;
pub mod gpu;
pub mod output;
pub mod pack;
pub mod packet;
pub mod pipeline;
pub mod settings;
