//! The wgpu renderer: scenes in world space (their `Update`s, world/)
//! and the settings of a view in, the view's layers out (`Renderer`,
//! renderer.rs): the lit layer (HDR), the vector layer and their depths.
//! It knows nothing of signals, trees, frames or Python; what becomes of
//! the layers (effects, views over each other, motion blur, output) is
//! the compositor's (composite/), which drives it.
//!
//! Pack (pack/) keeps what it needs of each scene and turns it into GPU
//! records; Draw (draw/) is given only the result, a `Packet` and its
//! `Uploads` (packet/), and keeps only GPU buffers, pipelines and
//! textures. The device and the GPU helpers it shares with the
//! compositor are in gpu/ (next to this folder).

#[cfg(feature = "renderer")]
pub mod draw;
#[cfg(feature = "renderer")]
pub mod pack;
#[cfg(feature = "renderer")]
pub mod packet;
#[cfg(feature = "renderer")]
pub mod renderer;
/// A view's settings: plain values, also carried by the wire (wire/view.rs),
/// so they build without the renderer.
pub mod settings;
