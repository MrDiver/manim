//! The compositor: frames made of the layers a renderer renders. It
//! drives the renderer (render/) and decides everything above one
//! render (frames.rs):
//!
//! ```text
//! for each sub-frame (one, or the RenderSamples renders):
//!     for each view (one per active clip, lowest first):
//!         for each of its camera views:
//!             picture = the view's scene rendered from that camera, composited
//!         layers = the view rendered (its camera views showing the pictures)
//!         lit = lit-stage effects (Bloom, custom shaders) on layers.lit
//!         image = composite(tone_map(lit), layers.vector) over image
//!                 (blurred by depth of field when the camera's lens is open)
//!     accumulator += weight * image
//! frame = frame-stage effects on the accumulator
//! output = encode to sRGB, read back (output/)
//! ```
//!
//! Which sub-frames and views there are is decided by the caller (in
//! manimx, the timeline). The renderer is never told about frames,
//! sub-frames or effects; it renders one scene with one view's settings
//! at a time. The effects themselves are in effects/.

pub mod effects;
#[cfg(feature = "renderer")]
pub mod frames;
#[cfg(feature = "renderer")]
pub mod output;
#[cfg(feature = "renderer")]
pub mod pictures;

#[cfg(feature = "renderer")]
mod compositor;
#[cfg(feature = "renderer")]
pub use compositor::*;
