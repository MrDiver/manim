//! The effects of Composite: their settings here (from
//! manimx/renderer/effects.py; the wire carries them to the browser, so
//! they build without the renderer), their GPU work in the files beside
//! (the cargo feature `renderer`). Motion blur is not one: the caller
//! decides the sub-frames, and the compositor averages them.

#[cfg(feature = "renderer")]
pub mod bloom;
#[cfg(feature = "renderer")]
pub mod depth_of_field;
#[cfg(feature = "renderer")]
pub mod shader_effect;

/// The settings of `Bloom` (manimx/renderer/effects.py).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bloom {
    pub threshold: f32,
    pub knee: f32,
    pub intensity: f32,
    pub radius: f32,
    pub levels: u32,
}

/// The settings of `ShaderEffect` (manimx/renderer/effects.py).
#[derive(Debug, PartialEq)]
pub struct ShaderEffect {
    pub code: String,
    /// Whether it runs on the frame ("frame"), else on the lit layer ("lit").
    pub frame_stage: bool,
    pub values: Vec<f32>,
}


/// One effect of the chain, in order.
#[derive(Debug, PartialEq)]
pub enum Effect {
    Bloom(Bloom),
    Shader(ShaderEffect),
}
