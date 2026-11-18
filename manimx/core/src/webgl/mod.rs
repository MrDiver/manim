//! Checks of the draw stage under WebGL2, the browsers without WebGPU
//! (Chrome and Chromium on Linux without Vulkan). There is one draw stage
//! (render/draw/); on a WebGL2 device it adapts to what the device lacks
//! (`Caps`: records in textures, one sample per pixel, targets that blend
//! alike) and draws with the shaders of shaders/webgl/.
//!
//! - shader_check.rs: every WebGL2 shader and every compositing shader
//!   written as GLSL ES 3.00 with WebGL2's capabilities.
//! - reference.rs: the browser renderer's recorded streams drawn natively
//!   on OpenGL and compared with the native pictures.

mod reference;
mod shader_check;
