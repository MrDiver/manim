//! The WebGL2 renderer: the scenes the port sends, drawn in a browser that
//! has no WebGPU (Chrome and Chromium on Linux without Vulkan). It makes
//! the same layers as the native renderer (`LayerRenderer`), so the
//! compositing (effects, tone map, views) is the native one.
//!
//! Used directly from the native renderer: the Packer, the render targets
//! (one sample), the compositor, and every shader that runs under WebGL2.
//! Written for WebGL2, which has no storage buffers and reads no single
//! samples of a multisampled texture: the records in textures, the vector
//! and mesh geometry, the lighting and shadow passes, the drawer
//! (shaders/webgl/).

mod shader_check;
