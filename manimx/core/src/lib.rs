//! The native core of manimx, imported in Python as `manimx._core`.
//!
//! Stages, one folder each, and the interfaces between them: the render
//! object tree (`robjects`) and the scene in world space (`world`).
//!
//! ```text
//! evaluation/ ──snapshot──▶ robjects/ ──resolve/──▶ world/ (Updates) ──▶ render/
//! ```
//!
//! 1. `evaluation`: every signal of a scene set to its value at a time
//!    (the `Evaluator`, `FrameState`), and the render object tree of
//!    those values (`SceneGraph::snapshot`).
//! 2. `robjects`: the render object tree, plain values. In Python it is
//!    `manimx.robjects` (python/robjects.rs).
//! 3. `resolve`: trees turned into scenes in world space, sent as the
//!    changes since the last tree (`Resolver`).
//! 4. `world`: a scene in world space and its changes (`FlatScene`,
//!    `Update`): all a renderer is given besides its settings.
//! 5. `render`: the wgpu renderer, one scene seen with one view's
//!    settings rendered into layers (`Renderer`); it knows nothing of
//!    signals, trees, frames or Python.
//! 6. `composite`: frames made of the renderer's layers: views over each
//!    other, camera view pictures, motion blur, effects, output
//!    (`RenderPipeline`).
//!
//! `gpu` (the wgpu device and GPU helpers) and `error` are shared by the
//! renderer and the compositor. `python` holds the Python classes of
//! `robjects` and of the pipeline. CORE.md (in the folder above) explains
//! why the core exists; README.md here maps every module.
//!
//! The cargo feature `python` (on by default) holds `evaluation`,
//! `python` and the `#[pymodule]`, the only parts that use pyo3 or numpy.
//! Without it (`--no-default-features`) the crate is the renderer alone,
//! a plain Rust library that builds where there is no Python.

// Without `python` nothing in this crate calls the renderer yet (the
// browser front end will), so its items would all warn as unused.
#![cfg_attr(not(all(feature = "python", feature = "renderer")), allow(dead_code))]

#[cfg(feature = "python")]
use pyo3::prelude::*;

mod composite;
mod error;
#[cfg(feature = "python")]
mod evaluation;
#[cfg(feature = "renderer")]
mod gpu;
#[cfg(feature = "python")]
mod python;
mod render;
mod resolve;
mod robjects;
// Drawn only by the browser front end (web/); natively its shader check runs.
#[cfg(all(feature = "web", feature = "renderer", target_arch = "wasm32"))]
mod web;
#[cfg(feature = "renderer")]
#[cfg_attr(not(feature = "web"), allow(dead_code))]
pub(crate) mod webgl;
mod wire;
mod world;

#[cfg(feature = "python")]
#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("VERSION", env!("CARGO_PKG_VERSION"))?;
    module.add_class::<evaluation::evaluator::Evaluator>()?;
    module.add_class::<evaluation::evaluator::FrameState>()?;
    module.add_class::<evaluation::scene_graph::SceneGraph>()?;
    module.add_class::<python::world::PyResolver>()?;
    module.add_class::<python::quaternion::Quaternion>()?;
    module.add_function(wrap_pyfunction!(python::wire::encode_view, module)?)?;
    module.add_function(wrap_pyfunction!(python::wire::encode_effects, module)?)?;
    #[cfg(feature = "renderer")]
    {
        module.add_class::<python::render_pipeline::RenderPipeline>()?;
        module.add_function(wrap_pyfunction!(
            python::render_pipeline::shader_source,
            module
        )?)?;
        module.add_function(wrap_pyfunction!(
            python::render_pipeline::override_shader,
            module
        )?)?;
    }
    python::robjects::register(module)?;
    Ok(())
}
