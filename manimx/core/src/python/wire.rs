//! `manimx._core.encode_view` and `encode_effects`: what a renderer is
//! given besides the Updates (a view's settings, a project's effects) as
//! the bytes of wire/, and how both are read from Python: a
//! `RenderConfig` as `ViewSettings`, an effect tuple as an `Effect`.
//! `RenderPipeline` (render_pipeline.rs) reads them the same way.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};

use crate::composite::effects::{Bloom, Effect, ShaderEffect};
use crate::python::robjects::transform_from_py;
use crate::render::settings::{Camera, CameraView, ShadowMethod, ViewSettings};

/// A view as bytes (wire/view.rs): the picture's size and what the
/// renderer reads from the `RenderConfig` `config`, the message a
/// browser renderer is sent next to the encoded Updates
/// (`Resolver.encode`).
#[pyfunction]
pub fn encode_view<'py>(
    py: Python<'py>,
    config: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let size: (u32, u32) = (
        config.getattr("pixel_width")?.extract()?,
        config.getattr("pixel_height")?.extract()?,
    );
    let bytes = crate::wire::encode_view(size, &view_settings(config)?);
    Ok(PyBytes::new(py, &bytes))
}

/// A project's effects as bytes (wire/effects.rs): `tone_map` and
/// `effects` as `RenderPipeline` takes them, for a browser renderer to
/// be created with, so it draws what the port's pictures show.
#[pyfunction]
pub fn encode_effects<'py>(
    py: Python<'py>,
    tone_map: u32,
    effects: Vec<Bound<'py, PyTuple>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let effects = effects
        .iter()
        .map(parse_effect)
        .collect::<PyResult<Vec<_>>>()?;
    let bytes = crate::wire::encode_effects(tone_map, &effects);
    Ok(PyBytes::new(py, &bytes))
}

/// What the renderer reads from a `RenderConfig`.
pub fn view_settings(config: &Bound<'_, PyAny>) -> PyResult<ViewSettings> {
    let get = |name: &str| config.getattr(name);
    let camera_views = get("camera_views")?
        .try_iter()?
        .map(|view| {
            let view = view?;
            Ok(CameraView {
                uid: view.getattr("uid")?.extract()?,
                camera: camera(&view.getattr("camera")?)?,
                width: view.getattr("width")?.extract()?,
                height: view.getattr("height")?.extract()?,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let ambient: (f64, f64, f64) = get("ambient_rgb")?.extract()?;
    let method: String = get("shadow_method")?.getattr("value")?.extract()?;
    let jitter: (f64, f64) = get("jitter")?.extract()?;
    Ok(ViewSettings {
        camera: camera(&get("camera")?)?,
        camera_views,
        hide_camera_views: get("hide_camera_views")?.extract()?,
        view_aspect: get("view_aspect")?.extract()?,
        jitter: [jitter.0, jitter.1],
        time: get("time")?.extract()?,
        layer_depth_step: get("layer_depth_step")?.extract()?,
        exposure: get("exposure")?.extract()?,
        ambient_color: [ambient.0, ambient.1, ambient.2],
        ambient_intensity: get("ambient_intensity")?.extract()?,
        default_lights: get("default_lights")?.extract()?,
        shadows: get("shadows")?.extract()?,
        shadow_softness: get("shadow_softness")?.extract()?,
        shadow_samples: get("shadow_samples")?.extract()?,
        shadow_resolution: get("shadow_resolution")?.extract()?,
        shadow_method: match method.as_str() {
            "pcss" => ShadowMethod::Pcss,
            "pcf" => ShadowMethod::Pcf,
            _ => return Err(PyValueError::new_err(format!("unknown shadow method {method:?}"))),
        },
        shadow_share: get("shadow_share")?.extract()?,
        shadow_index: get("shadow_index")?.extract()?,
    })
}

/// A `Camera` (manimx/renderer/config.py).
fn camera(camera: &Bound<'_, PyAny>) -> PyResult<Camera> {
    let get = |name: &str| camera.getattr(name);
    Ok(Camera {
        transform: transform_from_py(Some(&get("transform")?))?,
        frame_height: get("frame_height")?.extract()?,
        field_of_view: get("field_of_view")?.extract()?,
        near: get("near")?.extract()?,
        far: get("far")?.extract()?,
        focus_distance: get("focus_distance")?.extract()?,
        aperture: get("aperture")?.extract()?,
    })
}

/// An effect as Python hands it over: `("bloom", ...)` or `("shader", ...)`.
pub fn parse_effect(effect: &Bound<'_, PyTuple>) -> PyResult<Effect> {
    let kind: String = effect.get_item(0)?.extract()?;
    match kind.as_str() {
        "bloom" => Ok(Effect::Bloom(Bloom {
            threshold: effect.get_item(1)?.extract()?,
            knee: effect.get_item(2)?.extract()?,
            intensity: effect.get_item(3)?.extract()?,
            radius: effect.get_item(4)?.extract()?,
            levels: effect.get_item(5)?.extract()?,
        })),
        "shader" => Ok(Effect::Shader(ShaderEffect {
            code: effect.get_item(1)?.extract()?,
            frame_stage: effect.get_item(2)?.extract::<String>()? == "frame",
            values: effect.get_item(3)?.extract()?,
        })),
        _ => Err(PyValueError::new_err(format!("unknown effect {kind:?}"))),
    }
}
