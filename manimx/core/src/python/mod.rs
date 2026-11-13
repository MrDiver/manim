//! The Python classes of the core that are not part of evaluation: the
//! render objects (`manimx.robjects`, robjects.rs), their rotations
//! (quaternion.rs), the resolver for renderers written in Python
//! (world.rs), a view's settings and a project's effects as bytes
//! (wire.rs), the core's errors as exceptions (errors.rs) and, with the
//! cargo feature `renderer`, the pipeline (render_pipeline.rs).

mod errors;
pub mod quaternion;
#[cfg(feature = "renderer")]
pub mod render_pipeline;
pub mod robjects;
pub mod wire;
pub mod world;
