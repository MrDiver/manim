//! `manimx._core.Resolver`: resolve/ for renderers written in Python (the
//! Cycles backend, manimx/backends/cycles/). It turns a scene's render
//! object trees into the same changes the core's renderer is sent
//! (world/), as plain Python values:
//!
//! ```text
//! ("reset", scene)    the whole scene; whatever was there before is gone
//! ("append", scene)   leaves after everything else (new clip scopes after the others)
//! ("set", place, node, world, alpha)   a leaf changed in place
//! ("remove", [place, ...])             leaves taken out; their places stay empty
//!
//! scene  = (items, clips, lights)
//! items  = [(node, world, alpha, clip), ...]       in painter's order
//! clips  = [(one_sided, parent, mask items), ...]  -1: no clipping group
//! lights = [(node, world, alpha, clip), ...]
//! place  = ("item", index) | ("mask", scope, index) | ("light", index)
//! world  = the 16 numbers of the world matrix, column by column
//! ```
//!
//! `node` is the leaf's render object (`RShape3D`, `RDirectionalLight`,
//! ...); its transform is relative to its old parent and not needed.

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyTuple};

use glam::DMat4;

use crate::python::robjects::{node_of, wrap};
use crate::resolve::Resolvers;
use crate::wire::Encoder;
use crate::world::{Change, DrawItem, FlatScene, LightItem, Place};

#[pyclass(module = "manimx._core", name = "Resolver")]
#[derive(Default)]
pub struct PyResolver {
    resolvers: Resolvers,
    /// The stream `encode` writes.
    encoder: Encoder,
}

#[pymethods]
impl PyResolver {
    #[new]
    fn new() -> Self {
        PyResolver::default()
    }

    /// The changes that bring the scene under `root` (by its uid) to it:
    /// `(scene, revision, changes)`, the scene's first sync sending it
    /// whole. Equal revisions promise an equal scene.
    fn sync<'py>(
        &mut self,
        py: Python<'py>,
        root: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let update = self.resolvers.sync(&node_of(root)?)?;
        let changes = PyList::empty(py);
        for change in update.changes {
            let change = match change {
                Change::Reset(flat) => ("reset", scene(py, &flat)?).into_pyobject(py)?.into_any(),
                Change::Append(flat) => ("append", scene(py, &flat)?).into_pyobject(py)?.into_any(),
                Change::Set {
                    place,
                    node,
                    world,
                    alpha,
                } => (
                    "set",
                    place_tuple(py, place)?,
                    wrap(py, node)?,
                    matrix(&world),
                    alpha,
                )
                    .into_pyobject(py)?
                    .into_any(),
                Change::Remove { places } => {
                    let places = places
                        .into_iter()
                        .map(|place| place_tuple(py, place))
                        .collect::<PyResult<Vec<_>>>()?;
                    ("remove", places).into_pyobject(py)?.into_any()
                }
            };
            changes.append(change)?;
        }
        (update.scene, update.revision, changes).into_pyobject(py)
    }

    /// The changes `sync` would give, encoded for another process (the
    /// browser, wire/): one message of this resolver's stream, decoded
    /// in order by the matching `Decoder`. A resolver is either a stream
    /// of these or of `sync`s, never both: the encoder must see every
    /// change the decoder sees.
    fn encode<'py>(
        &mut self,
        py: Python<'py>,
        root: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let update = self.resolvers.sync(&node_of(root)?)?;
        Ok(PyBytes::new(py, &self.encoder.update(&update)))
    }

    /// Scenes not synced for a long while, dropped here: forget them too.
    fn sweep(&mut self) -> Vec<u64> {
        self.resolvers.sweep()
    }
}

fn matrix(world: &DMat4) -> [f64; 16] {
    world.to_cols_array()
}

fn item<'py>(py: Python<'py>, item: &DrawItem) -> PyResult<Bound<'py, PyTuple>> {
    (
        wrap(py, item.node.clone())?,
        matrix(&item.world),
        item.alpha,
        item.clip,
    )
        .into_pyobject(py)
}

fn light<'py>(py: Python<'py>, light: &LightItem) -> PyResult<Bound<'py, PyTuple>> {
    (
        wrap(py, light.node.clone())?,
        matrix(&light.world),
        light.alpha,
        light.clip,
    )
        .into_pyobject(py)
}

fn scene<'py>(py: Python<'py>, flat: &FlatScene) -> PyResult<Bound<'py, PyTuple>> {
    let items = flat
        .items
        .iter()
        .map(|it| item(py, it))
        .collect::<PyResult<Vec<_>>>()?;
    let clips = flat
        .clips
        .iter()
        .map(|scope| {
            let mask = scope
                .mask
                .iter()
                .map(|it| item(py, it))
                .collect::<PyResult<Vec<_>>>()?;
            (scope.one_sided, scope.parent, mask).into_pyobject(py)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let lights = flat
        .lights
        .iter()
        .map(|it| light(py, it))
        .collect::<PyResult<Vec<_>>>()?;
    (items, clips, lights).into_pyobject(py)
}

fn place_tuple<'py>(py: Python<'py>, place: Place) -> PyResult<Bound<'py, PyTuple>> {
    match place {
        Place::Item(index) => ("item", index).into_pyobject(py),
        Place::Mask(scope, index) => ("mask", scope, index).into_pyobject(py),
        Place::Light(index) => ("light", index).into_pyobject(py),
    }
}
