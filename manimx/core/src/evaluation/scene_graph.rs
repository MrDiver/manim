//! The scene graph: which nodes a scene has, how they nest, and which
//! signal slot feeds which field of each node. `SceneGraph::snapshot`
//! turns the values of a `FrameState` into the render object tree
//! (robjects/), what `Node.snapshot()` builds for one node in Python:
//!
//! - a root that is not present, and a node scaled to nothing, are left
//!   out with everything below them; a clipping group whose mask or
//!   content is left out shows nothing;
//! - opacities and widths are clamped as the scene side clamps them
//!   (`style.fill`, `style.stroke`, `Shape3D`, the lights).
//!
//! Values are built once per version of the slots they come from and
//! shared by every snapshot until a slot changes; a leaf whose slots all
//! keep their versions is the same render object. So a renderer sees the
//! same versions while nothing changes.
//!
//! The tree is persistent: the graph keeps the render object it built for
//! every node, groups included. A state from the evaluator says which
//! slots changed since the state before it (`FrameState::changed`); when
//! the graph built that one, only the nodes of the changed slots and the
//! groups above them are built again, and every other subtree is the same
//! object as in the last tree. A frame where nothing drawn changed gets
//! the same tree, and resolving it, which skips subtrees it has seen
//! (resolve/), sends no changes for it either. Any other state
//! (from another evaluator, after a skipped one, or made from values) is
//! built in full.
//!
//! Membership can change over time (a regroup, manimx/animation/nodes/
//! group.py): a node that moves between groups is a child of each group
//! it is ever in, and its `parent` slot (the uid of the group holding it
//! then) says in which one it is drawn. A node that never moves has no
//! such slot and is drawn in its one group, at no cost.

use std::collections::HashMap;
use std::f64::consts::FRAC_PI_2;
use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use glam::{DQuat, DVec3};

use crate::evaluation::evaluator::FrameState;
use crate::evaluation::value::Value;
use crate::python::robjects::{joint_values, wrap, PyMeshData, PySurfaceShader, PyTexture};
use crate::robjects::{
    Fill, Instances, Kind, Light, LightKind, Material, Mesh, Path, Points, RNode, Stroke, Surface,
    SurfaceShader, Texture, Transform,
};

/// The slots of a node's transform parts (`PositionMixin`,
/// `RotationMixin`, `ScalableMixin`); a missing part is the identity.
struct Placement {
    alpha: usize,
    position: Option<[usize; 3]>,
    rotation: Option<usize>,
    scale: Option<[usize; 3]>,
}

/// Slots of a `Shape2D` (with `fill`) or a `Curve3D` (without).
struct PathFields {
    points: usize,
    /// color, opacity.
    fill: Option<[usize; 2]>,
    /// The fill's image (a `Texture` or None), if the node has one.
    fill_image: Option<usize>,
    /// color, opacity, width, joint, cap.
    stroke: [usize; 5],
    cast_shadows: usize,
}

/// Slots of a `Shape3D`; `particles` for a `Particles` node.
struct MeshFields {
    mesh: usize,
    /// base_color, opacity, metallic, roughness, emissive,
    /// emissive_strength, normal_scale, occlusion_strength, the five
    /// textures and the surface shader (`MATERIAL_FIELDS`).
    material: Vec<usize>,
    cast_shadows: usize,
    /// positions, rotations, scales, colors.
    particles: Option<[usize; 4]>,
}

const MATERIAL_FIELDS: [&str; 14] = [
    "base_color",
    "opacity",
    "metallic",
    "roughness",
    "emissive",
    "emissive_strength",
    "normal_scale",
    "occlusion_strength",
    "base_color_texture",
    "metallic_roughness_texture",
    "normal_texture",
    "occlusion_texture",
    "emissive_texture",
    "surface_shader",
];

struct LightFields {
    kind: LightKind,
    color: usize,
    intensity: usize,
    size: usize,
    cast_shadows: usize,
    range: Option<usize>,
    /// inner, outer.
    cone: Option<[usize; 2]>,
}

enum NodeData {
    Group {
        children: Vec<usize>,
    },
    ClippingGroup {
        mask: usize,
        content: usize,
        one_sided: usize,
    },
    Path(PathFields),
    Mesh(MeshFields),
    Light(LightFields),
}

struct Node {
    uid: u64,
    /// The slot holding the uid of the group the node is in, for a node
    /// that moves between groups (None: it is in its one group).
    parent: Option<usize>,
    placement: Placement,
    data: NodeData,
    /// Every slot of the node: a leaf whose slots all keep their versions
    /// is the same render object.
    slots: Vec<usize>,
}

impl Node {
    /// A group's children, a clipping group's mask and content.
    fn children(&self) -> Vec<usize> {
        match &self.data {
            NodeData::Group { children } => children.clone(),
            NodeData::ClippingGroup { mask, content, .. } => vec![*mask, *content],
            _ => Vec::new(),
        }
    }
}

/// What was built for one node, with the slot versions it was built from.
#[derive(Default)]
struct Built {
    /// The node's render object in the last tree (None inside: not drawn).
    tree: Option<Option<Arc<RNode>>>,
    leaf: Option<(Vec<u64>, Arc<RNode>)>,
    points: Option<(u64, Arc<Points>)>,
    fill: Option<(Vec<u64>, Arc<Fill>)>,
    stroke: Option<([u64; 5], Arc<Stroke>)>,
    mesh: Option<(u64, Arc<Mesh>)>,
    material: Option<(Vec<u64>, Arc<Material>)>,
    instances: Option<([u64; 4], Arc<Instances>)>,
}

/// A node as Python describes it: `(kind, uid, slots by field name,
/// children)`.
type NodeDescription = (String, u64, HashMap<String, usize>, Vec<usize>);

/// Nodes and roots can be appended (`add_nodes`, a fragment of a running
/// scene); nothing is ever taken out.
#[pyclass(module = "manimx._core")]
pub struct SceneGraph {
    nodes: Vec<Node>,
    /// `(node, present slot)` of every root, in the order they were added;
    /// a root without a present slot is always shown.
    roots: Vec<(usize, Option<usize>)>,
    /// Each node's parents: every group it is ever in (none: a root).
    /// Ids, not references: the tree only points down.
    parents: Vec<Vec<usize>>,
    /// The nodes each slot feeds, and the roots whose presence it is.
    readers: HashMap<usize, Vec<Reader>>,
    cache: Mutex<Cache>,
}

/// What a slot feeds.
#[derive(Clone, Copy)]
enum Reader {
    Node(usize),
    /// Whether the roots are shown.
    Presence,
}

/// What the last build left for the next.
#[derive(Default)]
struct Cache {
    built: Vec<Built>,
    /// The state the last tree was built from (`FrameState::origin`).
    last: Option<(u64, u64)>,
    /// The last tree, with the uid it was given.
    root: Option<(u64, Arc<RNode>)>,
    /// Roots were added since the last tree: build the root list again.
    roots_added: bool,
    /// Groups that took in a child since the last tree: build them (and
    /// everything above them) again.
    adopted: Vec<usize>,
}

#[pymethods]
impl SceneGraph {
    /// `nodes[i]` is `(kind, uid, fields, children)`: the node's kind
    /// (`Node.render_kind`), its uid, its slots by field name, and the
    /// indices of its children (a `ClippingGroup` has two: mask, content).
    /// See `ScenePlan` in manimx/animation/plan.py.
    #[new]
    fn new(nodes: Vec<NodeDescription>, roots: Vec<(usize, Option<usize>)>) -> PyResult<Self> {
        let mut graph = SceneGraph {
            nodes: Vec::new(),
            roots: Vec::new(),
            parents: Vec::new(),
            readers: HashMap::new(),
            cache: Mutex::new(Cache::default()),
        };
        graph.add_nodes(nodes, roots)?;
        Ok(graph)
    }

    /// Append `nodes` (as for the constructor; a child index counts the
    /// nodes already in the graph first) and `roots`, shown after the
    /// roots already there. New nodes are built on the next snapshot; the
    /// others keep what they built.
    fn add_nodes(
        &mut self,
        nodes: Vec<NodeDescription>,
        roots: Vec<(usize, Option<usize>)>,
    ) -> PyResult<()> {
        let first = self.nodes.len();
        for (kind, uid, fields, children) in nodes {
            self.nodes.push(parse_node(&kind, uid, &fields, children)?);
            self.parents.push(Vec::new());
        }
        for index in first..self.nodes.len() {
            for child in self.nodes[index].children() {
                self.parents[child].push(index);
            }
            for &slot in &self.nodes[index].slots {
                self.readers
                    .entry(slot)
                    .or_default()
                    .push(Reader::Node(index));
            }
        }
        for &(_, present) in &roots {
            if let Some(slot) = present {
                self.readers.entry(slot).or_default().push(Reader::Presence);
            }
        }
        let cache = self.cache.get_mut().expect("not poisoned");
        cache.built.resize_with(self.nodes.len(), Built::default);
        cache.roots_added |= !roots.is_empty();
        self.roots.extend(roots);
        Ok(())
    }

    /// Put node `child` into the group `parent` as its child number
    /// `position` (a group that took in a node in a fragment). The group
    /// and everything above it are built again on the next snapshot.
    fn add_child(&mut self, parent: usize, child: usize, position: usize) -> PyResult<()> {
        if child >= self.nodes.len() {
            return Err(PyValueError::new_err(format!("no node {child}")));
        }
        match self.nodes.get_mut(parent).map(|node| &mut node.data) {
            Some(NodeData::Group { children }) if position <= children.len() => {
                children.insert(position, child);
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "node {parent} is not a group with room at {position}"
                )))
            }
        }
        if !self.parents[child].contains(&parent) {
            self.parents[child].push(parent);
        }
        self.cache
            .get_mut()
            .expect("not poisoned")
            .adopted
            .push(parent);
        Ok(())
    }

    /// Give node `index` the `parent` slot `slot` (a node that moved
    /// between groups for the first time in a fragment: until now it was
    /// in its one group). Every group it is in is built again on the next
    /// snapshot, the one it left without it.
    fn set_parent(&mut self, index: usize, slot: usize) -> PyResult<()> {
        let node = self
            .nodes
            .get_mut(index)
            .ok_or_else(|| PyValueError::new_err(format!("no node {index}")))?;
        if node.parent == Some(slot) {
            return Ok(());
        }
        node.parent = Some(slot);
        if let Err(at) = node.slots.binary_search(&slot) {
            node.slots.insert(at, slot);
            self.readers
                .entry(slot)
                .or_default()
                .push(Reader::Node(index));
        }
        self.cache
            .get_mut()
            .expect("not poisoned")
            .adopted
            .push(index);
        Ok(())
    }

    /// The render object tree for the values of `state`: an `RGroup` with
    /// uid `uid` holding the present roots.
    fn snapshot(&self, py: Python<'_>, state: &FrameState, uid: u64) -> PyResult<Py<PyAny>> {
        wrap(py, self.build(py, state, uid)?)
    }
}

impl SceneGraph {
    pub fn build(&self, py: Python<'_>, state: &FrameState, uid: u64) -> PyResult<Arc<RNode>> {
        let values = Values { state, py };
        let mut cache = self.cache.lock().expect("not poisoned");
        // Which nodes to build again (None: all), and whether the roots'
        // presence may have changed.
        let follows = matches!(
            (state.origin, cache.last),
            (Some((id, number)), Some((last_id, last_number))) if id == last_id && number == last_number + 1
        );
        let mut dirty = None;
        let mut presence = true;
        let adopted = std::mem::take(&mut cache.adopted);
        if let (true, Some(changed)) = (follows, &state.changed) {
            let mut marks = vec![false; self.nodes.len()];
            presence = false;
            let mut above = adopted;
            for slot in changed.iter() {
                for reader in self.readers.get(slot).into_iter().flatten() {
                    match *reader {
                        Reader::Presence => presence = true,
                        // The node and every group above it, in each
                        // group it is ever in (the one it left gets
                        // built again without it).
                        Reader::Node(node) => above.push(node),
                    }
                }
            }
            while let Some(node) = above.pop() {
                if !marks[node] {
                    marks[node] = true; // else so is everything above it
                    above.extend(&self.parents[node]);
                }
            }
            dirty = Some(marks);
        }
        cache.last = state.origin;
        let roots_added = std::mem::take(&mut cache.roots_added);
        let roots_changed = roots_added
            || match &dirty {
                None => true,
                Some(marks) => presence || self.roots.iter().any(|&(root, _)| marks[root]),
            };
        if let (false, Some((last_uid, tree))) = (roots_changed, &cache.root) {
            if *last_uid == uid {
                return Ok(tree.clone()); // nothing drawn changed
            }
        }
        let mut children = Vec::with_capacity(self.roots.len());
        for &(root, present) in &self.roots {
            if present.map_or(Ok(true), |slot| values.truthy(slot))? {
                if let Some(node) = self.node(root, &values, &mut cache.built, dirty.as_deref())? {
                    children.push(node);
                }
            }
        }
        let tree = Arc::new(RNode {
            uid,
            transform: Transform::IDENTITY,
            alpha: 1.0,
            kind: Kind::Group { children },
        });
        cache.root = Some((uid, tree.clone()));
        Ok(tree)
    }

    /// The render object of node `index`, None if it is not drawn: the
    /// last one unless it is `dirty` (None: everything is).
    fn node(
        &self,
        index: usize,
        values: &Values,
        built: &mut [Built],
        dirty: Option<&[bool]>,
    ) -> PyResult<Option<Arc<RNode>>> {
        if let (Some(dirty), Some(tree)) = (dirty, &built[index].tree) {
            if !dirty[index] {
                return Ok(tree.clone());
            }
        }
        let tree = self.build_node(index, values, built, dirty)?;
        built[index].tree = Some(tree.clone());
        Ok(tree)
    }

    fn build_node(
        &self,
        index: usize,
        values: &Values,
        built: &mut [Built],
        dirty: Option<&[bool]>,
    ) -> PyResult<Option<Arc<RNode>>> {
        let node = &self.nodes[index];
        let transform = transform(&node.placement, values)?;
        if transform.is_flat() {
            return Ok(None);
        }
        let alpha = values.scalar(node.placement.alpha)?;
        let kind = match &node.data {
            NodeData::Group { children } => {
                let mut nodes = Vec::with_capacity(children.len());
                for &child in children {
                    if let Some(slot) = self.nodes[child].parent {
                        if values.uid(slot)? != node.uid {
                            continue; // in another group now
                        }
                    }
                    if let Some(child) = self.node(child, values, built, dirty)? {
                        nodes.push(child);
                    }
                }
                Kind::Group { children: nodes }
            }
            NodeData::ClippingGroup {
                mask,
                content,
                one_sided,
            } => {
                let mask = self.node(*mask, values, built, dirty)?;
                let content = self.node(*content, values, built, dirty)?;
                if mask.is_none() || content.is_none() {
                    return Ok(None); // nothing to show through
                }
                Kind::ClippingGroup {
                    mask,
                    content,
                    one_sided: values.truthy(*one_sided)?,
                }
            }
            data => {
                let versions: Vec<u64> = node
                    .slots
                    .iter()
                    .map(|&slot| values.state.versions[slot])
                    .collect();
                if let Some((seen, leaf)) = &built[index].leaf {
                    if *seen == versions {
                        return Ok(Some(leaf.clone()));
                    }
                }
                let kind = leaf_kind(data, values, &mut built[index])?;
                let leaf = Arc::new(RNode {
                    uid: node.uid,
                    transform,
                    alpha,
                    kind,
                });
                built[index].leaf = Some((versions, leaf.clone()));
                return Ok(Some(leaf));
            }
        };
        Ok(Some(Arc::new(RNode {
            uid: node.uid,
            transform,
            alpha,
            kind,
        })))
    }
}

/// The node's `Transform` (`Node._transform()`).
fn transform(placement: &Placement, values: &Values) -> PyResult<Transform> {
    let axes = |slots: Option<[usize; 3]>, default: f64| -> PyResult<DVec3> {
        Ok(match slots {
            Some(slots) => DVec3::new(
                values.scalar(slots[0])?,
                values.scalar(slots[1])?,
                values.scalar(slots[2])?,
            ),
            None => DVec3::splat(default),
        })
    };
    Ok(Transform {
        position: axes(placement.position, 0.0)?,
        rotation: match placement.rotation {
            Some(slot) => values.quat(slot)?.normalize(),
            None => DQuat::IDENTITY,
        },
        scale: axes(placement.scale, 1.0)?,
    })
}

fn leaf_kind(data: &NodeData, values: &Values, built: &mut Built) -> PyResult<Kind> {
    Ok(match data {
        NodeData::Path(fields) => {
            let path = path(fields, values, built)?;
            match fields.fill {
                Some(slots) => Kind::Shape2D {
                    path,
                    fill: fill(slots, fields.fill_image, values, built)?,
                },
                None => Kind::Curve3D { path },
            }
        }
        NodeData::Mesh(fields) => {
            let surface = surface(fields, values, built)?;
            match fields.particles {
                Some(slots) => Kind::Particles {
                    surface,
                    instances: instances(slots, values, built)?,
                },
                None => Kind::Shape3D(surface),
            }
        }
        NodeData::Light(fields) => Kind::Light(light(fields, values)?),
        NodeData::Group { .. } | NodeData::ClippingGroup { .. } => unreachable!(),
    })
}

/// A value built once per version of its slots (`key`).
fn cached<K: PartialEq, T>(
    entry: &mut Option<(K, Arc<T>)>,
    key: K,
    build: impl FnOnce() -> PyResult<T>,
) -> PyResult<Arc<T>> {
    if let Some((seen, value)) = entry {
        if *seen == key {
            return Ok(value.clone());
        }
    }
    let value = Arc::new(build()?);
    *entry = Some((key, value.clone()));
    Ok(value)
}

fn path(fields: &PathFields, values: &Values, built: &mut Built) -> PyResult<Path> {
    let slot = fields.points;
    let points = cached(&mut built.points, values.version(slot), || {
        let Value::Array(array) = values.get(slot) else {
            return Err(PyTypeError::new_err("points must be a path"));
        };
        // Without points the array has no columns: a Shape2D's are 2D, a Curve3D's 3D.
        let dimension = match (array.data.is_empty(), fields.fill) {
            (false, _) => array.cols(),
            (true, Some(_)) => 2,
            (true, None) => 3,
        };
        Ok(Points::new(array.data.clone(), dimension))
    })?;
    let [color, opacity, width, joint, cap] = fields.stroke;
    let stroke = cached(
        &mut built.stroke,
        fields.stroke.map(|s| values.version(s)),
        || {
            Ok(Stroke::new(
                values.colors(color)?,
                unit(values.floats(opacity)?),
                values
                    .floats(width)?
                    .into_iter()
                    .map(|w| w.max(0.0))
                    .collect(),
                joint_values(values.object(joint)?.bind(values.py))?,
                values
                    .object(cap)?
                    .bind(values.py)
                    .getattr("value")?
                    .extract()?,
            ))
        },
    )?;
    Ok(Path {
        points,
        stroke,
        cast_shadows: values.truthy(fields.cast_shadows)?,
    })
}

fn fill(
    slots: [usize; 2],
    image: Option<usize>,
    values: &Values,
    built: &mut Built,
) -> PyResult<Arc<Fill>> {
    let mut key: Vec<u64> = slots.iter().map(|&s| values.version(s)).collect();
    key.extend(image.map(|s| values.version(s)));
    cached(&mut built.fill, key, || {
        Ok(Fill::with_image(
            values.colors(slots[0])?,
            unit(values.floats(slots[1])?),
            image
                .map(|slot| texture(slot, values))
                .transpose()?
                .flatten(),
        ))
    })
}

/// A `Texture` signal's value (None for None).
fn texture(slot: usize, values: &Values) -> PyResult<Option<Arc<Texture>>> {
    let object = values.object(slot)?;
    let object = object.bind(values.py);
    if object.is_none() {
        return Ok(None);
    }
    Ok(Some(object.cast::<PyTexture>()?.get().texture.clone()))
}

fn unit(values: Vec<f64>) -> Vec<f64> {
    values.into_iter().map(|v| v.clamp(0.0, 1.0)).collect()
}

fn surface(fields: &MeshFields, values: &Values, built: &mut Built) -> PyResult<Surface> {
    // A MeshData already is a shared value: keep it, version and all.
    let version = values.version(fields.mesh);
    let mesh = match &built.mesh {
        Some((seen, mesh)) if *seen == version => mesh.clone(),
        _ => {
            let object = values.object(fields.mesh)?;
            let mesh = object
                .bind(values.py)
                .cast::<PyMeshData>()?
                .get()
                .mesh
                .clone();
            built.mesh = Some((version, mesh.clone()));
            mesh
        }
    };
    let versions: Vec<u64> = fields.material.iter().map(|&s| values.version(s)).collect();
    let material = cached(&mut built.material, versions, || {
        material(&fields.material, values)
    })?;
    Ok(Surface {
        mesh,
        material,
        cast_shadows: values.truthy(fields.cast_shadows)?,
    })
}

/// The `PbrMaterial` of a Shape3D's material signals, clamped as
/// `Shape3D` clamps them.
fn material(slots: &[usize], values: &Values) -> PyResult<Material> {
    let unit = |slot: usize| -> PyResult<f64> { Ok(values.scalar(slot)?.clamp(0.0, 1.0)) };
    let texture = |slot: usize| texture(slot, values);
    let surface_shader = {
        let object = values.object(slots[13])?;
        let object = object.bind(values.py);
        if object.is_none() {
            None::<Arc<SurfaceShader>>
        } else {
            Some(object.cast::<PySurfaceShader>()?.get().shader.clone())
        }
    };
    Ok(Material {
        base_color: values.color(slots[0])?,
        opacity: unit(slots[1])?,
        metallic: unit(slots[2])?,
        roughness: unit(slots[3])?,
        emissive: values.color(slots[4])?,
        emissive_strength: values.scalar(slots[5])?.max(0.0),
        normal_scale: values.scalar(slots[6])?,
        occlusion_strength: unit(slots[7])?,
        textures: [
            texture(slots[8])?,
            texture(slots[9])?,
            texture(slots[10])?,
            texture(slots[11])?,
            texture(slots[12])?,
        ],
        surface_shader,
        ..Material::default()
    })
}

fn instances(slots: [usize; 4], values: &Values, built: &mut Built) -> PyResult<Arc<Instances>> {
    cached(
        &mut built.instances,
        slots.map(|s| values.version(s)),
        || {
            Ok(Instances::new(
                values.rows::<3>(slots[0])?,
                values.rows::<4>(slots[1])?,
                values.rows::<3>(slots[2])?,
                values.rows::<4>(slots[3])?,
            ))
        },
    )
}

/// A light, clamped as `Light._build_snapshot` clamped it: no negative
/// intensity or size, a range of 0 or less is none, and spot cone angles
/// kept valid (0 <= inner < outer <= pi / 2).
fn light(fields: &LightFields, values: &Values) -> PyResult<Light> {
    let range = match fields.range {
        Some(slot) => Some(values.scalar(slot)?).filter(|&range| range > 0.0),
        None => None,
    };
    let cone = match fields.cone {
        Some([inner, outer]) => {
            let outer = values.scalar(outer)?.clamp(1e-6, FRAC_PI_2);
            let inner = values.scalar(inner)?.max(0.0).min(outer * (1.0 - 1e-6));
            Some((inner, outer))
        }
        None => None,
    };
    Ok(Light {
        kind: fields.kind,
        color: values.color(fields.color)?,
        intensity: values.scalar(fields.intensity)?.max(0.0),
        size: values.scalar(fields.size)?.max(0.0),
        cast_shadows: values.truthy(fields.cast_shadows)?,
        range,
        cone,
    })
}

/// Reads the values of a `FrameState`.
struct Values<'a> {
    state: &'a FrameState,
    py: Python<'a>,
}

impl Values<'_> {
    fn get(&self, slot: usize) -> &Value {
        &self.state.values[slot]
    }

    fn version(&self, slot: usize) -> u64 {
        self.state.versions[slot]
    }

    /// The value as the Python signal holds it.
    fn object(&self, slot: usize) -> PyResult<Py<PyAny>> {
        self.state.kinds[slot].value_to_py(self.py, self.get(slot))
    }

    fn scalar(&self, slot: usize) -> PyResult<f64> {
        match self.get(slot) {
            Value::Scalar(value) => Ok(*value),
            _ => self.object(slot)?.extract(self.py),
        }
    }

    fn quat(&self, slot: usize) -> PyResult<DQuat> {
        self.get(slot).quat()
    }

    /// A uid (a `parent` slot: the uid of a group, 0 for none).
    fn uid(&self, slot: usize) -> PyResult<u64> {
        match self.get(slot) {
            Value::Scalar(value) => Ok(*value as u64),
            _ => self.object(slot)?.extract(self.py),
        }
    }

    /// Python truthiness (`bool(signal.value)`).
    fn truthy(&self, slot: usize) -> PyResult<bool> {
        match self.get(slot) {
            Value::Object(object) => object.bind(self.py).is_truthy(),
            Value::Scalar(value) => Ok(*value != 0.0),
            _ => Ok(true),
        }
    }

    /// All numbers of the value, row by row.
    fn floats(&self, slot: usize) -> PyResult<Vec<f64>> {
        Ok(match self.get(slot) {
            Value::Scalar(value) => vec![*value],
            Value::Tuple(values) => values.to_vec(),
            Value::Array(array) => array.data.clone(),
            _ => {
                let numpy = self.py.import("numpy")?;
                let array = numpy.call_method1("ravel", (self.object(slot)?,))?;
                numpy
                    .call_method1("ascontiguousarray", (array, "float64"))?
                    .call_method0("tolist")?
                    .extract()?
            }
        })
    }

    /// Rows of `N` numbers.
    fn rows<const N: usize>(&self, slot: usize) -> PyResult<Vec<[f64; N]>> {
        let floats = self.floats(slot)?;
        if !floats.len().is_multiple_of(N) {
            return Err(PyValueError::new_err(format!(
                "expected rows of {N} numbers"
            )));
        }
        Ok(floats
            .chunks_exact(N)
            .map(|row| row.try_into().unwrap())
            .collect())
    }

    /// A COLORS value: one sRGB color or a list of them.
    fn colors(&self, slot: usize) -> PyResult<Vec<[f64; 3]>> {
        self.rows::<3>(slot)
    }

    /// A COLOR value (3 or 4 channels): its sRGB color.
    fn color(&self, slot: usize) -> PyResult<[f64; 3]> {
        let channels = self.floats(slot)?;
        if channels.len() < 3 {
            return Err(PyValueError::new_err("a color needs 3 or 4 channels"));
        }
        Ok([channels[0], channels[1], channels[2]])
    }
}

fn parse_node(
    kind: &str,
    uid: u64,
    fields: &HashMap<String, usize>,
    children: Vec<usize>,
) -> PyResult<Node> {
    let field = |name: &str| {
        fields
            .get(name)
            .copied()
            .ok_or_else(|| PyValueError::new_err(format!("{kind} needs the field {name}")))
    };
    let optional = |name: &str| fields.get(name).copied();
    let axes = |name: &str| -> Option<[usize; 3]> {
        Some([
            optional(&format!("{name}.x"))?,
            optional(&format!("{name}.y"))?,
            optional(&format!("{name}.z"))?,
        ])
    };
    let placement = Placement {
        alpha: field("alpha")?,
        position: axes("position"),
        rotation: optional("rotation"),
        scale: axes("scale"),
    };
    let path = |fill: Option<[usize; 2]>| -> PyResult<NodeData> {
        Ok(NodeData::Path(PathFields {
            points: field("points")?,
            fill,
            fill_image: if fill.is_some() {
                optional("fill_image")
            } else {
                None
            },
            stroke: [
                field("stroke_color")?,
                field("stroke_opacity")?,
                field("stroke_width")?,
                field("stroke_joint")?,
                field("stroke_cap")?,
            ],
            cast_shadows: field("cast_shadows")?,
        }))
    };
    let mesh = |particles: bool| -> PyResult<NodeData> {
        let material = MATERIAL_FIELDS
            .iter()
            .map(|name| field(name))
            .collect::<PyResult<Vec<_>>>()?;
        let particles = if particles {
            Some([
                field("positions")?,
                field("rotations")?,
                field("scales")?,
                field("colors")?,
            ])
        } else {
            None
        };
        Ok(NodeData::Mesh(MeshFields {
            mesh: field("mesh")?,
            material,
            cast_shadows: field("cast_shadows")?,
            particles,
        }))
    };
    let light = |kind: LightKind| -> PyResult<NodeData> {
        let cone = match kind {
            LightKind::Spot => Some([field("inner_cone_angle")?, field("outer_cone_angle")?]),
            _ => None,
        };
        Ok(NodeData::Light(LightFields {
            kind,
            color: field("color")?,
            intensity: field("intensity")?,
            size: field("size")?,
            cast_shadows: field("cast_shadows")?,
            range: optional("range"),
            cone,
        }))
    };
    let data = match kind {
        "group" => NodeData::Group { children },
        "clipping_group" => NodeData::ClippingGroup {
            mask: children[0],
            content: children[1],
            one_sided: field("one_sided")?,
        },
        "shape2d" => path(Some([field("fill_color")?, field("fill_opacity")?]))?,
        "curve3d" => path(None)?,
        "shape3d" => mesh(false)?,
        "particles" => mesh(true)?,
        "directional_light" => light(LightKind::Directional)?,
        "point_light" => light(LightKind::Point)?,
        "spot_light" => light(LightKind::Spot)?,
        _ => return Err(PyValueError::new_err(format!("unknown node kind {kind:?}"))),
    };
    let mut slots: Vec<usize> = fields.values().copied().collect();
    slots.sort_unstable();
    Ok(Node {
        uid,
        parent: optional("parent"),
        placement,
        data,
        slots,
    })
}
