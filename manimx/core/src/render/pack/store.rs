//! What the renderer keeps of each scene: the scene in world space
//! (`FlatScene`, world/), brought up to date by the `Update`s it is sent,
//! and what changed since it was last packed (`Changes`).

use std::sync::Arc;

use crate::robjects::{Kind, RNode, Transform};
use crate::world::{Change, FlatScene, Place, Update};

/// What changed in a scene since it was last packed.
#[derive(Default)]
pub struct Changes {
    /// Everything: the scene was sent whole.
    pub all: bool,
    /// The leaves whose world matrix, alpha or value changed, or that
    /// were added.
    pub places: Vec<Place>,
}

#[derive(Default)]
pub struct SceneStore {
    pub flat: FlatScene,
    changes: Changes,
    revision: u64,
    /// Leaves that are meshes (else the 3D passes are skipped).
    meshes: usize,
    /// Leaves whose surface shader may read the time.
    time_shaders: usize,
    /// Some item place is empty (`Change::Remove`): painter's orders are
    /// counted over the others (`renumber`).
    gaps: bool,
}

impl SceneStore {
    /// Apply the changes of `update`, in order.
    pub fn apply(&mut self, update: Update) {
        let renumber = self.gaps
            || update
                .changes
                .iter()
                .any(|change| matches!(change, Change::Remove { .. }));
        for change in update.changes {
            match change {
                Change::Reset(flat) => {
                    (self.meshes, self.time_shaders) = (0, 0);
                    for item in &flat.items {
                        self.count(&item.node, 1);
                    }
                    self.flat = flat;
                    self.changes = Changes {
                        all: true,
                        places: Vec::new(),
                    };
                }
                Change::Append(added) => {
                    let (items, lights) = (self.flat.items.len(), self.flat.lights.len());
                    let scopes = self.flat.clips.len();
                    for item in &added.items {
                        self.count(&item.node, 1);
                    }
                    self.flat.items.extend(added.items);
                    self.flat.clips.extend(added.clips);
                    self.flat.lights.extend(added.lights);
                    let flat = &self.flat;
                    let places = (items..flat.items.len())
                        .map(Place::Item)
                        .chain((scopes..flat.clips.len()).flat_map(|scope| {
                            (0..flat.clips[scope].mask.len())
                                .map(move |index| Place::Mask(scope, index))
                        }))
                        .chain((lights..flat.lights.len()).map(Place::Light));
                    self.changes.places.extend(places);
                }
                Change::Set {
                    place,
                    node,
                    world,
                    alpha,
                } => {
                    let (old, new) = match place {
                        Place::Item(index) => {
                            let item = &mut self.flat.items[index];
                            item.world = world;
                            item.alpha = alpha;
                            (std::mem::replace(&mut item.node, node.clone()), node)
                        }
                        Place::Mask(scope, index) => {
                            let item = &mut self.flat.clips[scope].mask[index];
                            (item.world, item.alpha) = (world, alpha);
                            (std::mem::replace(&mut item.node, node.clone()), node)
                        }
                        Place::Light(index) => {
                            let light = &mut self.flat.lights[index];
                            (light.world, light.alpha) = (world, alpha);
                            (std::mem::replace(&mut light.node, node.clone()), node)
                        }
                    };
                    if matches!(place, Place::Item(_)) {
                        self.count(&old, -1);
                        self.count(&new, 1);
                    }
                    self.changes.places.push(place);
                }
                Change::Remove { places } => {
                    for place in places {
                        let item = match place {
                            Place::Item(index) => &mut self.flat.items[index],
                            Place::Mask(scope, index) => &mut self.flat.clips[scope].mask[index],
                            Place::Light(_) => continue, // never sent (world/)
                        };
                        let empty = nothing(item.node.uid);
                        let old = std::mem::replace(&mut item.node, empty);
                        if matches!(place, Place::Item(_)) {
                            self.count(&old, -1);
                        }
                        self.changes.places.push(place);
                    }
                }
            }
        }
        if renumber {
            self.renumber();
        }
        self.revision = update.revision;
    }

    /// Give every item its painter's order among the items that are not
    /// empty, as a scene resolved from scratch has them: the vector
    /// shader's depth bias grows with the order, so a gap would draw
    /// differently where shapes meet. The items whose order changes count
    /// as changed. One pass over the items, after a removal or while
    /// there are empty places.
    fn renumber(&mut self) {
        let mut order = 0;
        self.gaps = false;
        for (index, item) in self.flat.items.iter_mut().enumerate() {
            if is_empty(&item.node) {
                self.gaps = true;
                continue;
            }
            if item.order != order {
                item.order = order;
                self.changes.places.push(Place::Item(index));
            }
            order += 1;
        }
    }

    /// Count `node` in (`by` 1) or out (-1) of the meshes and time shaders.
    fn count(&mut self, node: &RNode, by: isize) {
        if matches!(node.kind, Kind::Shape3D(_) | Kind::Particles { .. }) {
            self.meshes = self.meshes.saturating_add_signed(by);
        }
        if uses_time(node) {
            self.time_shaders = self.time_shaders.saturating_add_signed(by);
        }
    }

    /// The revision of the last update applied.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Whether any leaf is a mesh.
    pub fn has_meshes(&self) -> bool {
        self.meshes > 0
    }

    /// Whether what the scene shows may change with the time alone (a
    /// surface shader may read `frame.time`).
    pub fn uses_time(&self) -> bool {
        self.time_shaders > 0
    }

    /// What changed since the last call.
    pub fn take_changes(&mut self) -> Changes {
        std::mem::take(&mut self.changes)
    }

    /// The uid of every drawn leaf.
    pub fn leaf_uids(&self) -> impl Iterator<Item = u64> + '_ {
        let masks = self.flat.clips.iter().flat_map(|scope| &scope.mask);
        self.flat
            .items
            .iter()
            .chain(masks)
            .map(|item| item.node.uid)
    }
}

/// What a removed place holds: an empty group, which no pass draws.
fn nothing(uid: u64) -> Arc<RNode> {
    Arc::new(RNode {
        uid,
        transform: Transform::IDENTITY,
        alpha: 0.0,
        kind: Kind::Group {
            children: Vec::new(),
        },
    })
}

/// Whether `node` is what a removed place holds (`nothing`): no leaf is
/// a group.
fn is_empty(node: &RNode) -> bool {
    matches!(node.kind, Kind::Group { .. })
}

/// Whether a leaf's surface shader may read the time.
fn uses_time(node: &RNode) -> bool {
    matches!(&node.kind, Kind::Shape3D(surface) | Kind::Particles { surface, .. } if surface.material.surface_shader.is_some())
}
