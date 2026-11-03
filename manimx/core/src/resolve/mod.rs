//! Resolve: render object trees turned into scenes in world space, sent
//! as changes (`Update`s, world/).
//!
//! ```text
//! render object tree ──Resolver::sync──▶ Update ──▶ a backend
//! ```
//!
//! A tree says where each node is relative to its parent; a backend wants
//! every leaf in world space and only what changed. A `Resolver` keeps a
//! mirror of the last tree of one scene and compares each new tree with
//! it, node by node in tree order. A subtree that is the same object as
//! last time (`Arc::ptr_eq`; the evaluator reuses every leaf whose
//! signals kept their versions) under an unchanged parent is skipped
//! whole. Otherwise:
//!
//! - same structure (the same uids, kinds and children, nothing newly
//!   scaled to nothing or back): the transforms and alphas are carried
//!   down, and each leaf whose world matrix, alpha or value changed is
//!   sent in its place (`Change::Set`);
//! - nodes added at the end of the root (a scene's newest nodes come
//!   last): they are resolved on their own and sent to go after
//!   everything else (`Change::Append`); nothing before them moves;
//! - children taken out of a group (paired by uid, in order): their
//!   leaves' places are emptied (`Change::Remove`); nothing else moves;
//! - any other new structure under a node (a regroup, a node put in the
//!   middle, a node scaled to nothing or back): the node is resolved
//!   again into the places its subtree holds (empty ones included) and
//!   its leaves are `Set` there in painter's order, the places left over
//!   emptied. When they do not fit (more leaves, other lights, a clip
//!   scope or a mask involved), the node above tries, up to the root;
//!   past it the tree is resolved again from scratch and sent whole
//!   (`Change::Reset`). So is it, deferred, once empty places or dead
//!   mirror entries outnumber the live ones (`COMPACT_AT` at least).
//!
//! The rules of resolving: a node scaled to nothing is skipped with
//! everything below it; a clipping group whose mask or content is
//! missing or scaled to nothing shows nothing; alphas multiply down the
//! tree; a light inside a clipping group's content belongs to that clip
//! scope, one inside a mask lights nothing.
//!
//! Every change gives the scene a new revision, from one counter for all
//! scenes: equal revisions promise an equal scene, which is how a frame
//! that shows the same as the one before is recognized without comparing
//! trees.
//!
//! This module knows the render objects and the world, and nothing of
//! how scenes are made or drawn.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use glam::DMat4;

use crate::robjects::{Kind, RNode};
use crate::world::{Change, ClipScope, DrawItem, FlatScene, LightItem, Place, Update, NO_CLIP};

static NEXT_REVISION: AtomicU64 = AtomicU64::new(1);

/// Syncs after which a scene not synced since is dropped (`Resolvers`).
const MAX_AGE: u64 = 1024;

/// A tree no backend can show: a mesh in a mask, a clipping group in a
/// mask.
#[derive(Debug)]
pub struct Unsupported(pub String);

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unsupported {}

pub type Result<T> = std::result::Result<T, Unsupported>;

/// How many items, clip scopes and lights a scene has.
#[derive(Clone, Copy, Default)]
struct Sizes {
    items: usize,
    clips: usize,
    lights: usize,
}

/// One node of the tree as the resolver last saw it.
struct Mirror {
    source: Arc<RNode>,
    /// Scaled to nothing: skipped, with nothing below it mirrored.
    flat: bool,
    world: DMat4,
    alpha: f64,
    /// Where it is in the scene; None when it is not drawn: a group, a
    /// light inside a mask, a node scaled to nothing, or anything below
    /// one.
    place: Option<Place>,
    /// A group's children, or a clipping group's mask and content (empty
    /// when it shows nothing), as indices into `Resolver::mirror`.
    children: Vec<usize>,
    /// The item and light places of its subtree, `start..end`: those of
    /// its leaves and the empty ones its children left (`Change::Remove`).
    items: (usize, usize),
    lights: (usize, usize),
    /// The clip scope it is in.
    clip: i32,
    /// Inside a mask, or holding a clip scope: never filled again in place.
    fixed: bool,
}

/// The leaves resolved by one walk, to go after `base`.
struct Resolved {
    flat: FlatScene,
    base: Sizes,
}

impl Resolved {
    fn new(base: Sizes) -> Resolved {
        Resolved {
            flat: FlatScene::default(),
            base,
        }
    }

    fn sizes(&self) -> Sizes {
        Sizes {
            items: self.base.items + self.flat.items.len(),
            clips: self.base.clips + self.flat.clips.len(),
            lights: self.base.lights + self.flat.lights.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.flat.items.is_empty() && self.flat.clips.is_empty() && self.flat.lights.is_empty()
    }
}

/// One scene's resolver (see the module docs).
#[derive(Default)]
pub struct Resolver {
    /// The tree in depth-first order; the root first. Empty before the
    /// first sync.
    mirror: Vec<Mirror>,
    sizes: Sizes,
    /// Which item places are empty (removed), and how many.
    empty: Vec<bool>,
    empties: usize,
    /// Mirror entries no longer in the tree (replaced by a refill).
    garbage: usize,
    changes: Vec<Change>,
    revision: u64,
}

/// Empty places or dead mirror entries tolerated before the scene is
/// resolved again from scratch (`compact`), at least.
const COMPACT_AT: usize = 1024;

impl Resolver {
    /// The changes that bring the scene to the tree under `root`. The
    /// first sync sends the whole scene.
    pub fn sync(&mut self, root: &Arc<RNode>) -> Result<Update> {
        let in_place = !self.mirror.is_empty()
            && (self.update(0, root, &DMat4::IDENTITY, 1.0, false)?
                || self.refill(0, root, &DMat4::IDENTITY, 1.0)?);
        if !in_place || self.wasteful() {
            self.rebuild(root)?;
        }
        if !self.changes.is_empty() {
            self.revision = NEXT_REVISION.fetch_add(1, Ordering::Relaxed);
        }
        Ok(Update {
            scene: root.uid,
            revision: self.revision,
            changes: std::mem::take(&mut self.changes),
        })
    }

    /// Whether removals left so many empty places or dead mirror entries
    /// that the scene is better resolved again from scratch (the deferred
    /// compaction: a `Reset` without them).
    fn wasteful(&self) -> bool {
        let live_items = self.sizes.items - self.empties;
        self.empties > COMPACT_AT.max(live_items)
            || self.garbage > COMPACT_AT.max(self.mirror.len() - self.garbage)
    }

    /// Resolve the tree under `root` from scratch.
    fn rebuild(&mut self, root: &Arc<RNode>) -> Result<()> {
        self.mirror.clear();
        let mut resolved = Resolved::new(Sizes::default());
        self.walk(root, &DMat4::IDENTITY, NO_CLIP, None, 1.0, &mut resolved)?;
        self.sizes = resolved.sizes();
        self.empty = vec![false; self.sizes.items];
        (self.empties, self.garbage) = (0, 0);
        self.changes.clear(); // the whole scene replaces whatever was found before
        self.changes.push(Change::Reset(resolved.flat));
        Ok(())
    }

    /// Resolve `children`, new at the end of the root (mirror `root`),
    /// to go after everything else: nothing before them moves.
    fn append(
        &mut self,
        root: usize,
        children: &[Arc<RNode>],
        world: &DMat4,
        alpha: f64,
    ) -> Result<()> {
        let mut resolved = Resolved::new(self.sizes);
        for child in children {
            let added = self.walk(child, world, NO_CLIP, None, alpha, &mut resolved)?;
            self.mirror[root].children.push(added);
        }
        self.sizes = resolved.sizes();
        self.empty.resize(self.sizes.items, false);
        let mirror = &mut self.mirror[root];
        mirror.items.1 = self.sizes.items;
        mirror.lights.1 = self.sizes.lights;
        mirror.fixed |= !resolved.flat.clips.is_empty();
        if !resolved.is_empty() {
            self.changes.push(Change::Append(resolved.flat));
        }
        Ok(())
    }

    /// Mirror `node` and resolve what it shows into `resolved`; returns
    /// its mirror index.
    fn walk(
        &mut self,
        node: &Arc<RNode>,
        parent_world: &DMat4,
        clip: i32,
        mask_of: Option<usize>,
        parent_alpha: f64,
        resolved: &mut Resolved,
    ) -> Result<usize> {
        let index = self.mirror.len();
        let flat = node.transform.is_flat();
        let world = *parent_world * node.transform.matrix();
        let alpha = (parent_alpha * node.alpha).max(0.0);
        let start = resolved.sizes();
        self.mirror.push(Mirror {
            source: node.clone(),
            flat,
            world,
            alpha,
            place: None,
            children: Vec::new(),
            items: (start.items, start.items),
            lights: (start.lights, start.lights),
            clip,
            fixed: mask_of.is_some(),
        });
        if flat {
            return Ok(index);
        }
        let place = self.walk_kind(node, &world, clip, mask_of, alpha, index, resolved)?;
        let end = resolved.sizes();
        let mirror = &mut self.mirror[index];
        mirror.place = place;
        mirror.items.1 = end.items;
        mirror.lights.1 = end.lights;
        mirror.fixed |= end.clips > start.clips;
        Ok(index)
    }

    /// `walk` of a node not scaled to nothing (mirror `index`): its place.
    #[allow(clippy::too_many_arguments)]
    fn walk_kind(
        &mut self,
        node: &Arc<RNode>,
        world: &DMat4,
        clip: i32,
        mask_of: Option<usize>,
        alpha: f64,
        index: usize,
        resolved: &mut Resolved,
    ) -> Result<Option<Place>> {
        let world = *world;
        let place = match &node.kind {
            Kind::Light(_) if mask_of.is_some() => None,
            Kind::Light(_) => {
                let place = Place::Light(resolved.sizes().lights);
                resolved.flat.lights.push(LightItem {
                    node: node.clone(),
                    world,
                    clip,
                    alpha,
                });
                Some(place)
            }
            Kind::Shape3D(_) | Kind::Particles { .. } if mask_of.is_some() => {
                return Err(Unsupported("3D meshes cannot be part of a mask".into()));
            }
            Kind::Shape2D { .. }
            | Kind::Curve3D { .. }
            | Kind::Shape3D(_)
            | Kind::Particles { .. } => {
                let (target, place) = match mask_of {
                    None => {
                        let order = resolved.sizes().items;
                        (&mut resolved.flat.items, Place::Item(order))
                    }
                    Some(scope) => {
                        // Only new scopes get masks: an appended walk never
                        // reaches into the scopes before it.
                        let mask = &mut resolved.flat.clips[scope - resolved.base.clips].mask;
                        let order = mask.len();
                        (mask, Place::Mask(scope, order))
                    }
                };
                let order = match place {
                    Place::Item(order) | Place::Mask(_, order) | Place::Light(order) => order,
                };
                target.push(DrawItem {
                    node: node.clone(),
                    world,
                    order,
                    clip,
                    alpha,
                });
                Some(place)
            }
            Kind::Group { children } => {
                let mut indices = Vec::with_capacity(children.len());
                for child in children {
                    indices.push(self.walk(child, &world, clip, mask_of, alpha, resolved)?);
                }
                self.mirror[index].children = indices;
                None
            }
            Kind::ClippingGroup {
                mask,
                content,
                one_sided,
            } => {
                if mask_of.is_some() {
                    return Err(Unsupported(
                        "a clipping group inside a mask is not supported".into(),
                    ));
                }
                if let (Some(mask), Some(content)) = (mask, content) {
                    if !mask.transform.is_flat() && !content.transform.is_flat() {
                        let scope = resolved.sizes().clips;
                        resolved.flat.clips.push(ClipScope {
                            one_sided: *one_sided,
                            parent: clip,
                            mask: Vec::new(),
                        });
                        let mask = self.walk(mask, &world, clip, Some(scope), alpha, resolved)?;
                        let content =
                            self.walk(content, &world, scope as i32, None, alpha, resolved)?;
                        self.mirror[index].children = vec![mask, content];
                    }
                }
                None // nothing to show through
            }
        };
        Ok(place)
    }

    /// Carry `node` into mirror `index` in place, when its structure is
    /// the same; false when it is not (the scene must be resolved again).
    fn update(
        &mut self,
        index: usize,
        node: &Arc<RNode>,
        parent_world: &DMat4,
        parent_alpha: f64,
        parent_changed: bool,
    ) -> Result<bool> {
        let mirror = &self.mirror[index];
        if !parent_changed && Arc::ptr_eq(&mirror.source, node) {
            return Ok(true);
        }
        let old = mirror.source.clone();
        if node.uid != old.uid
            || std::mem::discriminant(&node.kind) != std::mem::discriminant(&old.kind)
            || node.transform.is_flat() != mirror.flat
        {
            return Ok(false);
        }
        if mirror.flat {
            self.mirror[index].source = node.clone();
            return Ok(true); // still nothing shows
        }
        let world = *parent_world * node.transform.matrix();
        let alpha = (parent_alpha * node.alpha).max(0.0);
        let changed = parent_changed || world != mirror.world || alpha != mirror.alpha;
        let place = mirror.place;
        match (&node.kind, &old.kind) {
            (Kind::Group { children }, Kind::Group { .. }) => {
                // Taken out while the children are updated (a scene's root
                // may hold many thousands: not copied every frame).
                let indices = std::mem::take(&mut self.mirror[index].children);
                let kept = self.update_children(index, children, &indices, &world, alpha, changed);
                match kept {
                    Ok(Some((kept, count))) => {
                        self.mirror[index].children = kept;
                        if count < children.len() {
                            self.append(index, &children[count..], &world, alpha)?;
                        }
                    }
                    Ok(None) => {
                        self.mirror[index].children = indices;
                        return Ok(false);
                    }
                    Err(error) => {
                        self.mirror[index].children = indices;
                        return Err(error);
                    }
                }
            }
            (
                Kind::ClippingGroup {
                    mask,
                    content,
                    one_sided,
                },
                Kind::ClippingGroup {
                    mask: mask_before,
                    content: content_before,
                    one_sided: one_sided_before,
                },
            ) => {
                if one_sided != one_sided_before
                    || mask.is_some() != mask_before.is_some()
                    || content.is_some() != content_before.is_some()
                {
                    return Ok(false);
                }
                let shown = match (mask, content) {
                    (Some(mask), Some(content)) => (!mask.transform.is_flat()
                        && !content.transform.is_flat())
                    .then_some((mask, content)),
                    _ => None,
                };
                let indices = self.mirror[index].children.clone();
                match (shown, indices.as_slice()) {
                    (Some((mask, content)), &[mask_index, content_index]) => {
                        if !self.update(mask_index, mask, &world, alpha, changed)?
                            || !self.update(content_index, content, &world, alpha, changed)?
                        {
                            return Ok(false);
                        }
                    }
                    (None, []) => {}       // still nothing shows through
                    _ => return Ok(false), // something newly shows through, or stopped
                }
            }
            // A leaf: a new object with equal values (equal fingerprints)
            // changes nothing.
            _ if changed || !Arc::ptr_eq(&old, node) && fingerprint(&old) != fingerprint(node) => {
                if let Some(place) = place {
                    self.changes.push(Change::Set {
                        place,
                        node: node.clone(),
                        world,
                        alpha,
                    });
                }
            }
            _ => {}
        }
        let mirror = &mut self.mirror[index];
        mirror.source = node.clone();
        mirror.world = world;
        mirror.alpha = alpha;
        Ok(true)
    }
}

impl Resolver {
    /// Carry a group's new `children` into its mirror (`index`, whose
    /// children were `indices`). Children are paired by uid in order: an
    /// old child missing from the new list was taken out (its leaves are
    /// removed, `Change::Remove`); new children after the last paired one
    /// are appended, at the root only. A paired child of another
    /// structure is filled again in its places (`refill`). Returns the
    /// mirror indices kept and how many of `children` they are, or None
    /// when the group must be filled again as a whole.
    fn update_children(
        &mut self,
        index: usize,
        children: &[Arc<RNode>],
        indices: &[usize],
        world: &DMat4,
        alpha: f64,
        changed: bool,
    ) -> Result<Option<(Vec<usize>, usize)>> {
        let mut kept = Vec::with_capacity(children.len());
        let mut dropped = Vec::new();
        let mut next = 0;
        for &child_index in indices {
            match children.get(next) {
                Some(child) if child.uid == self.mirror[child_index].source.uid => {
                    if !self.update(child_index, child, world, alpha, changed)?
                        && !self.refill(child_index, child, world, alpha)?
                    {
                        return Ok(None);
                    }
                    kept.push(child_index);
                    next += 1;
                }
                _ => dropped.push(child_index),
            }
        }
        // Nodes put in the middle need places between others: the group
        // (or one above it) is filled again; only the root appends.
        if next < children.len() && index != 0 {
            return Ok(None);
        }
        for child_index in dropped {
            if !self.remove(child_index) {
                return Ok(None);
            }
        }
        Ok(Some((kept, next)))
    }

    /// Take the subtree of mirror `index` out of the scene: its items'
    /// places are emptied. False when it holds a clip scope or a light
    /// (those are never removed in place).
    fn remove(&mut self, index: usize) -> bool {
        let mirror = &self.mirror[index];
        if mirror.fixed || mirror.lights.0 != mirror.lights.1 {
            return false;
        }
        let (start, end) = mirror.items;
        self.empty_places(start, end);
        self.garbage += self.subtree_size(index);
        true
    }

    /// Empty the item places `start..end` not empty yet.
    fn empty_places(&mut self, start: usize, end: usize) {
        let places: Vec<Place> = (start..end)
            .filter(|&place| !self.empty[place])
            .map(Place::Item)
            .collect();
        for place in &places {
            let Place::Item(index) = *place else {
                unreachable!()
            };
            self.empty[index] = true;
        }
        self.empties += places.len();
        if !places.is_empty() {
            self.changes.push(Change::Remove { places });
        }
    }

    /// How many mirror entries the subtree of `index` has.
    fn subtree_size(&self, index: usize) -> usize {
        1 + self.mirror[index]
            .children
            .iter()
            .map(|&child| self.subtree_size(child))
            .sum::<usize>()
    }

    /// Resolve `node` again into the places of mirror `index` (a subtree
    /// whose structure changed: a regroup, a removal below it): its
    /// leaves are `Set` in painter's order into those places, the rest
    /// emptied. Every other leaf keeps its place, so the frame equals a
    /// scene resolved from scratch. False when it does not fit: more
    /// leaves than places, other lights, a clip scope or a mask; the
    /// caller then tries the group above.
    fn refill(
        &mut self,
        index: usize,
        node: &Arc<RNode>,
        parent_world: &DMat4,
        parent_alpha: f64,
    ) -> Result<bool> {
        let mirror = &self.mirror[index];
        if mirror.fixed {
            return Ok(false);
        }
        let (items, lights, clip) = (mirror.items, mirror.lights, mirror.clip);
        let mark = self.mirror.len();
        let mut resolved = Resolved::new(Sizes {
            items: items.0,
            clips: self.sizes.clips,
            lights: lights.0,
        });
        let new = self.walk(node, parent_world, clip, None, parent_alpha, &mut resolved);
        let fits = match new {
            Ok(_) => {
                resolved.flat.clips.is_empty()
                    && resolved.flat.items.len() <= items.1 - items.0
                    && resolved.flat.lights.len() == lights.1 - lights.0
            }
            Err(_) => false,
        };
        if !fits {
            self.mirror.truncate(mark);
            return Ok(false);
        }
        let new = new?;
        self.garbage += self.subtree_size(index);
        let filled = items.0 + resolved.flat.items.len();
        for item in resolved.flat.items {
            let place = item.order;
            if self.empty[place] {
                self.empty[place] = false;
                self.empties -= 1;
            }
            self.changes.push(Change::Set {
                place: Place::Item(place),
                node: item.node,
                world: item.world,
                alpha: item.alpha,
            });
        }
        for (offset, light) in resolved.flat.lights.into_iter().enumerate() {
            self.changes.push(Change::Set {
                place: Place::Light(lights.0 + offset),
                node: light.node,
                world: light.world,
                alpha: light.alpha,
            });
        }
        self.empty_places(filled, items.1);
        // The new entry takes the old one's index (its parent points
        // there); the old one is garbage now.
        self.mirror.swap(index, new);
        let mirror = &mut self.mirror[index];
        (mirror.items, mirror.lights) = (items, lights);
        Ok(true)
    }
}

/// A leaf's values as `RNode::fingerprint` keys them.
fn fingerprint(node: &RNode) -> Vec<u64> {
    let mut key = Vec::new();
    node.fingerprint(&mut key);
    key
}

/// The resolvers of every scene shown, by the uid of the scene's root.
#[derive(Default)]
pub struct Resolvers {
    /// Each scene's resolver and the sync in which it was last synced.
    scenes: HashMap<u64, (Resolver, u64)>,
    syncs: u64,
}

impl Resolvers {
    /// The changes that bring the scene under `root` to it.
    pub fn sync(&mut self, root: &Arc<RNode>) -> Result<Update> {
        self.syncs += 1;
        let (resolver, last) = self.scenes.entry(root.uid).or_default();
        *last = self.syncs;
        resolver.sync(root)
    }

    /// Drop the scenes not synced for `MAX_AGE` syncs; returns them, for
    /// the backends to forget too (a scene that comes back is then sent
    /// whole again).
    pub fn sweep(&mut self) -> Vec<u64> {
        if !self.syncs.is_multiple_of(MAX_AGE) {
            return Vec::new();
        }
        let oldest = self.syncs.saturating_sub(MAX_AGE);
        let gone: Vec<u64> = self
            .scenes
            .iter()
            .filter(|(_, (_, last))| *last < oldest)
            .map(|(scene, _)| *scene)
            .collect();
        for scene in &gone {
            self.scenes.remove(scene);
        }
        gone
    }
}

#[cfg(test)]
mod tests {
    use glam::DVec3;

    use super::*;
    use crate::robjects::{Fill, Path, Points, Stroke, Transform};

    fn shape(uid: u64, x: f64) -> Arc<RNode> {
        scaled_shape(uid, x, 1.0)
    }

    fn scaled_shape(uid: u64, x: f64, scale: f64) -> Arc<RNode> {
        Arc::new(RNode {
            uid,
            transform: Transform {
                position: DVec3::new(x, 0.0, 0.0),
                scale: DVec3::splat(scale),
                ..Transform::IDENTITY
            },
            alpha: 1.0,
            kind: Kind::Shape2D {
                path: Path {
                    points: Arc::new(Points::new(vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], 2)),
                    stroke: Arc::new(Stroke::new(
                        vec![[1.0; 3]],
                        vec![1.0],
                        vec![1.0],
                        vec![0],
                        0,
                    )),
                    cast_shadows: false,
                },
                fill: Arc::new(Fill::new(vec![[1.0; 3]], vec![1.0])),
            },
        })
    }

    fn group(uid: u64, x: f64, children: Vec<Arc<RNode>>) -> Arc<RNode> {
        Arc::new(RNode {
            uid,
            transform: Transform {
                position: DVec3::new(x, 0.0, 0.0),
                ..Transform::IDENTITY
            },
            alpha: 1.0,
            kind: Kind::Group { children },
        })
    }

    /// The places and x positions of the `Set`s of `update` (removals
    /// before them, of places they fill again, aside).
    fn moved(update: &Update) -> Vec<(Place, f64)> {
        update
            .changes
            .iter()
            .filter_map(|change| match change {
                Change::Set { place, world, .. } => Some((*place, world.w_axis.x)),
                Change::Remove { .. } => None,
                _ => panic!("expected leaves in place"),
            })
            .collect()
    }

    #[test]
    fn the_same_tree_changes_nothing() {
        let (a, b) = (shape(2, 0.0), shape(3, 1.0));
        let root = group(1, 0.0, vec![a.clone(), b.clone()]);
        let mut resolver = Resolver::default();
        let first = resolver.sync(&root).unwrap();
        assert!(matches!(first.changes.as_slice(), [Change::Reset(_)]));
        let again = resolver.sync(&root).unwrap();
        let regrouped = resolver.sync(&group(1, 0.0, vec![a, b])).unwrap(); // a new group of the same leaves
        assert!(again.changes.is_empty() && regrouped.changes.is_empty());
        assert_eq!(regrouped.revision, first.revision);
    }

    #[test]
    fn a_moved_group_moves_only_what_it_holds() {
        let (a, b, c) = (shape(3, 0.0), shape(4, 1.0), shape(5, 2.0));
        let mut resolver = Resolver::default();
        let first = resolver
            .sync(&group(
                1,
                0.0,
                vec![group(2, 0.0, vec![a.clone(), b.clone()]), c.clone()],
            ))
            .unwrap();
        let update = resolver
            .sync(&group(1, 0.0, vec![group(2, 5.0, vec![a, b]), c]))
            .unwrap();
        assert_eq!(
            moved(&update),
            vec![(Place::Item(0), 5.0), (Place::Item(1), 6.0)]
        );
        assert!(update.revision > first.revision);
    }

    #[test]
    fn nodes_added_at_the_end_go_after_everything_else() {
        let (a, b, c) = (shape(3, 0.0), shape(4, 1.0), shape(5, 2.0));
        let mut resolver = Resolver::default();
        let first = resolver
            .sync(&group(1, 0.0, vec![group(2, 0.0, vec![a.clone()])]))
            .unwrap();
        let update = resolver
            .sync(&group(
                1,
                0.0,
                vec![group(2, 0.0, vec![a.clone()]), b.clone()],
            ))
            .unwrap();
        let [Change::Append(added)] = update.changes.as_slice() else {
            panic!("expected one append");
        };
        assert_eq!((added.items.len(), added.items[0].order), (1, 1));
        assert!(update.revision > first.revision);
        // Added inside a group, not at the end of the root: resolved again.
        let update = resolver
            .sync(&group(1, 0.0, vec![group(2, 0.0, vec![a, c]), b]))
            .unwrap();
        let [Change::Reset(flat)] = update.changes.as_slice() else {
            panic!("expected the whole scene");
        };
        assert_eq!(flat.items.len(), 3);
    }

    #[test]
    fn a_new_structure_changes_in_place() {
        let (a, b) = (shape(2, 0.0), shape(3, 1.0));
        let mut resolver = Resolver::default();
        resolver
            .sync(&group(1, 0.0, vec![a.clone(), b.clone()]))
            .unwrap();
        // a goes last: its place empties, and it is appended.
        let reordered = resolver
            .sync(&group(1, 0.0, vec![b.clone(), a.clone()]))
            .unwrap();
        let [Change::Remove { places }, Change::Append(added)] = reordered.changes.as_slice()
        else {
            panic!("expected a removal and an append");
        };
        assert_eq!(places, &vec![Place::Item(0)]);
        assert_eq!((added.items.len(), added.items[0].order), (1, 2));
        let hidden = resolver
            .sync(&group(1, 0.0, vec![b.clone(), scaled_shape(2, 0.0, 0.0)]))
            .unwrap(); // scaled to nothing: its place empties
        let [Change::Remove { places }] = hidden.changes.as_slice() else {
            panic!("expected a removal");
        };
        assert_eq!(places, &vec![Place::Item(2)]);
        let update = resolver
            .sync(&group(
                1,
                0.0,
                vec![shape(3, 2.0), scaled_shape(2, 0.0, 0.0)],
            ))
            .unwrap(); // still nothing: in place
        assert_eq!(moved(&update), vec![(Place::Item(1), 2.0)]);
    }

    #[test]
    fn a_regroup_fills_the_places_of_the_groups_around_it() {
        // Two groups of two; a leaf moves from the first to the second.
        let (a, b, c, d) = (shape(4, 0.0), shape(5, 1.0), shape(6, 2.0), shape(7, 3.0));
        let mut resolver = Resolver::default();
        resolver
            .sync(&group(
                1,
                0.0,
                vec![
                    group(2, 0.0, vec![a.clone(), b.clone()]),
                    group(3, 0.0, vec![c.clone(), d.clone()]),
                ],
            ))
            .unwrap();
        let update = resolver
            .sync(&group(
                1,
                0.0,
                vec![
                    group(2, 0.0, vec![b.clone()]),
                    group(3, 0.0, vec![c.clone(), d.clone(), a.clone()]),
                ],
            ))
            .unwrap();
        // The root's four places, in painter's order: b c d a.
        assert_eq!(
            moved(&update),
            vec![
                (Place::Item(0), 1.0),
                (Place::Item(1), 2.0),
                (Place::Item(2), 3.0),
                (Place::Item(3), 0.0)
            ]
        );
        // Taken out of a group: its place empties, nothing else moves.
        let update = resolver
            .sync(&group(
                1,
                0.0,
                vec![group(2, 0.0, vec![]), group(3, 0.0, vec![c, d, a])],
            ))
            .unwrap();
        let [Change::Remove { places }] = update.changes.as_slice() else {
            panic!("expected a removal");
        };
        assert_eq!(places, &vec![Place::Item(0)]);
    }
}
