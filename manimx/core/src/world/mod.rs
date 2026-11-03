//! The world: a scene resolved into world space, and the interface
//! between whatever makes scenes and whatever draws them.
//!
//! ```text
//! render object trees ──resolve/──▶ Update ──▶ a backend (render/, or any other)
//! ```
//!
//! A scene in world space is a `FlatScene`: its drawable leaves in
//! painter's order, each with its world matrix, alpha and clip scope, the
//! masks of its clip scopes, and its lights. Nothing in it is relative to
//! anything else: no groups, no parents.
//!
//! A backend never gets a tree, and never a whole scene twice: it gets
//! `Update`s, the changes of one scene since the update before. The first
//! update of a scene starts with `Change::Reset`; later ones say which
//! leaves changed in place (`Change::Set`), were added after everything
//! else (`Change::Append`) or were taken out (`Change::Remove`). A leaf
//! that moves in painter's order (a regroup) is a `Set` of another place:
//! places are slots in painter's order, and a removed one stays empty
//! until a `Set` fills it or the scene is sent whole again. What a
//! backend keeps of a scene, and how it
//! draws it, is its own business; it keeps a scene until it is told to
//! forget it.
//!
//! This module depends on the render objects alone (`robjects/`, the
//! leaves' values). Neither the evaluation nor any renderer is known here.

use std::sync::Arc;

use glam::DMat4;

use crate::robjects::RNode;

/// Clip index of something not inside any clipping group.
pub const NO_CLIP: i32 = -1;

/// The changes of one scene, in order.
pub struct Update {
    /// The scene: the uid of its tree's root.
    pub scene: u64,
    /// Increases exactly when the scene changes, across all scenes: equal
    /// revisions promise an equal scene.
    pub revision: u64,
    pub changes: Vec<Change>,
}

pub enum Change {
    /// The whole scene; whatever was there before is gone.
    Reset(FlatScene),
    /// Leaves added after everything else: `items` and `lights` go at the
    /// ends of their lists, `clips` are new clip scopes after the others.
    /// Their orders and clip indices already count everything before.
    Append(FlatScene),
    /// A leaf's new value, world matrix or alpha, in its place.
    Set {
        place: Place,
        node: Arc<RNode>,
        world: DMat4,
        alpha: f64,
    },
    /// Leaves taken out of the scene. Their places stay, showing nothing,
    /// so no other leaf moves; a later `Set` may fill one again. The
    /// `order`s of the leaves after one are then one too high: a backend
    /// whose drawing depends on more than their sequence counts them
    /// again (render/pack/store.rs). Only
    /// items and masks: a light is never removed (a scene without lights
    /// gets the default light, so an empty light place would differ).
    Remove { places: Vec<Place> },
}

/// Where a leaf is in a `FlatScene`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// `items[index]`.
    Item(usize),
    /// `clips[scope].mask[index]`.
    Mask(usize, usize),
    /// `lights[index]`.
    Light(usize),
}

/// One drawable leaf with everything resolved from its ancestors.
#[derive(Clone)]
pub struct DrawItem {
    pub node: Arc<RNode>,
    pub world: DMat4,
    /// Position in depth-first tree order (painter's order).
    pub order: usize,
    pub clip: i32,
    pub alpha: f64,
}

/// The mask of one clipping group.
#[derive(Clone)]
pub struct ClipScope {
    /// Whether the mask only counts where its front faces the camera.
    pub one_sided: bool,
    pub parent: i32,
    pub mask: Vec<DrawItem>,
}

#[derive(Clone)]
pub struct LightItem {
    pub node: Arc<RNode>,
    pub world: DMat4,
    pub clip: i32,
    pub alpha: f64,
}

#[derive(Default)]
pub struct FlatScene {
    pub items: Vec<DrawItem>,
    pub clips: Vec<ClipScope>,
    pub lights: Vec<LightItem>,
}

/// The shadow casters of one light scope: the scope, its casters sorted
/// by clip scope (unclipped first) and the runs `(clip scope, count)` of
/// equal clip scopes among them.
pub type ShadowList<T> = (i32, Vec<T>, Vec<(i32, u32)>);

impl FlatScene {
    /// The shadow casters `(draw, clip)` of each light scope, NO_CLIP first.
    pub fn shadow_lists<T: Copy>(&self, casters: &[(T, i32)]) -> Vec<ShadowList<T>> {
        std::iter::once(NO_CLIP)
            .chain(0..self.clips.len() as i32)
            .map(|scope| {
                let mut chosen: Vec<(T, i32)> = casters
                    .iter()
                    .copied()
                    .filter(|(_, clip)| self.in_scope(*clip, scope))
                    .collect();
                chosen.sort_by_key(|(_, clip)| *clip); // stable: painter's order within a clip scope
                let mut runs: Vec<(i32, u32)> = Vec::new();
                for (_, clip) in &chosen {
                    match runs.last_mut() {
                        Some((last, count)) if last == clip => *count += 1,
                        _ => runs.push((*clip, 1)),
                    }
                }
                (
                    scope,
                    chosen.into_iter().map(|(draw, _)| draw).collect(),
                    runs,
                )
            })
            .collect()
    }

    /// The clip scopes whose masks a point in `clip` must be inside,
    /// outermost first.
    pub fn mask_chain(&self, mut clip: i32) -> Vec<i32> {
        let mut chain = Vec::new();
        while clip != NO_CLIP {
            chain.push(clip);
            clip = self.clips[clip as usize].parent;
        }
        chain.reverse();
        chain
    }

    /// Whether something in clip scope `clip` belongs to `scope` (the scope
    /// itself or one nested in it); everything is in NO_CLIP.
    pub fn in_scope(&self, mut clip: i32, scope: i32) -> bool {
        loop {
            if clip == scope || scope == NO_CLIP {
                return true;
            }
            if clip == NO_CLIP {
                return false;
            }
            clip = self.clips[clip as usize].parent;
        }
    }
}
