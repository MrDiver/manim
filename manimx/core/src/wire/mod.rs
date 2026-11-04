//! The wire: a renderer's input as bytes, so it can be drawn in another
//! process (a browser's `BrowserRenderer`, web/): world `Update`s, a
//! view's settings and a project's effects. Its Python counterpart is
//! `manimx._core.Resolver.encode`, `encode_view` and `encode_effects`
//! (python/), which the port (manimx/web/port.py, `SceneStream`) sends
//! inside its `SceneUpdate` messages.
//!
//! ```text
//! resolve/ ──Update──▶ Encoder ──bytes──▶ Decoder ──Update──▶ a renderer
//! encode_view(size, ViewSettings) ──bytes──▶ decode_view
//! encode_effects(tone_map, effects) ──bytes──▶ decode_effects
//! ```
//!
//! Every message starts with the format byte (`FORMAT`) and a message
//! byte (`UPDATE`, `VIEW` or `EFFECTS`); the rest is written with bytes.rs (varints,
//! whole little-endian floats, length-prefixed lists), in the order the
//! fields have in world/ and render/settings.rs. Decoding gives back
//! every value exactly, bit for bit.
//!
//! An `Encoder` and its `Decoder` are one stream and keep state: a
//! versioned value (`Points`, `Fill`, `Stroke`, `Mesh`, `Material`,
//! `Instances`, by their `version`) or a `Texture` or `SurfaceShader`
//! (by `uid`) goes whole the first time the stream carries it, and as its
//! key after that. So a leaf that only moves costs its place, matrix and
//! alpha, and its node's few plain fields, not its points. Both sides
//! count the updates of the stream and forget a value unused for
//! `FORGET_AFTER` updates by the same rule, so they always agree on what
//! is known and memory stays bounded; a forgotten value that comes back
//! is sent whole again.
//!
//! The format is hand-written rather than a serialization crate: the
//! values are a handful of plain structs, the browser side is this same
//! Rust code compiled to WebAssembly, and the shared-value references
//! above are the part no generic format gives.
//!
//! This module reads world/ (Updates), robjects/ (the leaves' values) and
//! render/settings.rs (`ViewSettings`).

// The Python module only encodes; the browser (web/) only decodes. A
// build without both leaves a half unused.
#![cfg_attr(
    not(all(feature = "python", feature = "web")),
    allow(dead_code, unused_imports)
)]

mod bytes;
mod effects;
mod nodes;
#[cfg(test)]
mod tests;
mod view;

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use glam::DMat4;

use crate::world::{Change, ClipScope, DrawItem, FlatScene, LightItem, Place, Update};
use bytes::{Reader, Writer};
pub use effects::{decode_effects, encode_effects};
pub use view::{decode_view, encode_view};

/// The format's version, the first byte of every message.
pub const FORMAT: u8 = 1;
/// The second byte of an encoded `Update`.
pub const UPDATE: u8 = 0;
/// The second byte of an encoded view (`encode_view`).
pub const VIEW: u8 = 1;
/// The second byte of encoded effects (`encode_effects`).
pub const EFFECTS: u8 = 2;
/// Updates after which a value the stream has not used is forgotten by
/// both sides (10 s of ticks at 60 per second).
pub const FORGET_AFTER: u64 = 600;

#[derive(Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// The bytes end inside a value.
    Truncated,
    /// A varint longer than 64 bits, or a number out of range.
    Overlong,
    /// Not a known tag (change, place, node kind, bool).
    Tag(u8),
    /// Another format than `FORMAT`.
    Format(u8),
    /// Another message than the one asked for.
    Message(u8),
    /// A reference to a value this side never got or already forgot.
    Unknown(u64),
    /// Bytes after the message.
    Trailing,
    /// Text (a shader's code) that is not UTF-8.
    Text,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::Truncated => write!(f, "the message ends too early"),
            DecodeError::Overlong => write!(f, "a number is out of range"),
            DecodeError::Tag(tag) => write!(f, "unknown tag {tag}"),
            DecodeError::Format(format) => write!(f, "format {format}, expected {FORMAT}"),
            DecodeError::Message(message) => write!(f, "unexpected message {message}"),
            DecodeError::Unknown(key) => write!(f, "value {key} was never sent"),
            DecodeError::Trailing => write!(f, "bytes after the message"),
            DecodeError::Text => write!(f, "text that is not UTF-8"),
        }
    }
}

impl std::error::Error for DecodeError {}

fn header(reader: &mut Reader, message: u8) -> Result<(), DecodeError> {
    match reader.u8()? {
        FORMAT => {}
        other => return Err(DecodeError::Format(other)),
    }
    match reader.u8()? {
        found if found == message => Ok(()),
        other => Err(DecodeError::Message(other)),
    }
}

fn end(reader: &Reader) -> Result<(), DecodeError> {
    if reader.is_empty() {
        Ok(())
    } else {
        Err(DecodeError::Trailing)
    }
}

/// The encoder's side of the shared values of one kind: their keys and
/// the update each was last used in.
#[derive(Default)]
struct Sent(HashMap<u64, u64>);

impl Sent {
    /// Writes the reference to `key`; true when the value must follow
    /// whole (the decoder does not know it).
    fn write(&mut self, writer: &mut Writer, key: u64, tick: u64) -> bool {
        let whole = self.0.insert(key, tick).is_none();
        writer.bool(whole);
        writer.varint(key);
        whole
    }

    fn forget(&mut self, tick: u64) {
        self.0.retain(|_, used| tick - *used < FORGET_AFTER);
    }
}

/// The decoder's side: the values themselves.
struct Kept<T>(HashMap<u64, (Arc<T>, u64)>);

impl<T> Default for Kept<T> {
    fn default() -> Self {
        Kept(HashMap::new())
    }
}

/// A reference read: a value already known, or the key of one that
/// follows whole.
enum Ref<T> {
    Known(Arc<T>),
    New(u64),
}

impl<T> Kept<T> {
    fn read(&mut self, reader: &mut Reader, tick: u64) -> Result<Ref<T>, DecodeError> {
        let whole = reader.bool()?;
        let key = reader.varint()?;
        if whole {
            return Ok(Ref::New(key));
        }
        let (value, used) = self.0.get_mut(&key).ok_or(DecodeError::Unknown(key))?;
        *used = tick;
        Ok(Ref::Known(value.clone()))
    }

    fn keep(&mut self, key: u64, value: T, tick: u64) -> Arc<T> {
        let value = Arc::new(value);
        self.0.insert(key, (value.clone(), tick));
        value
    }

    fn forget(&mut self, tick: u64) {
        self.0.retain(|_, (_, used)| tick - *used < FORGET_AFTER);
    }
}

/// The sending end of a stream of `Update`s.
#[derive(Default)]
pub struct Encoder {
    /// Updates encoded so far.
    tick: u64,
    points: Sent,
    fills: Sent,
    strokes: Sent,
    meshes: Sent,
    materials: Sent,
    instances: Sent,
    textures: Sent,
    shaders: Sent,
}

/// The receiving end: decodes what its `Encoder` encoded, in order.
#[derive(Default)]
pub struct Decoder {
    tick: u64,
    points: Kept<crate::robjects::Points>,
    fills: Kept<crate::robjects::Fill>,
    strokes: Kept<crate::robjects::Stroke>,
    meshes: Kept<crate::robjects::Mesh>,
    materials: Kept<crate::robjects::Material>,
    instances: Kept<crate::robjects::Instances>,
    textures: Kept<crate::robjects::Texture>,
    shaders: Kept<crate::robjects::SurfaceShader>,
}

impl Encoder {
    pub fn update(&mut self, update: &Update) -> Vec<u8> {
        self.tick += 1;
        let mut writer = Writer::default();
        writer.u8(FORMAT);
        writer.u8(UPDATE);
        writer.varint(update.scene);
        writer.varint(update.revision);
        writer.list(&update.changes, |writer, change| {
            self.change(writer, change)
        });
        if self.tick.is_multiple_of(FORGET_AFTER) {
            for sent in [
                &mut self.points,
                &mut self.fills,
                &mut self.strokes,
                &mut self.meshes,
                &mut self.materials,
                &mut self.instances,
                &mut self.textures,
                &mut self.shaders,
            ] {
                sent.forget(self.tick);
            }
        }
        writer.bytes
    }

    fn change(&mut self, writer: &mut Writer, change: &Change) {
        match change {
            Change::Reset(scene) => {
                writer.u8(0);
                self.scene(writer, scene);
            }
            Change::Append(scene) => {
                writer.u8(1);
                self.scene(writer, scene);
            }
            Change::Set {
                place,
                node,
                world,
                alpha,
            } => {
                writer.u8(2);
                place_write(writer, *place);
                self.node(writer, node);
                writer.f64s(&world.to_cols_array());
                writer.f64(*alpha);
            }
            Change::Remove { places } => {
                writer.u8(3);
                writer.list(places, |writer, place| place_write(writer, *place));
            }
        }
    }

    fn scene(&mut self, writer: &mut Writer, scene: &FlatScene) {
        writer.list(&scene.items, |writer, item| self.item(writer, item));
        writer.list(&scene.clips, |writer, clip| {
            writer.bool(clip.one_sided);
            writer.clip(clip.parent);
            writer.list(&clip.mask, |writer, item| self.item(writer, item));
        });
        writer.list(&scene.lights, |writer, light| {
            self.node(writer, &light.node);
            writer.f64s(&light.world.to_cols_array());
            writer.clip(light.clip);
            writer.f64(light.alpha);
        });
    }

    fn item(&mut self, writer: &mut Writer, item: &DrawItem) {
        self.node(writer, &item.node);
        writer.f64s(&item.world.to_cols_array());
        writer.varint(item.order as u64);
        writer.clip(item.clip);
        writer.f64(item.alpha);
    }
}

impl Decoder {
    pub fn update(&mut self, bytes: &[u8]) -> Result<Update, DecodeError> {
        self.tick += 1;
        let mut reader = Reader::new(bytes);
        header(&mut reader, UPDATE)?;
        let scene = reader.varint()?;
        let revision = reader.varint()?;
        let changes = reader.list(|reader| self.change(reader))?;
        end(&reader)?;
        if self.tick.is_multiple_of(FORGET_AFTER) {
            let tick = self.tick;
            self.points.forget(tick);
            self.fills.forget(tick);
            self.strokes.forget(tick);
            self.meshes.forget(tick);
            self.materials.forget(tick);
            self.instances.forget(tick);
            self.textures.forget(tick);
            self.shaders.forget(tick);
        }
        Ok(Update {
            scene,
            revision,
            changes,
        })
    }

    fn change(&mut self, reader: &mut Reader) -> Result<Change, DecodeError> {
        Ok(match reader.u8()? {
            0 => Change::Reset(self.scene(reader)?),
            1 => Change::Append(self.scene(reader)?),
            2 => Change::Set {
                place: place_read(reader)?,
                node: self.node(reader)?,
                world: DMat4::from_cols_array(&reader.f64s()?),
                alpha: reader.f64()?,
            },
            3 => Change::Remove {
                places: reader.list(place_read)?,
            },
            other => return Err(DecodeError::Tag(other)),
        })
    }

    fn scene(&mut self, reader: &mut Reader) -> Result<FlatScene, DecodeError> {
        let items = reader.list(|reader| self.item(reader))?;
        let clips = reader.list(|reader| {
            Ok(ClipScope {
                one_sided: reader.bool()?,
                parent: reader.clip()?,
                mask: reader.list(|reader| self.item(reader))?,
            })
        })?;
        let lights = reader.list(|reader| {
            Ok(LightItem {
                node: self.node(reader)?,
                world: DMat4::from_cols_array(&reader.f64s()?),
                clip: reader.clip()?,
                alpha: reader.f64()?,
            })
        })?;
        Ok(FlatScene {
            items,
            clips,
            lights,
        })
    }

    fn item(&mut self, reader: &mut Reader) -> Result<DrawItem, DecodeError> {
        Ok(DrawItem {
            node: self.node(reader)?,
            world: DMat4::from_cols_array(&reader.f64s()?),
            order: reader.usize()?,
            clip: reader.clip()?,
            alpha: reader.f64()?,
        })
    }
}

fn place_write(writer: &mut Writer, place: Place) {
    match place {
        Place::Item(index) => {
            writer.u8(0);
            writer.varint(index as u64);
        }
        Place::Mask(scope, index) => {
            writer.u8(1);
            writer.varint(scope as u64);
            writer.varint(index as u64);
        }
        Place::Light(index) => {
            writer.u8(2);
            writer.varint(index as u64);
        }
    }
}

fn place_read(reader: &mut Reader) -> Result<Place, DecodeError> {
    Ok(match reader.u8()? {
        0 => Place::Item(reader.usize()?),
        1 => Place::Mask(reader.usize()?, reader.usize()?),
        2 => Place::Light(reader.usize()?),
        other => return Err(DecodeError::Tag(other)),
    })
}
