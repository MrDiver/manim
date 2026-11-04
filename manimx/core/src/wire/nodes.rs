//! Render objects on the wire: an `RNode` (uid, transform, alpha, kind)
//! and the values of its kind, the shared ones (robjects/values.rs) as
//! references into the stream's tables (mod.rs).

use std::sync::Arc;

use glam::{DQuat, DVec3};

use super::bytes::{Reader, Writer};
use super::{DecodeError, Decoder, Encoder, Ref};
use crate::robjects::values::Instances;
use crate::robjects::{
    Fill, Kind, Light, LightKind, Material, Mesh, Path, Points, RNode, Stroke, Surface,
    SurfaceShader, Texture, Transform,
};

/// The tag of each `Kind`, in the order of `Kind`.
const GROUP: u8 = 0;
const CLIPPING_GROUP: u8 = 1;
const SHAPE_2D: u8 = 2;
const CURVE_3D: u8 = 3;
const SHAPE_3D: u8 = 4;
const PARTICLES: u8 = 5;
const LIGHT: u8 = 6;

/// A `Transform` (an `RNode`'s or a camera's): its position, rotation
/// quaternion (x, y, z, w) and scale, as whole f64s.
pub fn transform_write(writer: &mut Writer, transform: &Transform) {
    writer.f64s(&transform.position.to_array());
    writer.f64s(&transform.rotation.to_array());
    writer.f64s(&transform.scale.to_array());
}

/// The `Transform` `transform_write` wrote.
pub fn transform_read(reader: &mut Reader) -> Result<Transform, DecodeError> {
    Ok(Transform {
        position: DVec3::from_array(reader.f64s()?),
        rotation: DQuat::from_array(reader.f64s()?),
        scale: DVec3::from_array(reader.f64s()?),
    })
}

fn option<T>(writer: &mut Writer, value: &Option<T>, each: impl FnOnce(&mut Writer, &T)) {
    writer.bool(value.is_some());
    if let Some(value) = value {
        each(writer, value);
    }
}

fn read_option<'a, T>(
    reader: &mut Reader<'a>,
    each: impl FnOnce(&mut Reader<'a>) -> Result<T, DecodeError>,
) -> Result<Option<T>, DecodeError> {
    Ok(if reader.bool()? {
        Some(each(reader)?)
    } else {
        None
    })
}

fn colors3(writer: &mut Writer, colors: &[[f64; 3]]) {
    writer.list(colors, |writer, color| writer.f64s(color));
}

fn floats(writer: &mut Writer, values: &[f64]) {
    writer.list(values, |writer, &value| writer.f64(value));
}

impl Encoder {
    /// `node` (an `RNode`): its uid, transform and alpha, then its kind's
    /// tag and values, the shared ones as references (whole the first
    /// time this stream carries them).
    pub(super) fn node(&mut self, writer: &mut Writer, node: &RNode) {
        writer.varint(node.uid);
        transform_write(writer, &node.transform);
        writer.f64(node.alpha);
        match &node.kind {
            Kind::Group { children } => {
                writer.u8(GROUP);
                writer.list(children, |writer, child| self.node(writer, child));
            }
            Kind::ClippingGroup {
                mask,
                content,
                one_sided,
            } => {
                writer.u8(CLIPPING_GROUP);
                writer.bool(*one_sided);
                for part in [mask, content] {
                    option(writer, part, |writer, node| self.node(writer, node));
                }
            }
            Kind::Shape2D { path, fill } => {
                writer.u8(SHAPE_2D);
                self.path(writer, path);
                self.fill(writer, fill);
            }
            Kind::Curve3D { path } => {
                writer.u8(CURVE_3D);
                self.path(writer, path);
            }
            Kind::Shape3D(surface) => {
                writer.u8(SHAPE_3D);
                self.surface(writer, surface);
            }
            Kind::Particles { surface, instances } => {
                writer.u8(PARTICLES);
                self.surface(writer, surface);
                if self.instances.write(writer, instances.version, self.tick) {
                    writer.list(&instances.positions, |writer, v| writer.f64s(v));
                    writer.list(&instances.rotations, |writer, v| writer.f64s(v));
                    writer.list(&instances.scales, |writer, v| writer.f64s(v));
                    writer.list(&instances.colors, |writer, v| writer.f64s(v));
                }
            }
            Kind::Light(light) => {
                writer.u8(LIGHT);
                writer.u8(light.kind as u8);
                writer.f64s(&light.color);
                writer.f64(light.intensity);
                writer.f64(light.size);
                writer.bool(light.cast_shadows);
                writer.option_f64(light.range);
                option(writer, &light.cone, |writer, (inner, outer)| {
                    writer.f64(*inner);
                    writer.f64(*outer);
                });
            }
        }
    }

    fn path(&mut self, writer: &mut Writer, path: &Path) {
        let points = &path.points;
        if self.points.write(writer, points.version, self.tick) {
            writer.varint(points.dimension as u64);
            floats(writer, &points.data);
        }
        let stroke = &path.stroke;
        if self.strokes.write(writer, stroke.version, self.tick) {
            colors3(writer, &stroke.colors);
            floats(writer, &stroke.opacities);
            floats(writer, &stroke.widths);
            writer.list(&stroke.joints, |writer, &joint| writer.u32(joint));
            writer.u32(stroke.cap);
        }
        writer.bool(path.cast_shadows);
    }

    fn fill(&mut self, writer: &mut Writer, fill: &Fill) {
        if self.fills.write(writer, fill.version, self.tick) {
            colors3(writer, &fill.colors);
            floats(writer, &fill.opacities);
            option(writer, &fill.image, |writer, image| {
                self.texture(writer, image)
            });
        }
    }

    fn surface(&mut self, writer: &mut Writer, surface: &Surface) {
        let mesh = &surface.mesh;
        if self.meshes.write(writer, mesh.version, self.tick) {
            writer.list(&mesh.positions, |writer, v| writer.f32s(v));
            writer.list(&mesh.normals, |writer, v| writer.f32s(v));
            option(writer, &mesh.uvs, |writer, uvs| {
                writer.list(uvs, |writer, v| writer.f32s(v))
            });
            option(writer, &mesh.tangents, |writer, tangents| {
                writer.list(tangents, |writer, v| writer.f32s(v))
            });
            writer.list(&mesh.indices, |writer, &index| writer.u32(index));
        }
        let material = &surface.material;
        if self.materials.write(writer, material.version, self.tick) {
            writer.f64s(&material.base_color);
            writer.f64(material.opacity);
            writer.f64(material.metallic);
            writer.f64(material.roughness);
            writer.f64s(&material.emissive);
            writer.f64(material.emissive_strength);
            writer.f64(material.normal_scale);
            writer.f64(material.occlusion_strength);
            for texture in &material.textures {
                option(writer, texture, |writer, texture| {
                    self.texture(writer, texture)
                });
            }
            option(writer, &material.surface_shader, |writer, shader| {
                if self.shaders.write(writer, shader.uid, self.tick) {
                    writer.list(shader.code.as_bytes(), |writer, &byte| writer.u8(byte));
                }
            });
        }
        writer.bool(surface.cast_shadows);
    }

    fn texture(&mut self, writer: &mut Writer, texture: &Texture) {
        if self.textures.write(writer, texture.uid, self.tick) {
            writer.u32(texture.width);
            writer.u32(texture.height);
            writer.list(&texture.pixels, |writer, &byte| writer.u8(byte));
        }
    }
}

impl Decoder {
    /// The `RNode` `Encoder::node` wrote; a shared value sent whole is
    /// kept for the stream's later references to it.
    pub(super) fn node(&mut self, reader: &mut Reader) -> Result<Arc<RNode>, DecodeError> {
        let uid = reader.varint()?;
        let transform = transform_read(reader)?;
        let alpha = reader.f64()?;
        let kind = match reader.u8()? {
            GROUP => Kind::Group {
                children: reader.list(|reader| self.node(reader))?,
            },
            CLIPPING_GROUP => Kind::ClippingGroup {
                one_sided: reader.bool()?,
                mask: read_option(reader, |reader| self.node(reader))?,
                content: read_option(reader, |reader| self.node(reader))?,
            },
            SHAPE_2D => Kind::Shape2D {
                path: self.path(reader)?,
                fill: self.fill(reader)?,
            },
            CURVE_3D => Kind::Curve3D {
                path: self.path(reader)?,
            },
            SHAPE_3D => Kind::Shape3D(self.surface(reader)?),
            PARTICLES => Kind::Particles {
                surface: self.surface(reader)?,
                instances: match self.instances.read(reader, self.tick)? {
                    Ref::Known(instances) => instances,
                    Ref::New(version) => {
                        let instances = Instances {
                            version,
                            positions: reader.list(|reader| reader.f64s())?,
                            rotations: reader.list(|reader| reader.f64s())?,
                            scales: reader.list(|reader| reader.f64s())?,
                            colors: reader.list(|reader| reader.f64s())?,
                        };
                        self.instances.keep(version, instances, self.tick)
                    }
                },
            },
            LIGHT => Kind::Light(Light {
                kind: match reader.u8()? {
                    0 => LightKind::Directional,
                    1 => LightKind::Point,
                    2 => LightKind::Spot,
                    other => return Err(DecodeError::Tag(other)),
                },
                color: reader.f64s()?,
                intensity: reader.f64()?,
                size: reader.f64()?,
                cast_shadows: reader.bool()?,
                range: reader.option_f64()?,
                cone: read_option(reader, |reader| Ok((reader.f64()?, reader.f64()?)))?,
            }),
            other => return Err(DecodeError::Tag(other)),
        };
        Ok(Arc::new(RNode {
            uid,
            transform,
            alpha,
            kind,
        }))
    }

    fn path(&mut self, reader: &mut Reader) -> Result<Path, DecodeError> {
        let points = match self.points.read(reader, self.tick)? {
            Ref::Known(points) => points,
            Ref::New(version) => {
                let dimension = reader.usize()?;
                let data = reader.list(|reader| reader.f64())?;
                let points = Points::with_version(data, dimension, version);
                self.points.keep(version, points, self.tick)
            }
        };
        let stroke = match self.strokes.read(reader, self.tick)? {
            Ref::Known(stroke) => stroke,
            Ref::New(version) => {
                let stroke = Stroke {
                    version,
                    colors: reader.list(|reader| reader.f64s())?,
                    opacities: reader.list(|reader| reader.f64())?,
                    widths: reader.list(|reader| reader.f64())?,
                    joints: reader.list(|reader| reader.u32())?,
                    cap: reader.u32()?,
                };
                self.strokes.keep(version, stroke, self.tick)
            }
        };
        Ok(Path {
            points,
            stroke,
            cast_shadows: reader.bool()?,
        })
    }

    fn fill(&mut self, reader: &mut Reader) -> Result<Arc<Fill>, DecodeError> {
        Ok(match self.fills.read(reader, self.tick)? {
            Ref::Known(fill) => fill,
            Ref::New(version) => {
                let fill = Fill {
                    version,
                    colors: reader.list(|reader| reader.f64s())?,
                    opacities: reader.list(|reader| reader.f64())?,
                    image: read_option(reader, |reader| self.texture(reader))?,
                };
                self.fills.keep(version, fill, self.tick)
            }
        })
    }

    fn surface(&mut self, reader: &mut Reader) -> Result<Surface, DecodeError> {
        let mesh = match self.meshes.read(reader, self.tick)? {
            Ref::Known(mesh) => mesh,
            Ref::New(version) => {
                let mesh = Mesh {
                    version,
                    positions: reader.list(|reader| reader.f32s())?,
                    normals: reader.list(|reader| reader.f32s())?,
                    uvs: read_option(reader, |reader| reader.list(|reader| reader.f32s()))?,
                    tangents: read_option(reader, |reader| reader.list(|reader| reader.f32s()))?,
                    indices: reader.list(|reader| reader.u32())?,
                };
                self.meshes.keep(version, mesh, self.tick)
            }
        };
        let material = match self.materials.read(reader, self.tick)? {
            Ref::Known(material) => material,
            Ref::New(version) => {
                let mut material = Material {
                    version,
                    base_color: reader.f64s()?,
                    opacity: reader.f64()?,
                    metallic: reader.f64()?,
                    roughness: reader.f64()?,
                    emissive: reader.f64s()?,
                    emissive_strength: reader.f64()?,
                    normal_scale: reader.f64()?,
                    occlusion_strength: reader.f64()?,
                    textures: Default::default(),
                    surface_shader: None,
                };
                for texture in &mut material.textures {
                    *texture = read_option(reader, |reader| self.texture(reader))?;
                }
                material.surface_shader = read_option(reader, |reader| self.shader(reader))?;
                self.materials.keep(version, material, self.tick)
            }
        };
        Ok(Surface {
            mesh,
            material,
            cast_shadows: reader.bool()?,
        })
    }

    fn shader(&mut self, reader: &mut Reader) -> Result<Arc<SurfaceShader>, DecodeError> {
        Ok(match self.shaders.read(reader, self.tick)? {
            Ref::Known(shader) => shader,
            Ref::New(uid) => {
                let code = reader.list(|reader| reader.u8())?;
                let code = String::from_utf8(code).map_err(|_| DecodeError::Tag(0xff))?;
                self.shaders
                    .keep(uid, SurfaceShader { uid, code }, self.tick)
            }
        })
    }

    fn texture(&mut self, reader: &mut Reader) -> Result<Arc<Texture>, DecodeError> {
        Ok(match self.textures.read(reader, self.tick)? {
            Ref::Known(texture) => texture,
            Ref::New(uid) => {
                let texture = Texture {
                    uid,
                    width: reader.u32()?,
                    height: reader.u32()?,
                    pixels: reader.list(|reader| reader.u8())?,
                };
                self.textures.keep(uid, texture, self.tick)
            }
        })
    }
}
