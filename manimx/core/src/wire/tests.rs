//! Round trips of every `Change` kind and of a view's settings: what the
//! `Decoder` gives back equals, field for field, what the `Encoder` was
//! given. The expected values are the literals the tests build.

use std::sync::Arc;

use glam::{DMat4, DQuat, DVec3};

use super::{
    decode_effects, decode_view, encode_effects, encode_view, DecodeError, Decoder, Encoder,
    EFFECTS,
};
use crate::composite::effects::{Bloom, Effect, ShaderEffect};
use crate::render::settings::{Camera, CameraView, ShadowMethod, ViewSettings};
use crate::robjects::values::Instances;
use crate::robjects::{
    Fill, Kind, Light, LightKind, Material, Mesh, Path, Points, RNode, Stroke, Surface,
    SurfaceShader, Texture, Transform,
};
use crate::world::{Change, ClipScope, DrawItem, FlatScene, LightItem, Place, Update};

fn transform() -> Transform {
    Transform {
        position: DVec3::new(1.5, -2.0, 0.25),
        rotation: DQuat::from_rotation_z(0.3),
        scale: DVec3::new(2.0, 1.0, 0.5),
    }
}

fn path() -> Path {
    Path {
        points: Arc::new(Points::new(vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], 2)),
        stroke: Arc::new(Stroke::new(
            vec![[1.0, 0.5, 0.25]],
            vec![0.75],
            vec![4.0, 2.0],
            vec![1, 2],
            1,
        )),
        cast_shadows: true,
    }
}

fn shape2d(uid: u64) -> Arc<RNode> {
    let image = Arc::new(Texture::new(1, 2, vec![1, 2, 3, 4, 5, 6, 7, 8]));
    Arc::new(RNode {
        uid,
        transform: transform(),
        alpha: 0.5,
        kind: Kind::Shape2D {
            path: path(),
            fill: Arc::new(Fill::with_image(
                vec![[0.1, 0.2, 0.3]],
                vec![0.9],
                Some(image),
            )),
        },
    })
}

fn surface() -> Surface {
    let mesh = Mesh::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![0, 1, 2],
        None,
        Some(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        None,
    )
    .unwrap();
    let mut material = Material {
        base_color: [0.2, 0.4, 0.6],
        metallic: 0.7,
        surface_shader: Some(Arc::new(SurfaceShader::new(
            "fn shade(s: Surface, i: SurfaceInput) -> Surface { return s; }".into(),
        ))),
        ..Material::default()
    };
    material.textures[2] = Some(Arc::new(Texture::new(1, 1, vec![9, 8, 7, 6])));
    Surface {
        mesh: Arc::new(mesh),
        material: Arc::new(material),
        cast_shadows: false,
    }
}

fn every_leaf_kind() -> Vec<Arc<RNode>> {
    let node = |uid, kind| {
        Arc::new(RNode {
            uid,
            transform: transform(),
            alpha: 1.0,
            kind,
        })
    };
    vec![
        shape2d(10),
        node(11, Kind::Curve3D { path: path() }),
        node(12, Kind::Shape3D(surface())),
        node(
            13,
            Kind::Particles {
                surface: surface(),
                instances: Arc::new(Instances::new(
                    vec![[1.0, 2.0, 3.0]],
                    vec![[0.0, 0.0, 0.0, 1.0]],
                    vec![[1.0, 1.0, 1.0]],
                    vec![[1.0, 0.0, 0.0, 0.5]],
                )),
            },
        ),
        node(
            14,
            Kind::Group {
                children: vec![shape2d(15)],
            },
        ),
        node(
            16,
            Kind::ClippingGroup {
                mask: Some(shape2d(17)),
                content: None,
                one_sided: true,
            },
        ),
    ]
}

fn light(uid: u64, kind: LightKind) -> Arc<RNode> {
    Arc::new(RNode {
        uid,
        transform: transform(),
        alpha: 0.8,
        kind: Kind::Light(Light {
            kind,
            color: [1.0, 0.9, 0.8],
            intensity: 3.0,
            size: 0.1,
            cast_shadows: true,
            range: if kind == LightKind::Directional {
                None
            } else {
                Some(20.0)
            },
            cone: if kind == LightKind::Spot {
                Some((0.2, 0.4))
            } else {
                None
            },
        }),
    })
}

fn world(seed: f64) -> DMat4 {
    DMat4::from_cols_array(&std::array::from_fn(|i| seed + i as f64 * 0.125))
}

fn item(node: Arc<RNode>, order: usize, clip: i32) -> DrawItem {
    DrawItem {
        node,
        world: world(order as f64),
        order,
        clip,
        alpha: 0.625,
    }
}

fn scene() -> FlatScene {
    FlatScene {
        items: every_leaf_kind()
            .into_iter()
            .enumerate()
            .map(|(order, node)| item(node, order, if order == 2 { 0 } else { -1 }))
            .collect(),
        clips: vec![
            ClipScope {
                one_sided: true,
                parent: -1,
                mask: vec![item(shape2d(20), 6, -1)],
            },
            ClipScope {
                one_sided: false,
                parent: 0,
                mask: vec![],
            },
        ],
        lights: [LightKind::Directional, LightKind::Point, LightKind::Spot]
            .into_iter()
            .enumerate()
            .map(|(i, kind)| LightItem {
                node: light(30 + i as u64, kind),
                world: world(-1.0),
                clip: -1,
                alpha: 0.25,
            })
            .collect(),
    }
}

// Field-for-field equality of the decoded values (none of them derive
// PartialEq: Points caches its bounds, nodes hold Arcs).

fn assert_node(a: &RNode, b: &RNode) {
    assert_eq!(a.uid, b.uid);
    assert_eq!(a.transform, b.transform);
    assert_eq!(a.alpha.to_bits(), b.alpha.to_bits());
    match (&a.kind, &b.kind) {
        (Kind::Group { children: x }, Kind::Group { children: y }) => {
            assert_eq!(x.len(), y.len());
            x.iter().zip(y).for_each(|(x, y)| assert_node(x, y));
        }
        (
            Kind::ClippingGroup {
                mask: m1,
                content: c1,
                one_sided: o1,
            },
            Kind::ClippingGroup {
                mask: m2,
                content: c2,
                one_sided: o2,
            },
        ) => {
            assert_eq!(o1, o2);
            for (x, y) in [(m1, m2), (c1, c2)] {
                assert_eq!(x.is_some(), y.is_some());
                if let (Some(x), Some(y)) = (x, y) {
                    assert_node(x, y);
                }
            }
        }
        (Kind::Shape2D { path: p1, fill: f1 }, Kind::Shape2D { path: p2, fill: f2 }) => {
            assert_path(p1, p2);
            assert_eq!(f1.version, f2.version);
            assert_eq!(f1.colors, f2.colors);
            assert_eq!(f1.opacities, f2.opacities);
            assert_texture(&f1.image, &f2.image);
        }
        (Kind::Curve3D { path: p1 }, Kind::Curve3D { path: p2 }) => assert_path(p1, p2),
        (Kind::Shape3D(s1), Kind::Shape3D(s2)) => assert_surface(s1, s2),
        (
            Kind::Particles {
                surface: s1,
                instances: i1,
            },
            Kind::Particles {
                surface: s2,
                instances: i2,
            },
        ) => {
            assert_surface(s1, s2);
            assert_eq!(i1.version, i2.version);
            assert_eq!(i1.positions, i2.positions);
            assert_eq!(i1.rotations, i2.rotations);
            assert_eq!(i1.scales, i2.scales);
            assert_eq!(i1.colors, i2.colors);
        }
        (Kind::Light(l1), Kind::Light(l2)) => assert_eq!(l1, l2),
        _ => panic!("node {} decoded as another kind", a.uid),
    }
}

fn assert_path(a: &Path, b: &Path) {
    assert_eq!(a.cast_shadows, b.cast_shadows);
    assert_eq!(a.points.version, b.points.version);
    assert_eq!(a.points.data, b.points.data);
    assert_eq!(a.points.dimension, b.points.dimension);
    let (s1, s2) = (&a.stroke, &b.stroke);
    assert_eq!(s1.version, s2.version);
    assert_eq!(s1.colors, s2.colors);
    assert_eq!(s1.opacities, s2.opacities);
    assert_eq!(s1.widths, s2.widths);
    assert_eq!(s1.joints, s2.joints);
    assert_eq!(s1.cap, s2.cap);
}

fn assert_surface(a: &Surface, b: &Surface) {
    assert_eq!(a.cast_shadows, b.cast_shadows);
    let (m1, m2) = (&a.mesh, &b.mesh);
    assert_eq!(m1.version, m2.version);
    assert_eq!(m1.positions, m2.positions);
    assert_eq!(m1.normals, m2.normals);
    assert_eq!(m1.uvs, m2.uvs);
    assert_eq!(m1.tangents, m2.tangents);
    assert_eq!(m1.indices, m2.indices);
    let (x, y) = (&a.material, &b.material);
    assert_eq!(x.version, y.version);
    assert_eq!([x.base_color, x.emissive], [y.base_color, y.emissive]);
    assert_eq!(
        [
            x.opacity,
            x.metallic,
            x.roughness,
            x.emissive_strength,
            x.normal_scale,
            x.occlusion_strength
        ],
        [
            y.opacity,
            y.metallic,
            y.roughness,
            y.emissive_strength,
            y.normal_scale,
            y.occlusion_strength
        ]
    );
    x.textures
        .iter()
        .zip(&y.textures)
        .for_each(|(t1, t2)| assert_texture(t1, t2));
    assert_eq!(x.surface_shader.is_some(), y.surface_shader.is_some());
    if let (Some(s1), Some(s2)) = (&x.surface_shader, &y.surface_shader) {
        assert_eq!((s1.uid, &s1.code), (s2.uid, &s2.code));
    }
}

fn assert_texture(a: &Option<Arc<Texture>>, b: &Option<Arc<Texture>>) {
    assert_eq!(a.is_some(), b.is_some());
    if let (Some(a), Some(b)) = (a, b) {
        assert_eq!(
            (a.uid, a.width, a.height, &a.pixels),
            (b.uid, b.width, b.height, &b.pixels)
        );
    }
}

fn assert_items(a: &[DrawItem], b: &[DrawItem]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert_node(&x.node, &y.node);
        assert_eq!(
            (x.world, x.order, x.clip, x.alpha),
            (y.world, y.order, y.clip, y.alpha)
        );
    }
}

fn assert_scene(a: &FlatScene, b: &FlatScene) {
    assert_items(&a.items, &b.items);
    assert_eq!(a.clips.len(), b.clips.len());
    for (x, y) in a.clips.iter().zip(&b.clips) {
        assert_eq!((x.one_sided, x.parent), (y.one_sided, y.parent));
        assert_items(&x.mask, &y.mask);
    }
    assert_eq!(a.lights.len(), b.lights.len());
    for (x, y) in a.lights.iter().zip(&b.lights) {
        assert_node(&x.node, &y.node);
        assert_eq!((x.world, x.clip, x.alpha), (y.world, y.clip, y.alpha));
    }
}

fn assert_update(a: &Update, b: &Update) {
    assert_eq!((a.scene, a.revision), (b.scene, b.revision));
    assert_eq!(a.changes.len(), b.changes.len());
    for (x, y) in a.changes.iter().zip(&b.changes) {
        match (x, y) {
            (Change::Reset(x), Change::Reset(y)) | (Change::Append(x), Change::Append(y)) => {
                assert_scene(x, y)
            }
            (
                Change::Set {
                    place: p1,
                    node: n1,
                    world: w1,
                    alpha: a1,
                },
                Change::Set {
                    place: p2,
                    node: n2,
                    world: w2,
                    alpha: a2,
                },
            ) => {
                assert_eq!((p1, w1, a1), (p2, w2, a2));
                assert_node(n1, n2);
            }
            (Change::Remove { places: x }, Change::Remove { places: y }) => assert_eq!(x, y),
            _ => panic!("a change decoded as another kind"),
        }
    }
}

fn round_trip(encoder: &mut Encoder, decoder: &mut Decoder, update: &Update) -> usize {
    let bytes = encoder.update(update);
    assert_update(update, &decoder.update(&bytes).unwrap());
    bytes.len()
}

#[test]
fn reset_round_trips() {
    let update = Update {
        scene: 7,
        revision: 3,
        changes: vec![Change::Reset(scene())],
    };
    round_trip(&mut Encoder::default(), &mut Decoder::default(), &update);
}

#[test]
fn append_round_trips() {
    let update = Update {
        scene: 7,
        revision: 4,
        changes: vec![Change::Reset(FlatScene::default()), Change::Append(scene())],
    };
    round_trip(&mut Encoder::default(), &mut Decoder::default(), &update);
}

#[test]
fn set_of_every_place_round_trips() {
    let (mut encoder, mut decoder) = (Encoder::default(), Decoder::default());
    let changes = [Place::Item(3), Place::Mask(1, 2), Place::Light(0)]
        .into_iter()
        .zip(every_leaf_kind())
        .map(|(place, node)| Change::Set {
            place,
            node,
            world: world(2.0),
            alpha: 0.375,
        })
        .collect();
    round_trip(
        &mut encoder,
        &mut decoder,
        &Update {
            scene: 1,
            revision: 9,
            changes,
        },
    );
}

#[test]
fn remove_round_trips() {
    let places = vec![Place::Item(0), Place::Item(1_000_000), Place::Mask(3, 4)];
    let update = Update {
        scene: u64::MAX,
        revision: 1,
        changes: vec![Change::Remove { places }],
    };
    round_trip(&mut Encoder::default(), &mut Decoder::default(), &update);
}

#[test]
fn a_moving_leaf_costs_its_place_matrix_and_alpha() {
    let (mut encoder, mut decoder) = (Encoder::default(), Decoder::default());
    let leaf = every_leaf_kind().remove(2); // a lit mesh with textures and a shader
    let first = Update {
        scene: 1,
        revision: 1,
        changes: vec![Change::Reset(FlatScene {
            items: vec![item(leaf.clone(), 0, -1)],
            ..FlatScene::default()
        })],
    };
    let whole = round_trip(&mut encoder, &mut decoder, &first);
    let moved = Update {
        scene: 1,
        revision: 2,
        changes: vec![Change::Set {
            place: Place::Item(0),
            node: leaf,
            world: world(5.0),
            alpha: 0.5,
        }],
    };
    let set = round_trip(&mut encoder, &mut decoder, &moved);
    // Place, matrix (16 f64) and alpha, plus the node's own uid, transform
    // and alpha and references to its values already sent.
    assert!(set < 260, "a Set of a moving leaf took {set} bytes");
    assert!(set < whole, "{set} vs {whole}");
}

#[test]
fn a_value_forgotten_by_both_sides_is_sent_again() {
    let (mut encoder, mut decoder) = (Encoder::default(), Decoder::default());
    let leaf = shape2d(1);
    let set = |revision| Update {
        scene: 1,
        revision,
        changes: vec![Change::Set {
            place: Place::Item(0),
            node: leaf.clone(),
            world: world(0.0),
            alpha: 1.0,
        }],
    };
    let whole = round_trip(&mut encoder, &mut decoder, &set(1));
    let known = round_trip(&mut encoder, &mut decoder, &set(2));
    assert!(known < whole);
    for revision in 0..2 * super::FORGET_AFTER {
        let empty = Update {
            scene: 1,
            revision: revision + 3,
            changes: vec![],
        };
        round_trip(&mut encoder, &mut decoder, &empty);
    }
    assert_eq!(
        round_trip(&mut encoder, &mut decoder, &set(5000)),
        whole + 1
    ); // its revision's varint is a byte longer
}

#[test]
fn bad_bytes_are_an_error_not_a_panic() {
    let bytes = Encoder::default().update(&Update {
        scene: 1,
        revision: 1,
        changes: vec![Change::Reset(scene())],
    });
    for cut in [0, 1, 5, bytes.len() / 2, bytes.len() - 1] {
        assert!(
            Decoder::default().update(&bytes[..cut]).is_err(),
            "cut at {cut}"
        );
    }
    let mut wrong = bytes.clone();
    wrong[0] = 99;
    assert!(matches!(
        Decoder::default().update(&wrong),
        Err(DecodeError::Format(99))
    ));
}

fn camera(z: f64) -> Camera {
    Camera {
        transform: Transform {
            position: DVec3::new(0.0, 0.0, z),
            ..transform()
        },
        frame_height: 8.0,
        field_of_view: if z > 0.0 { Some(0.7) } else { None },
        near: 0.1,
        far: 100.0,
        focus_distance: 10.0,
        aperture: 0.01,
    }
}

#[test]
fn view_settings_round_trip() {
    let settings = ViewSettings {
        camera: camera(10.0),
        camera_views: vec![CameraView {
            uid: 44,
            camera: camera(-3.0),
            width: 4.0,
            height: 2.25,
        }],
        hide_camera_views: true,
        view_aspect: Some(16.0 / 9.0),
        jitter: [0.25, -0.5],
        time: 12.5,
        layer_depth_step: 1e-4,
        exposure: 1.5,
        ambient_color: [0.1, 0.2, 0.3],
        ambient_intensity: 0.15,
        default_lights: false,
        shadows: true,
        shadow_softness: 0.5,
        shadow_samples: 16.0,
        shadow_resolution: 2048,
        shadow_method: ShadowMethod::Pcf,
        shadow_share: 4,
        shadow_index: 3,
    };
    let bytes = encode_view((3840, 2160), &settings);
    assert_eq!(decode_view(&bytes).unwrap(), ((3840, 2160), settings));
}

#[test]
fn the_effects_round_trip() {
    let effects = vec![
        Effect::Bloom(Bloom {
            threshold: 0.75,
            knee: 0.5,
            intensity: 1.25,
            radius: 0.85,
            levels: 6,
        }),
        Effect::Shader(ShaderEffect {
            code: "return color * 0.5;".into(),
            frame_stage: true,
            values: vec![1.0, -2.5],
        }),
    ];
    let bytes = encode_effects(3, &effects);
    let (tone_map, decoded) = decode_effects(&bytes).unwrap();
    assert_eq!(tone_map, 3);
    assert_eq!(decoded, effects);
    assert_eq!(decode_view(&bytes), Err(DecodeError::Message(EFFECTS)));
}
