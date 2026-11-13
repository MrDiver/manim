//! A view on the wire: its picture's size in pixels and its
//! `ViewSettings` (render/settings.rs), the camera and render settings.
//! A view message stands alone: it uses no stream state.

use super::bytes::{Reader, Writer};
use super::nodes::{transform_read, transform_write};
use super::{end, header, DecodeError, FORMAT, VIEW};
use crate::render::settings::{Camera, CameraView, ShadowMethod, ViewSettings};

/// A view as one message: its picture's `size` (width, height) in pixels
/// and `settings`, in the order of `ViewSettings`'s fields. The Python
/// counterpart is `_core.encode_view(config)`.
pub fn encode_view(size: (u32, u32), settings: &ViewSettings) -> Vec<u8> {
    let mut writer = Writer::default();
    writer.u8(FORMAT);
    writer.u8(VIEW);
    writer.u32(size.0);
    writer.u32(size.1);
    camera_write(&mut writer, &settings.camera);
    writer.list(&settings.camera_views, |writer, view| {
        writer.varint(view.uid);
        camera_write(writer, &view.camera);
        writer.f64(view.width);
        writer.f64(view.height);
    });
    writer.bool(settings.hide_camera_views);
    writer.option_f64(settings.view_aspect);
    writer.f64s(&settings.jitter);
    writer.f64(settings.time);
    writer.f64(settings.layer_depth_step);
    writer.f64(settings.exposure);
    writer.f64s(&settings.ambient_color);
    writer.f64(settings.ambient_intensity);
    writer.bool(settings.default_lights);
    writer.bool(settings.shadows);
    writer.f64(settings.shadow_softness);
    writer.f64(settings.shadow_samples);
    writer.u32(settings.shadow_resolution);
    writer.bool(settings.shadow_method == ShadowMethod::Pcss);
    writer.u32(settings.shadow_share);
    writer.u32(settings.shadow_index);
    writer.bytes
}

/// The size and `ViewSettings` `encode_view` wrote, exactly.
pub fn decode_view(bytes: &[u8]) -> Result<((u32, u32), ViewSettings), DecodeError> {
    let mut reader = Reader::new(bytes);
    header(&mut reader, VIEW)?;
    let size = (reader.u32()?, reader.u32()?);
    let settings = ViewSettings {
        camera: camera_read(&mut reader)?,
        camera_views: reader.list(|reader| {
            Ok(CameraView {
                uid: reader.varint()?,
                camera: camera_read(reader)?,
                width: reader.f64()?,
                height: reader.f64()?,
            })
        })?,
        hide_camera_views: reader.bool()?,
        view_aspect: reader.option_f64()?,
        jitter: reader.f64s()?,
        time: reader.f64()?,
        layer_depth_step: reader.f64()?,
        exposure: reader.f64()?,
        ambient_color: reader.f64s()?,
        ambient_intensity: reader.f64()?,
        default_lights: reader.bool()?,
        shadows: reader.bool()?,
        shadow_softness: reader.f64()?,
        shadow_samples: reader.f64()?,
        shadow_resolution: reader.u32()?,
        shadow_method: if reader.bool()? { ShadowMethod::Pcss } else { ShadowMethod::Pcf },
        shadow_share: reader.u32()?,
        shadow_index: reader.u32()?,
    };
    end(&reader)?;
    Ok((size, settings))
}

fn camera_write(writer: &mut Writer, camera: &Camera) {
    transform_write(writer, &camera.transform);
    writer.f64(camera.frame_height);
    writer.option_f64(camera.field_of_view);
    writer.f64(camera.near);
    writer.f64(camera.far);
    writer.f64(camera.focus_distance);
    writer.f64(camera.aperture);
}

fn camera_read(reader: &mut Reader) -> Result<Camera, DecodeError> {
    Ok(Camera {
        transform: transform_read(reader)?,
        frame_height: reader.f64()?,
        field_of_view: reader.option_f64()?,
        near: reader.f64()?,
        far: reader.f64()?,
        focus_distance: reader.f64()?,
        aperture: reader.f64()?,
    })
}
