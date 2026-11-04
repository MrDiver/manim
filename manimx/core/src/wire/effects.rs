//! A project's effects on the wire: the `ToneMapOperator` and the image
//! effects in chain order (`Bloom`, `ShaderEffect`), what a pipeline is
//! made with (`PipelineOptions::tone_map`, `effects`). The Python side
//! is `_core.encode_effects`, which takes what `CoreFramePipeline` gives
//! the native pipeline; a page creates its `BrowserRenderer` with the
//! bytes, so it draws what the port's pictures show. Like a view message
//! it stands alone: it uses no stream state.

use super::bytes::{Reader, Writer};
use super::{end, header, DecodeError, EFFECTS, FORMAT};
use crate::composite::effects::{Bloom, Effect, ShaderEffect};

/// The tag of a `Bloom` in the list.
const BLOOM: u8 = 0;
/// The tag of a `ShaderEffect` in the list.
const SHADER: u8 = 1;

/// `tone_map` (a `ToneMapOperator` value) and `effects`, in chain order,
/// as one message.
pub fn encode_effects(tone_map: u32, effects: &[Effect]) -> Vec<u8> {
    let mut writer = Writer::default();
    writer.u8(FORMAT);
    writer.u8(EFFECTS);
    writer.u32(tone_map);
    writer.list(effects, |writer, effect| match effect {
        Effect::Bloom(bloom) => {
            writer.u8(BLOOM);
            writer.f32(bloom.threshold);
            writer.f32(bloom.knee);
            writer.f32(bloom.intensity);
            writer.f32(bloom.radius);
            writer.u32(bloom.levels);
        }
        Effect::Shader(shader) => {
            writer.u8(SHADER);
            writer.varint(shader.code.len() as u64);
            writer.bytes.extend_from_slice(shader.code.as_bytes());
            writer.bool(shader.frame_stage);
            writer.list(&shader.values, |writer, value| writer.f32(*value));
        }
    });
    writer.bytes
}

/// The tone map operator and the effects `encode_effects` wrote.
pub fn decode_effects(bytes: &[u8]) -> Result<(u32, Vec<Effect>), DecodeError> {
    let mut reader = Reader::new(bytes);
    header(&mut reader, EFFECTS)?;
    let tone_map = reader.u32()?;
    let effects = reader.list(|reader| match reader.u8()? {
        BLOOM => Ok(Effect::Bloom(Bloom {
            threshold: reader.f32()?,
            knee: reader.f32()?,
            intensity: reader.f32()?,
            radius: reader.f32()?,
            levels: reader.u32()?,
        })),
        SHADER => {
            let length = reader.usize()?;
            let code = String::from_utf8(reader.bytes(length)?).map_err(|_| DecodeError::Text)?;
            Ok(Effect::Shader(ShaderEffect {
                code,
                frame_stage: reader.bool()?,
                values: reader.list(|reader| reader.f32())?,
            }))
        }
        other => Err(DecodeError::Tag(other)),
    })?;
    end(&reader)?;
    Ok((tone_map, effects))
}
