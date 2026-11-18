//! The WebGL2 renderer drawn natively, on OpenGL through wgpu's GL
//! backend (what it runs on in a browser, minus WebGL2's own limits, which
//! the device is opened with): the browser renderer's recorded streams
//! (tests/browser/*.wire, as the test page draws them) drawn and compared
//! with the native renderer's pictures of them (tests/browser/*.png). It
//! runs without a browser and prints wgpu's GL errors, which a page keeps
//! to itself. Skipped where there is no OpenGL adapter.

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use crate::composite::frames::{PipelineOptions, RenderPipeline, SubFrame, View, ViewSource};
    use crate::composite::output::PixelFormat;
    use crate::gpu::device::Gpu;
    use crate::render::settings::ViewSettings;
    use crate::webgl::GlRenderer;
    use crate::wire::{decode_effects, decode_view, Decoder};
    use crate::world::Update;

    /// wgpu's warnings and errors on stderr.
    struct Stderr;
    impl log::Log for Stderr {
        fn enabled(&self, metadata: &log::Metadata) -> bool {
            metadata.level() <= log::Level::Warn
        }
        fn log(&self, record: &log::Record) {
            if self.enabled(record.metadata()) {
                eprintln!("{} {}: {}", record.level(), record.target(), record.args());
            }
        }
        fn flush(&self) {}
    }

    fn fixtures() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/browser")
    }

    /// The stream's messages: a u32 length, then that many bytes.
    fn messages(bytes: &[u8]) -> Vec<&[u8]> {
        let mut result = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            let length = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
            result.push(&bytes[at + 4..at + 4 + length]);
            at += 4 + length;
        }
        result
    }

    /// Per view of a SceneUpdate: its settings (maybe none) and update.
    type ViewBytes<'a> = Vec<(&'a [u8], &'a [u8])>;

    /// A SceneUpdate as drawing.js reads it: whether it starts a stream,
    /// and per view its settings and update.
    fn scene_update(bytes: &[u8]) -> (bool, ViewBytes<'_>) {
        assert_eq!(bytes[0], 1, "a SceneUpdate");
        let mut at = 1;
        at += 1 + bytes[at] as usize; // the output's name
        let start = bytes[at] != 0;
        let count = bytes[at + 1];
        at += 2;
        let mut take = || {
            let length = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
            at += 4 + length;
            &bytes[at - length..at]
        };
        let views = (0..count).map(|_| (take(), take())).collect();
        (start, views)
    }

    /// The last frame of stream `name`, drawn `size` pixels by the WebGL2
    /// renderer on OpenGL, as RGBA bytes; None without an OpenGL adapter.
    fn draw(name: &str, size: (u32, u32)) -> Option<Vec<u8>> {
        // Mesa's OpenGL where it is installed: NVIDIA's own OpenGL ES
        // rejects the vector pass ("program texture usage"), which browsers,
        // translating through ANGLE, do not (open in
        // .scratch/webgl-preview/issues/01).
        let mesa = Path::new("/usr/share/glvnd/egl_vendor.d/50_mesa.json");
        if mesa.exists() && std::env::var_os("__EGL_VENDOR_LIBRARY_FILENAMES").is_none() {
            // SAFETY: set before any thread of this test reads the environment.
            unsafe { std::env::set_var("__EGL_VENDOR_LIBRARY_FILENAMES", mesa) };
        }
        let _ = log::set_logger(&Stderr).map(|()| log::set_max_level(log::LevelFilter::Warn));
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::GL;
        // The WebGL2 renderer draws nothing indirectly; checking indirect
        // draws needs compute shaders, which GL 3.3 lacks.
        descriptor
            .flags
            .remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
        let instance = wgpu::Instance::new(descriptor);
        let gpu = match pollster::block_on(Gpu::open_on(
            &instance,
            wgpu::PowerPreference::LowPower,
            None,
        )) {
            Ok(gpu) => gpu,
            Err(error) => {
                eprintln!("no OpenGL device: {error}");
                return None;
            }
        };
        let stream = std::fs::read(fixtures().join(format!("{name}.wire"))).unwrap();
        let messages = messages(&stream);
        let (tone_map, effects) = decode_effects(messages[0]).unwrap();
        let mut pipeline = RenderPipeline::<GlRenderer>::with_gpu(
            Arc::new(gpu),
            PipelineOptions {
                width: size.0,
                height: size.1,
                samples: 4,
                shadow_resolution: 2048,
                background: [0.0, 0.0, 0.0, 1.0],
                tone_map,
                effects,
                in_flight: 1,
                profile: false,
                pixel_format: PixelFormat::Rgba,
                page_bytes: None,
                gpu: wgpu::PowerPreference::LowPower,
            },
        )
        .unwrap();
        let mut decoder = Decoder::default();
        let mut views: Vec<(u64, Option<ViewSettings>)> = Vec::new();
        let mut last = None;
        for message in &messages[1..] {
            let (start, updates) = scene_update(message);
            if start {
                decoder = Decoder::default();
                views.clear();
            }
            views.resize_with(updates.len(), || (0, None));
            for (index, (view, update)) in updates.into_iter().enumerate() {
                if !view.is_empty() {
                    views[index].1 = Some(decode_view(view).unwrap().1);
                }
                let update = decoder.update(update).unwrap();
                views[index].0 = update.scene;
                pipeline.apply(update).unwrap();
            }
            // Drawn after every update, as the page draws.
            {
                let frame = views
                    .iter()
                    .map(|(scene, settings)| View {
                        source: ViewSource::Scene(Update {
                            scene: *scene,
                            revision: pipeline.revision(*scene).unwrap_or_default(),
                            changes: Vec::new(),
                        }),
                        settings: settings.clone().expect("every view had settings"),
                    })
                    .collect();
                pipeline
                    .render(
                        0,
                        vec![SubFrame {
                            weight: 1.0,
                            views: frame,
                        }],
                    )
                    .unwrap();
                if let Some((_, pixels)) = pipeline.finished(true).unwrap().pop() {
                    last = Some(pixels);
                }
            }
        }
        let views = views
            .into_iter()
            .map(|(scene, settings)| View {
                source: ViewSource::Scene(Update {
                    scene,
                    revision: pipeline.revision(scene).unwrap_or_default(),
                    changes: Vec::new(),
                }),
                settings: settings.expect("every view had settings"),
            })
            .collect();
        pipeline
            .render(0, vec![SubFrame { weight: 1.0, views }])
            .unwrap();
        let pixels = pipeline
            .finished(true)
            .unwrap()
            .pop()
            .map(|(_, pixels)| pixels)
            .or(last);
        Some(pixels.expect("a frame"))
    }

    fn read_png(path: &Path) -> Vec<u8> {
        let decoder = png::Decoder::new(std::fs::File::open(path).unwrap());
        let mut reader = decoder.read_info().unwrap();
        let mut pixels = vec![0; reader.output_buffer_size()];
        let info = reader.next_frame(&mut pixels).unwrap();
        pixels.truncate(info.buffer_size());
        match info.color_type {
            png::ColorType::Rgba => pixels,
            png::ColorType::Rgb => pixels
                .chunks(3)
                .flat_map(|p| [p[0], p[1], p[2], 255])
                .collect(),
            other => panic!("{other:?}"),
        }
    }

    fn write_png(path: &Path, size: (u32, u32), pixels: &[u8]) {
        let file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        let mut encoder = png::Encoder::new(file, size.0, size.1);
        encoder.set_color(png::ColorType::Rgba);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(pixels)
            .unwrap();
    }

    /// The mean difference per pixel (largest channel) and the share of
    /// pixels that differ by more than 32.
    fn compare(name: &str) -> Option<(f64, f64)> {
        let size = (640, 360);
        let drawn = draw(name, size)?;
        let out = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("target/webgl_{name}.png"));
        write_png(&out, size, &drawn);
        let native = read_png(&fixtures().join(format!("{name}_640x360.png")));
        let differences: Vec<u8> = drawn
            .chunks(4)
            .zip(native.chunks(4))
            .map(|(a, b)| (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap())
            .collect();
        let mean = differences.iter().map(|&d| d as f64).sum::<f64>() / differences.len() as f64;
        let far = differences.iter().filter(|&&d| d > 32).count() as f64 / differences.len() as f64;
        eprintln!("{name}: mean {mean:.2}, far {far:.4} ({})", out.display());
        Some((mean, far))
    }

    #[test]
    fn the_webgl2_renderer_draws_the_recorded_streams_like_the_native_one() {
        for name in ["two_views", "lazy_lists", "bloom"] {
            let Some((mean, far)) = compare(name) else {
                eprintln!("no OpenGL adapter: skipped");
                return;
            };
            // One sample per pixel against the native MSAA: edges differ.
            assert!(mean < 2.0 && far < 0.02, "{name}: mean {mean}, far {far}");
        }
    }
}
