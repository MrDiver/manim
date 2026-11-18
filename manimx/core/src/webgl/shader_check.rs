//! A check that the WebGL2 renderer's shaders compile for WebGL2: each is
//! expanded, validated with what WebGL2 can do, and written as GLSL ES
//! 3.00 for every entry point, as wgpu does in a browser. It runs
//! natively (`cargo test`), so a change to a shared shader that breaks
//! the WebGL2 renderer fails here, not in a page.

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use wgpu::naga;

    use crate::gpu::shaders;

    fn expand(name: &str, included: &mut HashSet<String>) -> String {
        included.insert(name.to_string());
        let mut out = String::new();
        for line in shaders::source(name).unwrap().lines() {
            match line
                .trim_end()
                .strip_prefix("#include \"")
                .and_then(|rest| rest.strip_suffix('"'))
            {
                Some(name) if included.contains(name) => {}
                Some(name) => out.push_str(&expand(name, included)),
                None => out.push_str(line),
            }
            out.push('\n');
        }
        out
    }

    fn check(name: &str, replacements: &[(&str, &str)]) {
        let mut code = expand(name, &mut HashSet::new());
        for (old, new) in replacements {
            code = code.replace(old, new);
        }
        let module = naga::front::wgsl::parse_str(&code)
            .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(&code)));
        // What wgpu's GL backend allows under WebGL2 (no storage, no sample
        // index, no noperspective, no multisampled reads).
        let capabilities = naga::valid::Capabilities::empty();
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
            .validate(&module)
            .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(&code)));
        for entry in &module.entry_points {
            let options = naga::back::glsl::Options {
                version: naga::back::glsl::Version::Embedded {
                    version: 300,
                    is_webgl: true,
                },
                ..Default::default()
            };
            let pipeline = naga::back::glsl::PipelineOptions {
                shader_stage: entry.stage,
                entry_point: entry.name.clone(),
                multiview: None,
            };
            let mut glsl = String::new();
            let mut writer = naga::back::glsl::Writer::new(
                &mut glsl,
                &module,
                &info,
                &options,
                &pipeline,
                naga::proc::BoundsCheckPolicies::default(),
            )
            .unwrap_or_else(|error| panic!("{name} {}: {error}", entry.name));
            writer
                .write()
                .unwrap_or_else(|error| panic!("{name} {}: {error}", entry.name));
        }
    }

    #[test]
    fn the_webgl2_shaders_compile_for_webgl2() {
        for name in [
            "webgl/vector.wgsl",
            "webgl/mesh.wgsl",
            "webgl/deferred_lighting.wgsl",
        ] {
            check(name, &[]);
        }
    }

    /// The compositor's shaders, which the WebGL2 renderer uses as they
    /// are, made for one sample as the fullscreen passes make them
    /// (gpu/fullscreen.rs).
    #[test]
    fn the_compositing_shaders_compile_for_webgl2() {
        let one_sample = [
            (
                "const DEPTH_SAMPLES: i32 = 4;",
                "const DEPTH_SAMPLES: i32 = 1;",
            ),
            ("texture_depth_multisampled_2d", "texture_depth_2d"),
            ("texture_multisampled_2d<f32>", "texture_2d<f32>"),
        ];
        for name in [
            "composite.wgsl",
            "bloom.wgsl",
            "depth_of_field.wgsl",
            "depth_of_field_tiles.wgsl",
            "view_distance.wgsl",
            "finalize.wgsl",
        ] {
            check(name, &one_sample);
        }
    }
}
