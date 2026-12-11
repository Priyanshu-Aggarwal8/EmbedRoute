use std::fs;
use std::path::Path;

#[test]
fn all_wgsl_shaders_compile_to_spirv_msl_and_hlsl() {
    let shader_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders");
    let mut count = 0;

    for entry in fs::read_dir(&shader_dir).expect("shader directory exists") {
        let path = entry.expect("readable entry").path();
        if path.extension().and_then(|s| s.to_str()) != Some("wgsl") {
            continue;
        }
        count += 1;
        let source = fs::read_to_string(&path).expect("readable wgsl");
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("wgsl parse failed for {}: {e:?}", path.display()));
        let caps = if source.contains("enable f16;") {
            naga::valid::Capabilities::SHADER_FLOAT16
        } else {
            naga::valid::Capabilities::empty()
        };
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
            .validate(&module)
            .unwrap_or_else(|e| panic!("naga validation failed for {}: {e:?}", path.display()));

        let spv =
            naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
                .unwrap_or_else(|e| panic!("spirv compile failed for {}: {e:?}", path.display()));
        assert!(!spv.is_empty());

        let (msl, _) = naga::back::msl::write_string(
            &module,
            &info,
            &naga::back::msl::Options::default(),
            &naga::back::msl::PipelineOptions::default(),
        )
        .unwrap_or_else(|e| panic!("msl compile failed for {}: {e:?}", path.display()));
        assert!(!msl.is_empty());

        let mut hlsl = String::new();
        let hlsl_options = naga::back::hlsl::Options::default();
        let hlsl_pipeline = naga::back::hlsl::PipelineOptions::default();
        naga::back::hlsl::Writer::new(&mut hlsl, &hlsl_options, &hlsl_pipeline)
            .write(&module, &info, None)
            .unwrap_or_else(|e| panic!("hlsl compile failed for {}: {e:?}", path.display()));
        assert!(!hlsl.is_empty());
    }

    assert!(count > 0, "expected at least one .wgsl shader");
}
