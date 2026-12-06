#![cfg(feature = "ort-load-dynamic")]

#[path = "support/runtime_dynamic.rs"]
mod runtime_dynamic;
mod support;

#[ignore = "requires OUTLINE_TEST_ORT_DYLIB=/path/to/libonnxruntime.{dylib,so,dll}"]
#[test]
fn tiny_matte_model_runs_with_runtime_init() -> Result<(), Box<dyn std::error::Error>> {
    let runtime_path = runtime_dynamic::runtime_dylib_from_env()?;
    let model = support::tiny_matte_model_file();

    outline::runtime::init_onnx_runtime_from(&runtime_path)?;
    let error = outline::runtime::init_onnx_runtime_from(&runtime_path)
        .expect_err("explicit initialization should reject a second call");
    assert!(
        matches!(
            error,
            outline::OutlineError::OrtEnvironmentAlreadyInitialized
        ),
        "expected an already-initialized error, got {error:?}"
    );

    runtime_dynamic::assert_tiny_matte_model_runs(model.path())?;
    Ok(())
}
