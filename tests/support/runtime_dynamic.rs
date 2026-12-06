use std::env;
use std::io;
use std::path::{Path, PathBuf};

// CI injects a real shared library path; local runs must set it explicitly.
pub const ENV_TEST_ORT_DYLIB: &str = "OUTLINE_TEST_ORT_DYLIB";

pub fn shared_library_from_env(var: &str) -> io::Result<PathBuf> {
    let path = env::var_os(var).ok_or_else(|| {
        io::Error::other(format!(
            "{var} is not set; this ignored test requires a real ONNX Runtime shared library"
        ))
    })?;
    validate_runtime_path(PathBuf::from(path))
}

pub fn runtime_dylib_from_env() -> io::Result<PathBuf> {
    shared_library_from_env(ENV_TEST_ORT_DYLIB)
}

pub fn assert_tiny_matte_model_runs(model_path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let outline = outline::Outline::new(model_path)
        .with_output_resize_filter(image::imageops::FilterType::Nearest);
    let matte = outline.for_rgb_image(image::RgbImage::new(2, 2))?;
    assert_eq!(matte.raw_matte().as_raw(), &[0, 64, 128, 255]);
    Ok(())
}

fn validate_runtime_path(path: PathBuf) -> io::Result<PathBuf> {
    if !path.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "ONNX Runtime shared library not found at {}",
                path.display()
            ),
        ));
    }

    path.canonicalize().or(Ok(path))
}
