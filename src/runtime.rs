//! ONNX Runtime linkage and loading helpers exposed by `outline-core`.
//!
//! By default, `outline-core` enables `backend-ort` and `ort-download-binaries`, so `ort`
//! downloads a prebuilt ONNX Runtime package for supported targets. Alternative strategies can be
//! selected with crate features or build environment variables.

use std::sync::{Mutex, MutexGuard, PoisonError};

use ort::environment::Environment;

// ort allows only one environment per process (even after being dropped).
static ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);

/// Returns the ONNX Runtime environment, creating it if needed.
pub(crate) fn environment() -> crate::OutlineResult<Environment> {
    let mut cached = lock_environment();
    if let Some(env) = cached.as_ref() {
        return Ok(env.clone());
    }
    let env = ort::init().build()?;
    *cached = Some(env.clone());
    Ok(env)
}

/// Locks the environment cache and returns a guard to it.
fn lock_environment() -> MutexGuard<'static, Option<Environment>> {
    ENVIRONMENT.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Runtime environment variable used by `ort` to locate a specific ONNX Runtime shared library
/// when `ort-load-dynamic` is enabled.
pub const ENV_ORT_DYLIB_PATH: &str = "ORT_DYLIB_PATH";

/// Build-time environment variable used by `ort-sys` to locate a custom ONNX Runtime build.
pub const ENV_ORT_LIB_LOCATION: &str = "ORT_LIB_LOCATION";

/// Build-time environment variable that prefers dynamic linking when `ENV_ORT_LIB_LOCATION` points
/// at a directory containing shared libraries.
pub const ENV_ORT_PREFER_DYNAMIC_LINK: &str = "ORT_PREFER_DYNAMIC_LINK";

/// Initialize ONNX Runtime from a specific shared library file.
///
/// This is available when the `ort-load-dynamic` feature is enabled and must be called before any
/// other `outline` APIs are used for the loaded runtime to take effect.
///
/// ```no_run
/// # #[cfg(feature = "ort-load-dynamic")]
/// # fn main() -> outline::OutlineResult<()> {
/// let lib_path = std::env::current_exe()?.parent().unwrap().join(std::env::consts::DLL_PREFIX.to_owned() + "onnxruntime" + std::env::consts::DLL_SUFFIX);
/// outline::runtime::init_onnx_runtime_from(&lib_path)?;
/// # Ok(())
/// # }
/// # #[cfg(not(feature = "ort-load-dynamic"))]
/// # fn main() {}
/// ```
#[cfg(feature = "ort-load-dynamic")]
#[cfg_attr(docsrs, doc(cfg(feature = "ort-load-dynamic")))]
pub fn init_onnx_runtime_from(path: impl AsRef<std::path::Path>) -> crate::OutlineResult<()> {
    let mut cached = lock_environment();
    if cached.is_some() {
        return Err(crate::OutlineError::OrtEnvironmentAlreadyInitialized);
    }
    *cached = Some(ort::init_from(path)?.build()?);
    Ok(())
}
