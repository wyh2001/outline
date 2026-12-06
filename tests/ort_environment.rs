#![cfg(feature = "backend-ort")]

mod support;

use image::RgbImage;
use outline::Outline;
use std::sync::Arc;

#[test]
fn application_environment_is_shared_and_released() -> outline::OutlineResult<()> {
    let logger: ort::logging::LoggerFunction = Arc::new(|_, _, _, _, _| {});
    let logger_lifetime = Arc::downgrade(&logger);
    let environment = ort::init().with_logger(logger).build()?;
    let model = support::tiny_matte_model_file();
    let first = Outline::new(model.path()).with_ort_environment(environment.clone());
    let second = Outline::new(model.path()).with_ort_environment(environment);
    let input = RgbImage::new(2, 2);
    let expected_matte = [0, 64, 128, 255];
    assert!(logger_lifetime.upgrade().is_some());

    for original in [first, second] {
        let matte = original.for_rgb_image(input.clone())?;
        assert_eq!(matte.raw_matte().as_raw(), &expected_matte);

        let cloned = original.clone();
        drop(original);
        let matte = cloned.for_rgb_image(input.clone())?;
        assert_eq!(matte.raw_matte().as_raw(), &expected_matte);
    }
    assert!(logger_lifetime.upgrade().is_none());
    Ok(())
}
