#![cfg(feature = "pjrt")]

use tenferro_xla::{PjrtSession, TENFERRO_PJRT_PLUGIN_ENV};

const MLIR: &str = r#"
module @serialize_roundtrip {
  func.func public @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %p = stablehlo.multiply %x, %y : tensor<4xf32>
    %s = stablehlo.sine %p : tensor<4xf32>
    %r = stablehlo.add %s, %x : tensor<4xf32>
    return %r : tensor<4xf32>
  }
}
"#;

/// A program loaded from its serialized bytes runs and gives the same bits
/// as the compiled one; the device model is reported.
#[test]
fn pjrt_program_survives_serialize_and_load_when_configured() {
    let _guard = super::pjrt_env_lock();
    let Some(path) = std::env::var_os(TENFERRO_PJRT_PLUGIN_ENV).filter(|p| !p.is_empty()) else {
        eprintln!("skipping PJRT serialize check; set {TENFERRO_PJRT_PLUGIN_ENV}");
        return;
    };
    let session = PjrtSession::open(path).unwrap();
    assert!(session.device_kind().is_some_and(|k| !k.is_empty()));
    assert!(session.num_devices() >= 1);
    assert!(session.plugin_path().exists());

    let compiled = session.compile(MLIR).unwrap();
    let bytes = compiled.serialize().unwrap();
    let loaded = session.deserialize(&bytes).unwrap();
    assert_eq!(loaded.num_outputs(), 1);

    let x = session.upload(&[4], &[0.5_f32, -1.25, 2.0, 3.5]).unwrap();
    let y = session
        .upload(&[4], &[1.5_f32, 0.75, -2.25, 0.125])
        .unwrap();
    let a: Vec<f32> = compiled.execute(&[&x, &y]).unwrap()[0].to_vec().unwrap();
    let b: Vec<f32> = loaded.execute(&[&x, &y]).unwrap()[0].to_vec().unwrap();
    assert_eq!(
        a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let expected: Vec<f32> = [0.5_f32, -1.25, 2.0, 3.5]
        .iter()
        .zip([1.5_f32, 0.75, -2.25, 0.125])
        .map(|(x, y)| (x * y).sin() + x)
        .collect();
    for (got, want) in b.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-6, "{got} vs {want}");
    }

    // garbage is rejected, not loaded
    assert!(session.deserialize(&bytes[..bytes.len() / 2]).is_err());
}

/// The device's allocator statistics and the compiled memory of a program
/// are reported (when the plugin offers them) and are plausible.
#[test]
fn pjrt_reports_device_and_compiled_memory_when_configured() {
    let _guard = super::pjrt_env_lock();
    let Some(path) = std::env::var_os(TENFERRO_PJRT_PLUGIN_ENV).filter(|p| !p.is_empty()) else {
        eprintln!("skipping PJRT memory check; set {TENFERRO_PJRT_PLUGIN_ENV}");
        return;
    };
    let session = PjrtSession::open(path).unwrap();
    if let Some(device) = session.device_memory() {
        if let Some(limit) = device.bytes_limit {
            assert!(device.bytes_in_use <= limit);
        }
    }
    let compiled = session.compile(MLIR).unwrap();
    if let Some(memory) = compiled.compiled_memory().unwrap() {
        eprintln!("{memory:?}");
        // two f32[4] arguments
        assert_eq!(memory.argument_bytes, 32);
        assert!(memory.output_bytes >= 16);
        assert!(memory.total_bytes() >= 48);
    }
}
