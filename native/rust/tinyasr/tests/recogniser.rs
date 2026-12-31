//! What can be said of the recogniser without a model: the samples it is given, and files that are
//! none. The wheel's own check with a real model is the engine's.

use omnia_tinyasr::{samples_of, Recogniser};

#[test]
fn samples_are_little_endian_floats() {
    let bytes: Vec<u8> = [0.0f32, 1.0, -0.5]
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect();
    assert_eq!(samples_of(&bytes), Some(vec![0.0, 1.0, -0.5]));
    assert_eq!(samples_of(&[]), Some(vec![]));
}

#[test]
fn half_a_sample_is_refused() {
    assert_eq!(samples_of(&[0, 0, 128]), None);
}

#[test]
fn files_that_are_no_model_are_an_error_never_a_crash() {
    for junk in [&b""[..], &b"TZF7"[..], &[0u8; 4096][..]] {
        assert!(Recogniser::load(junk, junk, 1).is_err());
    }
}
