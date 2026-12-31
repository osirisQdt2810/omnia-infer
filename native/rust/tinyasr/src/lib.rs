//! TinyASR (`upstream/`, Apache-2.0) as omnia-infer's `tinyasr` engine runs it: a whole recording in,
//! the pieces it was decoded in out, each word with its times.

mod recogniser;

#[cfg(feature = "python")]
mod python;

pub use recogniser::{samples_of, Piece, Recogniser};

#[cfg(feature = "python")]
#[pyo3::pymodule]
fn _native(module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    python::register(module)
}
