//! omnia-infer's KV block keys and prefix index (docs/architecture.md D43): `keys` (the kv.v1
//! chained keys), `index` (what each replica run holds) and `keyer` (an agent's engine hash ->
//! key map). The `python` feature adds the `omnia_infer_kv._native` module (`python`).

pub mod index;
pub mod keyer;
pub mod keys;

#[cfg(feature = "python")]
mod python;

#[cfg(feature = "python")]
use pyo3::prelude::*;

/// The `omnia_infer_kv._native` extension module.
#[cfg(feature = "python")]
#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    python::register(module)
}
