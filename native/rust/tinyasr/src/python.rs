//! The `omnia_infer_tinyasr._native` bindings: the class `Recogniser`. A recording crosses as the
//! bytes of its float32 samples, a word as `(text, start, end, joined)`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::recogniser::{samples_of, Recogniser};

/// `joined`: written without a space before it.
type HeardWord = (String, f32, f32, bool);

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRecogniser>()
}

#[pyclass(name = "Recogniser", module = "omnia_infer_tinyasr", frozen)]
struct PyRecogniser {
    inner: Recogniser,
}

#[pymethods]
impl PyRecogniser {
    #[new]
    fn new(py: Python<'_>, asr: &[u8], vad: &[u8], threads: usize) -> PyResult<Self> {
        py.detach(|| Recogniser::load(asr, vad, threads))
            .map(|inner| Self { inner })
            .map_err(PyValueError::new_err)
    }

    #[getter]
    fn languages(&self) -> Vec<String> {
        self.inner.languages()
    }

    fn transcribe(
        &self,
        py: Python<'_>,
        samples: &[u8],
        language: &str,
        context: &str,
    ) -> PyResult<Vec<Vec<HeardWord>>> {
        let samples = samples_of(samples)
            .ok_or_else(|| PyValueError::new_err("samples are the bytes of float32 values"))?;
        let pieces = py
            .detach(|| self.inner.transcribe(&samples, language, context))
            .map_err(PyValueError::new_err)?;
        Ok(pieces
            .into_iter()
            .map(|piece| {
                piece
                    .into_iter()
                    .map(|word| (word.text, word.start, word.end, word.join))
                    .collect()
            })
            .collect())
    }
}
