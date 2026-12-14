//! The `omnia_infer_kv._native` bindings: `keys_of`, `packed_of` and `seed` over the kv.v1
//! keys, and the `KvIndex` and `EngineKeyer` classes. Keys cross as `bytes` (8 big-endian bytes
//! each) or as a list or tuple of ints; token ids as an `array('I')` (or any buffer of uint32)
//! or a list or tuple of ints, the chain ending before the first block holding an id that is
//! not a uint32 (or is a bool), exactly as the pure-Python oracle reads them.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyInt, PyList, PyString, PyTuple};

use crate::index::Index;
use crate::keyer::EngineKeyer;
use crate::keys;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(seed, module)?)?;
    module.add_function(wrap_pyfunction!(keys_of, module)?)?;
    module.add_function(wrap_pyfunction!(packed_of, module)?)?;
    module.add_class::<KvIndex>()?;
    module.add_class::<PyEngineKeyer>()?;
    module.add("MAX_BLOCKS", keys::MAX_BLOCKS)?;
    Ok(())
}

/// The leading uint32 ids of `tokens` (at most `limit`), stopping at the first that is not one.
/// `strict`: only an int that is not a bool is an id (`BlockKeys.of`); else anything
/// `struct.pack("I")` takes (`BlockKeys.chain`, the agent's keyer).
fn token_ids(tokens: &Bound<'_, PyAny>, limit: usize, strict: bool) -> PyResult<Vec<u32>> {
    if let Ok(list) = tokens.cast::<PyList>() {
        return Ok(ids_of(list.iter().take(limit), strict));
    }
    if let Ok(tuple) = tokens.cast::<PyTuple>() {
        return Ok(ids_of(tuple.iter().take(limit), strict));
    }
    // An array('I'): its items in native byte order (the buffer protocol is not in the
    // limited API before 3.11, so its bytes are asked for).
    if tokens.getattr("itemsize")?.extract::<usize>()? != 4 {
        return Err(PyValueError::new_err("token ids are an array of uint32"));
    }
    let data = tokens.call_method0("tobytes")?;
    let data = data.cast::<PyBytes>()?.as_bytes();
    Ok(data
        .as_chunks::<4>()
        .0
        .iter()
        .take(limit)
        .map(|chunk| u32::from_ne_bytes(*chunk))
        .collect())
}

fn ids_of<'py>(items: impl Iterator<Item = Bound<'py, PyAny>>, strict: bool) -> Vec<u32> {
    items
        .map_while(|item| {
            if strict && (item.is_instance_of::<PyBool>() || !item.is_instance_of::<PyInt>()) {
                return None;
            }
            item.extract::<u32>().ok()
        })
        .collect()
}

/// Keys given as `bytes` (8 big-endian bytes each) or a sequence of ints.
fn key_list(blocks: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    if let Ok(data) = blocks.cast::<PyBytes>() {
        return Ok(keys::unpack(data.as_bytes()));
    }
    if let Ok(list) = blocks.cast::<PyList>() {
        return list.iter().map(|key| key.extract::<u64>()).collect();
    }
    if let Ok(tuple) = blocks.cast::<PyTuple>() {
        return tuple.iter().map(|key| key.extract::<u64>()).collect();
    }
    blocks
        .try_iter()?
        .map(|key| key?.extract::<u64>())
        .collect()
}

fn medium_of(medium: u8) -> PyResult<u8> {
    if medium > 7 {
        return Err(PyValueError::new_err(format!(
            "a kv.v1 medium is 0 to 3, not {medium}"
        )));
    }
    Ok(medium)
}

/// The chain's start for `model` (its UTF-8 bytes) at `block_tokens` tokens a block.
#[pyfunction]
fn seed(model: &[u8], block_tokens: u64) -> u64 {
    keys::seed(model, block_tokens)
}

/// The keys of `tokens`' leading full blocks (at most `max_blocks`), as a tuple of ints.
#[pyfunction]
#[pyo3(signature = (model, block_tokens, tokens, max_blocks = keys::MAX_BLOCKS))]
fn keys_of<'py>(
    py: Python<'py>,
    model: &[u8],
    block_tokens: u32,
    tokens: &Bound<'py, PyAny>,
    max_blocks: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let found = keyed(model, block_tokens, tokens, max_blocks)?;
    PyTuple::new(py, found)
}

/// :func:`keys_of` packed: 8 big-endian bytes a key.
#[pyfunction]
#[pyo3(signature = (model, block_tokens, tokens, max_blocks = keys::MAX_BLOCKS))]
fn packed_of<'py>(
    py: Python<'py>,
    model: &[u8],
    block_tokens: u32,
    tokens: &Bound<'py, PyAny>,
    max_blocks: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let found = keyed(model, block_tokens, tokens, max_blocks)?;
    Ok(PyBytes::new(py, &keys::pack(&found)))
}

fn keyed(
    model: &[u8],
    block_tokens: u32,
    tokens: &Bound<'_, PyAny>,
    max_blocks: usize,
) -> PyResult<Vec<u64>> {
    if block_tokens == 0 {
        return Ok(Vec::new());
    }
    let limit = (block_tokens as usize).saturating_mul(max_blocks);
    let ids = token_ids(tokens, limit, true)?;
    Ok(keys::keys_of(model, block_tokens, &ids, max_blocks))
}

/// One pool's runs: what each replica run's engine holds. Never reads a clock: `now` is given.
#[pyclass(module = "omnia_infer_kv._native")]
pub struct KvIndex {
    index: Index,
}

#[pymethods]
impl KvIndex {
    #[new]
    #[pyo3(signature = (capacity = 131_072, speculative_capacity = 16_384, speculative_seconds = 10.0))]
    fn new(capacity: usize, speculative_capacity: usize, speculative_seconds: f64) -> Self {
        KvIndex {
            index: Index::new(capacity, speculative_capacity, speculative_seconds),
        }
    }

    fn __len__(&self) -> usize {
        self.index.len()
    }

    fn reset(&mut self, key: &str, block_tokens: u32) {
        self.index.reset(key, block_tokens);
    }

    #[pyo3(signature = (key, blocks, medium, block_tokens = 0))]
    fn stored(
        &mut self,
        key: &str,
        blocks: &Bound<'_, PyAny>,
        medium: u8,
        block_tokens: u32,
    ) -> PyResult<()> {
        let medium = medium_of(medium)?;
        self.index
            .stored(key, &key_list(blocks)?, medium, block_tokens);
        Ok(())
    }

    fn removed(&mut self, key: &str, blocks: &Bound<'_, PyAny>, medium: u8) -> PyResult<()> {
        let medium = medium_of(medium)?;
        self.index.removed(key, &key_list(blocks)?, medium);
        Ok(())
    }

    fn cleared(&mut self, key: &str) {
        self.index.cleared(key);
    }

    fn speculate(&mut self, key: &str, blocks: &Bound<'_, PyAny>, now: f64) -> PyResult<()> {
        self.index.speculate(key, &key_list(blocks)?, now);
        Ok(())
    }

    fn run(&self, key: &str, blocks: &Bound<'_, PyAny>, now: f64) -> PyResult<(u32, f64)> {
        Ok(self.index.run(key, &key_list(blocks)?, now))
    }

    fn live(&self, keys: Vec<String>) -> bool {
        self.index.live(&keys)
    }

    fn any_live(&self) -> bool {
        self.index.any_live()
    }

    fn stream(&self, key: &str) -> Option<u32> {
        self.index.stream(key)
    }

    fn size_of(&self, key: &str) -> u32 {
        self.index.size_of(key)
    }

    fn retain(&mut self, keys: Vec<String>) {
        self.index.retain(&keys);
    }

    /// ``(held [(key, media)], speculative [(key, expiry)], live, block_tokens)``, oldest
    /// first; None for an unknown run.
    #[allow(clippy::type_complexity)]
    fn snapshot(&self, key: &str) -> Option<(Vec<(u64, u8)>, Vec<(u64, f64)>, bool, u32)> {
        self.index.blocks(key).map(|run| {
            (
                run.held.iter().map(|(k, v)| (*k, *v)).collect(),
                run.speculative.iter().map(|(k, v)| (*k, *v)).collect(),
                run.live,
                run.block_tokens,
            )
        })
    }
}

/// An engine's block hash as a map key: bytes (a 32-byte digest held inline), or an int (one
/// beyond 64 bits by its digits). Each value has exactly one form, so equal hashes are equal
/// keys, as in a Python dict.
#[derive(Hash, PartialEq, Eq)]
enum EngineHash {
    Digest([u8; 32]),
    Bytes(Box<[u8]>),
    Int(i64),
    Unsigned(u64),
    Big(String),
}

impl EngineHash {
    fn of(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(data) = value.cast::<PyBytes>() {
            let data = data.as_bytes();
            return Ok(match <[u8; 32]>::try_from(data) {
                Ok(digest) => EngineHash::Digest(digest),
                Err(_) => EngineHash::Bytes(data.into()),
            });
        }
        if let Ok(small) = value.extract::<i64>() {
            return Ok(EngineHash::Int(small));
        }
        if let Ok(large) = value.extract::<u64>() {
            return Ok(EngineHash::Unsigned(large));
        }
        Ok(EngineHash::Big(value.str()?.to_cow()?.into_owned()))
    }
}

/// One run's map from its engine's block hashes to omnia keys, oldest first and capped.
#[pyclass(name = "EngineKeyer", module = "omnia_infer_kv._native")]
pub struct PyEngineKeyer {
    keyer: EngineKeyer<EngineHash>,
}

/// Each key as 16 lowercase hex digits (`BlockKeys.hex`).
fn hexes<'py>(py: Python<'py>, found: &[u64]) -> Vec<Bound<'py, PyString>> {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    found
        .iter()
        .map(|key| {
            let mut text = [0u8; 16];
            for (index, digit) in text.iter_mut().enumerate() {
                *digit = DIGITS[((key >> (60 - 4 * index)) & 0xf) as usize];
            }
            PyString::new(
                py,
                std::str::from_utf8(&text).expect("hex digits are ASCII"),
            )
        })
        .collect()
}

#[pymethods]
impl PyEngineKeyer {
    #[new]
    #[pyo3(signature = (model, capacity = 131_072))]
    fn new(model: &[u8], capacity: usize) -> Self {
        PyEngineKeyer {
            keyer: EngineKeyer::new(model, capacity),
        }
    }

    fn __len__(&self) -> usize {
        self.keyer.len()
    }

    /// ``(keys as 16 hex digits, blocks dropped)`` for one stored event whose tokens are
    /// whole blocks of ``block_tokens``.
    fn stored<'py>(
        &mut self,
        py: Python<'py>,
        hashes: &Bound<'py, PyAny>,
        parent: &Bound<'py, PyAny>,
        tokens: &Bound<'py, PyAny>,
        block_tokens: u32,
    ) -> PyResult<(Vec<Bound<'py, PyString>>, usize)> {
        if block_tokens == 0 {
            return Err(PyValueError::new_err("block_tokens is positive"));
        }
        let hashes = hashes
            .try_iter()?
            .map(|hash| EngineHash::of(&hash?))
            .collect::<PyResult<Vec<_>>>()?;
        let parent = if parent.is_none() {
            None
        } else {
            Some(EngineHash::of(parent)?)
        };
        let limit = (block_tokens as usize).saturating_mul(hashes.len());
        let ids = token_ids(tokens, limit, false)?;
        let (found, dropped) = self
            .keyer
            .stored(hashes, parent.as_ref(), &ids, block_tokens);
        Ok((hexes(py, &found), dropped))
    }

    /// The keys (16 hex digits) of the hashes ever keyed, in order.
    fn removed<'py>(
        &self,
        py: Python<'py>,
        hashes: &Bound<'py, PyAny>,
    ) -> PyResult<Vec<Bound<'py, PyString>>> {
        let hashes = hashes
            .try_iter()?
            .map(|hash| EngineHash::of(&hash?))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(hexes(py, &self.keyer.removed(&hashes)))
    }
}
