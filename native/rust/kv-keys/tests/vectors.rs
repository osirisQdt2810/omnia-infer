//! Replays the kv.v1 conformance vectors (`contracts/conformance/kv/v1/`): `keys/` (a prompt's
//! tokens to its block keys) and `streams/` (batches applied to the index, then what one run
//! holds of a request's blocks), as `tests/contracts/test_kv_vectors.py` does in Python.

use std::fs;
use std::path::{Path, PathBuf};

use omnia_kv_keys::index::Index;
use omnia_kv_keys::keys::{keys_of, MAX_BLOCKS};
use serde_json::Value;

fn vectors(kind: &str, extension: &str) -> Vec<PathBuf> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../contracts/conformance/kv/v1")
        .join(kind);
    let mut paths: Vec<PathBuf> = fs::read_dir(&folder)
        .unwrap_or_else(|err| panic!("{}: {err}", folder.display()))
        .map(|entry| entry.expect("a directory entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == extension))
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "no {kind} vectors");
    paths
}

fn parse(text: &Value) -> u64 {
    u64::from_str_radix(text.as_str().expect("a hex key"), 16).expect("16 hex digits")
}

fn keys(list: &Value) -> Vec<u64> {
    list.as_array()
        .expect("a list of keys")
        .iter()
        .map(parse)
        .collect()
}

fn medium(event: &Value) -> u8 {
    match event.get("medium").and_then(Value::as_str) {
        Some("MEDIUM_GPU") => 1,
        Some("MEDIUM_CPU") => 2,
        Some("MEDIUM_DISK") => 3,
        _ => 0,
    }
}

#[test]
fn each_prompt_keys_as_its_vector() {
    for path in vectors("keys", "json") {
        let vector: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        let block_tokens = vector["block_tokens"].as_u64().unwrap() as u32;
        // The chain ends before the first block holding an id that is not a uint32.
        let tokens: Vec<u32> = vector["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map_while(|token| token.as_u64().and_then(|id| u32::try_from(id).ok()))
            .collect();
        let model = vector["model"].as_str().unwrap().as_bytes();
        let got: Vec<String> = keys_of(model, block_tokens, &tokens, MAX_BLOCKS)
            .iter()
            .map(|key| format!("{key:016x}"))
            .collect();
        let want: Vec<String> = vector["keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| k.as_str().unwrap().to_owned())
            .collect();
        assert_eq!(got, want, "{}", path.display());
    }
}

#[test]
fn each_stream_reads_in_the_index_as_its_vector() {
    for path in vectors("streams", "jsonl") {
        let mut index = Index::new(131_072, 16_384, 10.0);
        let mut now = 0.0;
        let text = fs::read_to_string(&path).unwrap();
        for line in text.lines().skip(1) {
            let step: Value = serde_json::from_str(line).unwrap();
            if let Some(apply) = step.get("apply") {
                let key = format!(
                    "{}/{}",
                    apply["replica_id"].as_str().unwrap(),
                    apply["generation"]
                );
                let block_tokens = apply["block_tokens"].as_u64().unwrap_or(0) as u32;
                if apply.get("reset").and_then(Value::as_bool).unwrap_or(false) {
                    index.reset(&key, block_tokens);
                }
                for event in apply["events"].as_array().unwrap() {
                    if let Some(stored) = event.get("stored") {
                        index.stored(&key, &keys(&stored["keys"]), medium(stored), block_tokens);
                    } else if let Some(removed) = event.get("removed") {
                        index.removed(&key, &keys(&removed["keys"]), medium(removed));
                    } else if event.get("cleared").is_some() {
                        index.cleared(&key);
                    }
                }
            } else if let Some(blocks) = step.get("speculate") {
                index.speculate("r#1/1", &keys(blocks), now);
            } else if let Some(seconds) = step.get("advance") {
                now += seconds.as_f64().unwrap();
            } else {
                let (count, value) = index.run("r#1/1", &keys(&step["run"]), now);
                let expect = step["expect"].as_array().unwrap();
                assert_eq!(u64::from(count), expect[0].as_u64().unwrap(), "{line}");
                assert_eq!(value, expect[1].as_f64().unwrap(), "{line}");
            }
        }
    }
}
