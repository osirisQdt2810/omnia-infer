//! An agent's map from one run's engine block hashes to omnia keys: the Rust twin of
//! `agents/kv_relay.py`'s `KvKeyer` bookkeeping, oldest first and capped (FIFO). A removal does
//! not prune it, so a later chain still finds its parent.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash};

use hashlink::LinkedHashMap;

use crate::index::KeyHasher;
use crate::keys;

/// One run's engine hashes (`K`: however the bindings read an engine's hash) -> omnia keys.
pub struct EngineKeyer<K: Hash + Eq> {
    model: Vec<u8>,
    pub capacity: usize,
    keys: LinkedHashMap<K, u64, BuildHasherDefault<KeyHasher>>,
    seeds: HashMap<u32, u64>,
}

impl<K: Hash + Eq> EngineKeyer<K> {
    pub fn new(model: &[u8], capacity: usize) -> Self {
        EngineKeyer {
            model: model.to_vec(),
            capacity,
            keys: LinkedHashMap::default(),
            seeds: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// One stored event's keys and the blocks dropped: `hashes.len()` full blocks of
    /// `block_tokens` (non-zero), of which the first `valid / block_tokens` hold only uint32
    /// ids (the chain ends before the first block that does not). An unknown `parent` drops
    /// them all; `None` starts at the model's seed.
    pub fn stored(
        &mut self,
        hashes: Vec<K>,
        parent: Option<&K>,
        tokens: &[u32],
        block_tokens: u32,
    ) -> (Vec<u64>, usize) {
        let count = hashes.len();
        let parent = match parent {
            None => {
                let model = &self.model;
                *self
                    .seeds
                    .entry(block_tokens)
                    .or_insert_with(|| keys::seed(model, u64::from(block_tokens)))
            }
            Some(hash) => match self.keys.get(hash) {
                Some(&key) => key,
                None => return (Vec::new(), count),
            },
        };
        let keyed = keys::chain_from(parent, block_tokens, tokens, count);
        for (hash, &key) in hashes.into_iter().zip(&keyed) {
            self.remember(hash, key);
        }
        let dropped = count - keyed.len();
        (keyed, dropped)
    }

    /// The keys of the hashes ever keyed, in order; the others are skipped.
    pub fn removed(&self, hashes: &[K]) -> Vec<u64> {
        hashes
            .iter()
            .filter_map(|hash| self.keys.get(hash).copied())
            .collect()
    }

    fn remember(&mut self, hash: K, key: u64) {
        self.keys.insert(hash, key); // to the back, a hash keyed again included
        while self.keys.len() > self.capacity {
            self.keys.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chain_finds_its_parent() {
        let mut keyer = EngineKeyer::new(b"m", 8);
        let (first, dropped) = keyer.stored(vec![10], None, &[1, 2], 2);
        assert_eq!((first.len(), dropped), (1, 0));
        let (second, _) = keyer.stored(vec![11], Some(&10), &[3, 4], 2);
        assert_eq!(
            second,
            keys::keys_of(b"m", 2, &[1, 2, 3, 4], 8)[1..].to_vec()
        );
        assert_eq!(
            keyer.stored(vec![12], Some(&99), &[5, 6], 2),
            (Vec::new(), 1)
        );
    }

    #[test]
    fn an_invalid_block_drops_the_rest() {
        let mut keyer = EngineKeyer::new(b"m", 8);
        let (keys, dropped) = keyer.stored(vec![1, 2, 3], None, &[1, 2, 3], 2);
        assert_eq!((keys.len(), dropped), (1, 2));
        assert_eq!(keyer.removed(&[3, 1, 2]).len(), 1);
    }

    #[test]
    fn the_oldest_hash_goes_first() {
        let mut keyer = EngineKeyer::new(b"m", 2);
        keyer.stored(vec![1, 2, 3], None, &[1, 2, 3], 1);
        assert_eq!(keyer.len(), 2);
        assert!(keyer.removed(&[1]).is_empty());
    }
}
