//! What each replica run's engine holds in its prefix cache: the Rust twin of
//! `routing/kv_index.py`'s `KvBlockIndex`, decision for decision. Time is never read here: a
//! speculation and a read take `now` from the caller (the Python adapter's clock).

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use hashlink::LinkedHashMap;

/// kv.v1's GPU medium: what an unspecified medium (0) reads as.
const GPU: u8 = 1;

/// A held block's media bitmask -> what it saves: its fastest medium's weight.
const WORTH: [f64; 16] = {
    let mut table = [0.0; 16];
    let mut mask = 0;
    while mask < 16 {
        table[mask] = if mask & (1 << 1) != 0 {
            1.0
        } else if mask & (1 << 2) != 0 {
            0.5
        } else if mask & (1 << 3) != 0 {
            0.25
        } else {
            0.0
        };
        mask += 1;
    }
    table
};

/// A block key, or an engine's block hash, is already a uniform hash: a multiply a word spreads
/// it over the table (the keys come from omnia and the local engine, never from a client).
#[derive(Default)]
pub struct KeyHasher(u64);

impl KeyHasher {
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for word in words {
            self.mix(u64::from_le_bytes(*word));
        }
        for byte in rest {
            self.mix(u64::from(*byte));
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.mix(value);
    }
}

pub type KeyMap<V> = LinkedHashMap<u64, V, BuildHasherDefault<KeyHasher>>;

/// One run: each key it holds -> its media bitmask (oldest stored first), each speculative key
/// -> when it expires, whether its stream is live, and the tokens a block holds.
#[derive(Default)]
pub struct ReplicaBlocks {
    pub held: KeyMap<u8>,
    pub speculative: KeyMap<f64>,
    pub live: bool,
    pub block_tokens: u32,
}

impl ReplicaBlocks {
    fn started(block_tokens: u32) -> Self {
        ReplicaBlocks {
            live: true,
            block_tokens,
            ..Default::default()
        }
    }
}

/// One pool's runs, bounded as the Python index is.
pub struct Index {
    runs: HashMap<String, ReplicaBlocks>,
    pub capacity: usize,
    pub speculative_capacity: usize,
    pub speculative_seconds: f64,
}

impl Index {
    pub fn new(capacity: usize, speculative_capacity: usize, speculative_seconds: f64) -> Self {
        Index {
            runs: HashMap::new(),
            capacity,
            speculative_capacity,
            speculative_seconds,
        }
    }

    /// Confirmed entries over every run.
    pub fn len(&self) -> usize {
        self.runs.values().map(|run| run.held.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn blocks(&self, key: &str) -> Option<&ReplicaBlocks> {
        self.runs.get(key)
    }

    pub fn reset(&mut self, key: &str, block_tokens: u32) {
        self.runs
            .insert(key.to_owned(), ReplicaBlocks::started(block_tokens));
    }

    pub fn stored(&mut self, key: &str, blocks: &[u64], medium: u8, block_tokens: u32) {
        let capacity = self.capacity;
        let Some(run) = self.live_run(key) else {
            return;
        };
        if block_tokens != 0 && block_tokens != run.block_tokens {
            if run.block_tokens != 0 {
                // A run never changes its size: start it again.
                *run = ReplicaBlocks::started(0);
            }
            run.block_tokens = block_tokens;
        }
        let bit = 1u8 << if medium == 0 { GPU } else { medium };
        for &block in blocks {
            // insert moves an existing entry to the back: stored again is stored last.
            let media = run.held.get(&block).copied().unwrap_or(0) | bit;
            run.held.insert(block, media);
            run.speculative.remove(&block);
        }
        while run.held.len() > capacity {
            run.held.pop_front();
        }
    }

    pub fn removed(&mut self, key: &str, blocks: &[u64], medium: u8) {
        let Some(run) = self.live_run(key) else {
            return;
        };
        let bit = 1u8 << if medium == 0 { GPU } else { medium };
        for block in blocks {
            let Some(media) = run.held.get_mut(block) else {
                continue;
            };
            if *media & !bit != 0 {
                *media &= !bit;
            } else {
                run.held.remove(block);
            }
        }
    }

    pub fn cleared(&mut self, key: &str) {
        if let Some(run) = self.live_run(key) {
            run.held.clear();
            run.speculative.clear();
        }
    }

    pub fn speculate(&mut self, key: &str, blocks: &[u64], now: f64) {
        let expiry = now + self.speculative_seconds;
        let capacity = self.speculative_capacity;
        let Some(run) = self.live_run(key) else {
            return;
        };
        for &block in blocks {
            if run.held.contains_key(&block) {
                continue;
            }
            run.speculative.insert(block, expiry); // to the back, as a new one
        }
        while run.speculative.len() > capacity {
            run.speculative.pop_front();
        }
    }

    /// `(leading blocks, their value)` at `now`.
    pub fn run(&self, key: &str, blocks: &[u64], now: f64) -> (u32, f64) {
        let Some(run) = self.runs.get(key).filter(|run| run.live) else {
            return (0, 0.0);
        };
        let (mut count, mut value) = (0u32, 0.0f64);
        for block in blocks {
            match run.held.get(block) {
                Some(&media) if media != 0 => value += WORTH[usize::from(media & 0b1110)],
                _ => {
                    if run.speculative.get(block).copied().unwrap_or(0.0) > now {
                        value += 1.0;
                    } else {
                        break;
                    }
                }
            }
            count += 1;
        }
        (count, value)
    }

    pub fn live(&self, keys: &[String]) -> bool {
        !keys.is_empty() && keys.iter().all(|key| self.is_live(key))
    }

    pub fn any_live(&self) -> bool {
        self.runs.values().any(|run| run.live)
    }

    pub fn stream(&self, key: &str) -> Option<u32> {
        self.runs
            .get(key)
            .filter(|run| run.live && run.block_tokens != 0)
            .map(|run| run.block_tokens)
    }

    /// The block size a run says, 0 when it is unknown (live or not).
    pub fn size_of(&self, key: &str) -> u32 {
        self.runs.get(key).map_or(0, |run| run.block_tokens)
    }

    pub fn retain(&mut self, keys: &[String]) {
        let kept: HashSet<&str> = keys.iter().map(String::as_str).collect();
        self.runs.retain(|key, _run| kept.contains(key.as_str()));
    }

    fn is_live(&self, key: &str) -> bool {
        self.runs.get(key).is_some_and(|run| run.live)
    }

    fn live_run(&mut self, key: &str) -> Option<&mut ReplicaBlocks> {
        self.runs.get_mut(key).filter(|run| run.live)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index() -> Index {
        Index::new(131_072, 16_384, 10.0)
    }

    #[test]
    fn nothing_counts_before_a_reset() {
        let mut index = index();
        index.stored("r/1", &[1, 2], 1, 16);
        assert_eq!(index.run("r/1", &[1, 2], 0.0), (0, 0.0));
        index.reset("r/1", 16);
        index.stored("r/1", &[1, 2], 1, 16);
        assert_eq!(index.run("r/1", &[1, 2, 3], 0.0), (2, 2.0));
    }

    #[test]
    fn each_block_weighs_its_fastest_medium() {
        let mut index = index();
        index.reset("r/1", 16);
        index.stored("r/1", &[1], 3, 16);
        index.stored("r/1", &[2], 2, 16);
        index.stored("r/1", &[2], 3, 16);
        assert_eq!(index.run("r/1", &[1, 2], 0.0), (2, 0.75));
        index.removed("r/1", &[2], 2);
        assert_eq!(index.run("r/1", &[1, 2], 0.0), (2, 0.5));
        index.removed("r/1", &[2], 3);
        assert_eq!(index.run("r/1", &[1, 2], 0.0), (1, 0.25));
    }

    #[test]
    fn speculation_expires_and_is_capped() {
        let mut index = Index::new(8, 2, 10.0);
        index.reset("r/1", 16);
        index.speculate("r/1", &[1, 2, 3], 0.0);
        assert_eq!(index.run("r/1", &[2, 3], 9.0), (2, 2.0));
        assert_eq!(index.run("r/1", &[1], 9.0), (0, 0.0));
        assert_eq!(index.run("r/1", &[2], 10.0), (0, 0.0));
    }

    #[test]
    fn the_oldest_stored_goes_first() {
        let mut index = Index::new(2, 2, 10.0);
        index.reset("r/1", 16);
        index.stored("r/1", &[1, 2], 1, 16);
        index.stored("r/1", &[1], 1, 16);
        index.stored("r/1", &[3], 1, 16);
        assert_eq!(index.run("r/1", &[1], 0.0), (1, 1.0));
        assert_eq!(index.run("r/1", &[2], 0.0), (0, 0.0));
        assert_eq!(index.len(), 2);
    }

    #[test]
    fn a_new_block_size_starts_the_run_again() {
        let mut index = index();
        index.reset("r/1", 16);
        index.stored("r/1", &[1], 1, 16);
        index.stored("r/1", &[2], 1, 32);
        assert_eq!(index.run("r/1", &[1], 0.0), (0, 0.0));
        assert_eq!(index.stream("r/1"), Some(32));
    }

    #[test]
    fn retain_forgets_the_other_runs() {
        let mut index = index();
        index.reset("a/1", 16);
        index.reset("b/1", 16);
        index.retain(&["a/1".to_owned()]);
        assert!(index.blocks("b/1").is_none() && index.live(&["a/1".to_owned()]));
        assert!(!index.live(&[]));
    }
}
