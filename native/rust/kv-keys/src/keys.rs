//! The kv.v1 block keys (D25): a model's chain starts at a seed, and each full block's key is
//! blake2b with an 8-byte output (the BLAKE2b output-length parameter, not a truncation) over
//! its parent as 8 big-endian bytes and its token ids as uint32 little-endian. BLAKE2b is
//! `blake2b_simd`'s (pure Rust, SIMD picked at run time, a portable fallback elsewhere).

use blake2b_simd::Params;

/// At most this many blocks of a prompt are keyed (32k tokens at 16 a block).
pub const MAX_BLOCKS: usize = 2048;

/// blake2b-64 over `parts`, read as a big-endian integer.
fn blake2b64(parts: &[&[u8]]) -> u64 {
    let mut state = Params::new().hash_length(8).to_state();
    for part in parts {
        state.update(part);
    }
    let digest = state.finalize();
    u64::from_be_bytes(digest.as_bytes().try_into().expect("an 8-byte digest"))
}

/// The chain's start for `model` (its UTF-8 bytes) at `block_tokens` tokens a block.
pub fn seed(model: &[u8], block_tokens: u64) -> u64 {
    let size = block_tokens.to_string();
    blake2b64(&[b"omnia.kv.v1\x1f", model, b"\x1f", size.as_bytes()])
}

/// The key of one full block of `tokens` after `parent`.
pub fn chain(parent: u64, tokens: &[u32]) -> u64 {
    blake2b64(&[&parent.to_be_bytes(), &little_endian(tokens)])
}

/// The keys of `tokens`' leading full blocks, at most `max_blocks` of them.
pub fn keys_of(model: &[u8], block_tokens: u32, tokens: &[u32], max_blocks: usize) -> Vec<u64> {
    if block_tokens == 0 {
        return Vec::new();
    }
    chain_from(
        seed(model, u64::from(block_tokens)),
        block_tokens,
        tokens,
        max_blocks,
    )
}

/// The keys of `tokens`' leading full blocks after `parent`, at most `max_blocks`.
pub fn chain_from(parent: u64, block_tokens: u32, tokens: &[u32], max_blocks: usize) -> Vec<u64> {
    let size = block_tokens as usize;
    if size == 0 {
        return Vec::new();
    }
    let count = (tokens.len() / size).min(max_blocks);
    let data = little_endian(&tokens[..count * size]);
    let mut keys = Vec::with_capacity(count);
    let mut parent = parent;
    for block in data.chunks_exact(size * 4) {
        parent = blake2b64(&[&parent.to_be_bytes(), block]);
        keys.push(parent);
    }
    keys
}

/// `keys` as 8 big-endian bytes each.
pub fn pack(keys: &[u64]) -> Vec<u8> {
    keys.iter().flat_map(|key| key.to_be_bytes()).collect()
}

/// `data` (8 big-endian bytes a key) as keys; a trailing partial key is ignored.
pub fn unpack(data: &[u8]) -> Vec<u64> {
    data.as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| u64::from_be_bytes(*chunk))
        .collect()
}

fn little_endian(tokens: &[u32]) -> Vec<u8> {
    tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_partial_block_has_no_key() {
        assert_eq!(keys_of(b"m", 4, &[1, 2, 3], MAX_BLOCKS), Vec::<u64>::new());
        assert_eq!(keys_of(b"m", 4, &[1, 2, 3, 4, 5], MAX_BLOCKS).len(), 1);
    }

    #[test]
    fn the_chain_is_capped() {
        assert_eq!(keys_of(b"m", 1, &[7; 10], 3).len(), 3);
    }

    #[test]
    fn a_zero_block_size_keys_nothing() {
        assert!(keys_of(b"m", 0, &[1, 2], MAX_BLOCKS).is_empty());
    }

    #[test]
    fn keys_round_trip_through_bytes() {
        let keys = vec![0, 1, u64::MAX, 0x0123_4567_89ab_cdef];
        assert_eq!(unpack(&pack(&keys)), keys);
        assert_eq!(pack(&[1])[7], 1);
    }

    #[test]
    fn chain_from_the_seed_is_keys_of() {
        let tokens = [5u32, 6, 7, 8];
        let first = chain(seed(b"m", 2), &tokens[..2]);
        assert_eq!(
            keys_of(b"m", 2, &tokens, MAX_BLOCKS),
            vec![first, chain(first, &tokens[2..])]
        );
    }
}
