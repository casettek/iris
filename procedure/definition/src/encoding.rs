//! The byte encoding of what a contract hashes itself, such as a procedure.
//!
//! A contract cannot hash JSON it has to build. So this follows the scheme the
//! stages' own digests use (`Statement::digest`, `source_id`): a tag ending in
//! a zero byte, then fields in order, numbers little-endian, text and lists
//! prefixed by a 32-bit count, hashes as their 32 bytes. Everything is
//! SHA-256, which an EVM has as a precompile and the proof programs have
//! accelerated.
//!
//! A checkpoint and the tree over a claim's checkpoints are Raster's: see
//! [`crate::checkpoint`].

use sha2::{Digest, Sha256};

/// A hash in the making, over fields in the encoding above.
pub struct Encoder {
    hasher: Sha256,
}

impl Encoder {
    /// `tag` names what is hashed and its version, and ends in a zero byte.
    pub fn new(tag: &[u8]) -> Self {
        debug_assert_eq!(tag.last(), Some(&0));
        let mut hasher = Sha256::new();
        hasher.update(tag);
        Self { hasher }
    }

    pub fn byte(&mut self, value: u8) -> &mut Self {
        self.hasher.update([value]);
        self
    }

    pub fn number(&mut self, value: u32) -> &mut Self {
        self.hasher.update(value.to_le_bytes());
        self
    }

    /// A 64-bit number.
    pub fn long(&mut self, value: u64) -> &mut Self {
        self.hasher.update(value.to_le_bytes());
        self
    }

    /// Bytes of a length the reader knows: a namespace, an address.
    pub fn raw(&mut self, bytes: &[u8]) -> &mut Self {
        self.hasher.update(bytes);
        self
    }

    /// How many items of a list follow.
    pub fn count(&mut self, items: usize) -> &mut Self {
        self.number(items as u32)
    }

    pub fn text(&mut self, text: &str) -> &mut Self {
        self.count(text.len());
        self.hasher.update(text.as_bytes());
        self
    }

    /// A 32-byte hash that the files hold as 64 hex digits: a byte 1 and the
    /// 32 bytes. An empty field is a byte 0. Any other text, which no honest
    /// file holds, is a byte 2 and the text, so that every value still has
    /// one encoding and a contract, which only ever encodes 32 bytes, can
    /// never produce it.
    pub fn hash(&mut self, hex_digits: &str) -> &mut Self {
        match parse_hash(hex_digits) {
            Some(bytes) => {
                self.byte(1);
                self.hasher.update(bytes);
                self
            }
            None if hex_digits.is_empty() => self.byte(0),
            None => self.byte(2).text(hex_digits),
        }
    }

    pub fn finish(self) -> [u8; 32] {
        self.hasher.finalize().into()
    }
}

/// The 32 bytes of 64 lowercase hex digits.
pub fn parse_hash(hex_digits: &str) -> Option<[u8; 32]> {
    if hex_digits.len() != 64
        || !hex_digits
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return None;
    }
    let mut bytes = [0; 32];
    hex::decode_to_slice(hex_digits, &mut bytes).ok()?;
    Some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hash_field_has_one_encoding_whatever_it_holds() {
        let of = |text: &str| {
            let mut encoder = Encoder::new(b"test\0");
            encoder.hash(text);
            encoder.finish()
        };
        let hash = "ab".repeat(32);
        // 32 bytes, not 64 characters.
        let mut by_hand = Sha256::new();
        by_hand.update(b"test\0");
        by_hand.update([1]);
        by_hand.update([0xab; 32]);
        assert_eq!(of(&hash), <[u8; 32]>::from(by_hand.finalize()));
        // Empty, upper case and short text are three other values.
        let others = [of(""), of(&hash.to_uppercase()), of("ab")];
        for (at, other) in others.iter().enumerate() {
            assert_ne!(*other, of(&hash));
            assert!(others[..at].iter().all(|earlier| earlier != other));
        }
    }
}
