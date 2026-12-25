//! Hash engine at 0x3020_0000 (AIC input 0x26, CDMA channel 4 through the FIFO at +0x20).
//!
//! No driver in the 14G61 kernel matches the `sha,s5l8950x` node. The only code seen using the
//! block is the boot loader's polled SHA-1, which fixes these registers:
//!   +0x08 configuration, 0x10 for SHA-1
//!   +0x0c bit 0 start/busy, bit 1 start from the initial hash value
//!   +0x10 bit 0 busy
//!   +0x40 digest, message bytes in memory order
//!   +0x80 message block; software pads the message
//! The FIFO address comes from the device tree. ASSUMED, with no evidence in this build: the
//! configuration values for SHA-2, the 128-byte block window for SHA-384/512, that the FIFO feeds
//! whole blocks after "first" was armed, and the interrupt enable/status pair at +0x14/+0x18.
use super::cdma::DmaPort;
use crate::bus::{Ctx, Device, Size};
use std::collections::BTreeMap;

pub const BASE: u32 = 0x3020_0000;
pub const SIZE: u32 = 0x1000;
pub const FIFO: u32 = BASE + 0x20;
pub const IRQ: usize = 0x26;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algorithm { Sha1, Sha224, Sha256, Sha384, Sha512 }

impl Algorithm {
    pub fn digest_len(self) -> usize {
        match self { Self::Sha1 => 20, Self::Sha224 => 28, Self::Sha256 => 32, Self::Sha384 => 48, Self::Sha512 => 64 }
    }
    pub fn block_len(self) -> usize { if self.wide() { 128 } else { 64 } }
    fn wide(self) -> bool { matches!(self, Self::Sha384 | Self::Sha512) }
    fn from_config(config: u32) -> Option<Self> {
        Some(match config {
            0x10 => Self::Sha1,
            0x11 => Self::Sha224,
            0x12 => Self::Sha256,
            0x13 => Self::Sha384,
            0x14 => Self::Sha512,
            _ => return None,
        })
    }
    fn initial(self) -> [u64; 8] {
        match self {
            Self::Sha1 => [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476, 0xc3d2_e1f0, 0, 0, 0],
            // The narrow variants start from halves of the wide ones: the same prime roots, fewer bits.
            Self::Sha224 => INITIAL_384.map(|w| w & 0xffff_ffff),
            Self::Sha256 => INITIAL_512.map(|w| w >> 32),
            Self::Sha384 => INITIAL_384,
            Self::Sha512 => INITIAL_512,
        }
    }
}

const INITIAL_512: [u64; 8] = [
    0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
    0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
];
const INITIAL_384: [u64; 8] = [
    0xcbbb9d5dc1059ed8, 0x629a292a367cd507, 0x9159015a3070dd17, 0x152fecd8f70e5939,
    0x67332667ffc00b31, 0x8eb44a8768581511, 0xdb0c2e0d64f98fa7, 0x47b5481dbefa4fa4,
];
/// Cube-root constants of SHA-512; SHA-256 uses the upper halves of the first 64.
const K: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

/// Chaining value of any of the algorithms; the 32-bit ones keep their words zero-extended.
#[derive(Clone)]
pub struct State { algorithm: Algorithm, words: [u64; 8] }

impl State {
    pub fn new(algorithm: Algorithm) -> Self { Self { algorithm, words: algorithm.initial() } }

    /// Hashes one block of exactly `block_len` bytes; the caller pads the message.
    pub fn block(&mut self, block: &[u8]) {
        assert_eq!(block.len(), self.algorithm.block_len());
        match self.algorithm {
            Algorithm::Sha1 => self.sha1(block),
            Algorithm::Sha224 | Algorithm::Sha256 => self.sha256(block),
            Algorithm::Sha384 | Algorithm::Sha512 => self.sha512(block),
        }
    }

    /// The chaining value as bytes; the digest is its first `digest_len` bytes.
    pub fn bytes(&self) -> [u8; 64] {
        let mut out = [0; 64];
        if self.algorithm.wide() {
            for (o, w) in out.chunks_exact_mut(8).zip(self.words) { o.copy_from_slice(&w.to_be_bytes()) }
        } else {
            for (o, w) in out.chunks_exact_mut(4).zip(self.words) { o.copy_from_slice(&(w as u32).to_be_bytes()) }
        }
        out
    }

    fn load(&mut self, bytes: &[u8; 64]) {
        if self.algorithm.wide() {
            for (w, b) in self.words.iter_mut().zip(bytes.chunks_exact(8)) { *w = u64::from_be_bytes(b.try_into().unwrap()) }
        } else {
            for (w, b) in self.words.iter_mut().zip(bytes.chunks_exact(4)) { *w = be32(b).into() }
        }
    }

    fn sha1(&mut self, block: &[u8]) {
        let mut w = [0u32; 80];
        for (w, b) in w.iter_mut().zip(block.chunks_exact(4)) { *w = be32(b) }
        for i in 16..80 { w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1) }
        let [mut a, mut b, mut c, mut d, mut e, ..] = self.words.map(|w| w as u32);
        for (i, w) in w.into_iter().enumerate() {
            let (f, k) = match i / 20 {
                0 => (d ^ (b & (c ^ d)), 0x5a82_7999),
                1 => (b ^ c ^ d, 0x6ed9_eba1),
                2 => ((b & c) | (d & (b | c)), 0x8f1b_bcdc),
                _ => (b ^ c ^ d, 0xca62_c1d6u32),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(w);
            (e, d, c, b, a) = (d, c, b.rotate_left(30), a, t);
        }
        self.add32([a, b, c, d, e, 0, 0, 0]);
    }

    fn sha256(&mut self, block: &[u8]) {
        let mut w = [0u32; 64];
        for (w, b) in w.iter_mut().zip(block.chunks_exact(4)) { *w = be32(b) }
        for i in 16..64 {
            let (x, y) = (w[i - 15], w[i - 2]);
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.words.map(|w| w as u32);
        for (w, k) in w.into_iter().zip(K) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let t1 = h.wrapping_add(s1).wrapping_add(g ^ (e & (f ^ g))).wrapping_add((k >> 32) as u32).wrapping_add(w);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let t2 = s0.wrapping_add((a & b) | (c & (a | b)));
            (h, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        self.add32([a, b, c, d, e, f, g, h]);
    }

    fn add32(&mut self, by: [u32; 8]) {
        for (w, v) in self.words.iter_mut().zip(by) { *w = (*w as u32).wrapping_add(v).into() }
    }

    fn sha512(&mut self, block: &[u8]) {
        let mut w = [0u64; 80];
        for (w, b) in w.iter_mut().zip(block.chunks_exact(8)) { *w = u64::from_be_bytes(b.try_into().unwrap()) }
        for i in 16..80 {
            let (x, y) = (w[i - 15], w[i - 2]);
            let s0 = x.rotate_right(1) ^ x.rotate_right(8) ^ (x >> 7);
            let s1 = y.rotate_right(19) ^ y.rotate_right(61) ^ (y >> 6);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.words;
        for (w, k) in w.into_iter().zip(K) {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let t1 = h.wrapping_add(s1).wrapping_add(g ^ (e & (f ^ g))).wrapping_add(k).wrapping_add(w);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let t2 = s0.wrapping_add((a & b) | (c & (a | b)));
            (h, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        for (w, v) in self.words.iter_mut().zip([a, b, c, d, e, f, g, h]) { *w = w.wrapping_add(v) }
    }
}

fn be32(b: &[u8]) -> u32 { u32::from_be_bytes([b[0], b[1], b[2], b[3]]) }

const CONFIG: u32 = 0x08;
const CONTROL: u32 = 0x0c;
const BUSY: u32 = 0x10;
const IRQ_ENABLE: u32 = 0x14;
const IRQ_STATUS: u32 = 0x18;
const FIFO_OFFSET: u32 = FIFO - BASE;
const START: u32 = 1;
const FIRST: u32 = 2;

/// The engine finishes a block within the access that starts it, so it never reads as busy.
pub struct Sha {
    config: u32,
    irq_enable: bool,
    irq_pending: bool,
    /// The next FIFO block starts a new message.
    first: bool,
    state: State,
    block: [u8; 128],
    fifo: [u8; 128],
    fifo_len: usize,
    unmodelled: BTreeMap<u32, u32>,
}

impl Default for Sha { fn default() -> Self { Self::new() } }

impl Sha {
    pub fn new() -> Self {
        Self {
            config: 0, irq_enable: false, irq_pending: false, first: true, state: State::new(Algorithm::Sha1),
            block: [0; 128], fifo: [0; 128], fifo_len: 0, unmodelled: BTreeMap::new(),
        }
    }

    /// Registers the guest touched that have no model, with their last value. An unsupported
    /// configuration shows up here too: with one selected the engine leaves the digest alone.
    pub fn unmodelled(&self) -> &BTreeMap<u32, u32> { &self.unmodelled }

    fn finish(&mut self, ctx: &Ctx) {
        self.irq_pending = true;
        ctx.irq.set(IRQ, self.irq_enable);
    }

    fn push(&mut self, ctx: &Ctx, mut data: &[u8]) {
        let Some(algorithm) = Algorithm::from_config(self.config) else { return };
        let block_len = algorithm.block_len();
        while !data.is_empty() {
            let n = data.len().min(block_len - self.fifo_len);
            let (head, rest) = data.split_at(n);
            self.fifo[self.fifo_len..self.fifo_len + n].copy_from_slice(head);
            self.fifo_len += n;
            data = rest;
            if self.fifo_len == block_len {
                self.fifo_len = 0;
                if std::mem::take(&mut self.first) { self.state = State::new(algorithm) }
                self.state.block(&self.fifo[..block_len]);
                self.finish(ctx);
            }
        }
    }
}

impl Device for Sha {
    fn read(&mut self, _ctx: &Ctx, offset: u32, size: Size) -> u32 {
        let window = |bytes: &[u8], at: u32| u32::from_le_bytes(std::array::from_fn(|i| bytes[at as usize + i]));
        let word = match offset & !3 {
            CONFIG => self.config,
            CONTROL | BUSY => 0,
            IRQ_ENABLE => self.irq_enable.into(),
            IRQ_STATUS => self.irq_pending.into(),
            at @ 0x40..=0x7c => window(&self.state.bytes(), at - 0x40),
            at @ 0x80..=0xfc => window(&self.block, at - 0x80),
            at if at < SIZE => *self.unmodelled.entry(at).or_insert(0),
            _ => 0,
        };
        match size {
            Size::Word => word,
            Size::Half => word >> (8 * (offset & 2)) & 0xffff,
            Size::Byte => word >> (8 * (offset & 3)) & 0xff,
        }
    }

    fn write(&mut self, ctx: &Ctx, offset: u32, size: Size, value: u32) {
        if size != Size::Word || offset % 4 != 0 {
            if offset < SIZE { self.unmodelled.insert(offset, value); }
            return;
        }
        match offset {
            CONFIG => {
                self.config = value;
                self.first = true;
                self.fifo_len = 0;
                match Algorithm::from_config(value) {
                    Some(algorithm) => self.state = State::new(algorithm),
                    None => { self.unmodelled.insert(offset, value); }
                }
            }
            CONTROL => {
                if value & FIRST != 0 { self.first = true; self.fifo_len = 0 }
                if value & START == 0 { return }
                let Some(algorithm) = Algorithm::from_config(self.config) else { return };
                if std::mem::take(&mut self.first) { self.state = State::new(algorithm) }
                self.state.block(&self.block[..algorithm.block_len()]);
                self.finish(ctx);
            }
            BUSY => {}
            IRQ_ENABLE => {
                self.irq_enable = value & 1 != 0;
                ctx.irq.set(IRQ, self.irq_enable && self.irq_pending);
            }
            IRQ_STATUS => {
                self.irq_pending &= value & 1 == 0;
                ctx.irq.set(IRQ, self.irq_enable && self.irq_pending);
            }
            FIFO_OFFSET => self.push(ctx, &value.to_le_bytes()),
            0x40..=0x7c => {
                let mut bytes = self.state.bytes();
                bytes[offset as usize - 0x40..][..4].copy_from_slice(&value.to_le_bytes());
                self.state.load(&bytes);
                self.first = false;
            }
            0x80..=0xfc => self.block[offset as usize - 0x80..][..4].copy_from_slice(&value.to_le_bytes()),
            _ => if offset < SIZE { self.unmodelled.insert(offset, value); },
        }
    }
}

impl DmaPort for Sha {
    fn room(&mut self, _ctx: &Ctx, _fifo: u32) -> usize {
        if Algorithm::from_config(self.config).is_some() { usize::MAX } else { 0 }
    }
    fn transmit(&mut self, ctx: &Ctx, _fifo: u32, data: &[u8]) { self.push(ctx, data) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::{IrqLines, Ram};
    use crate::dev::cdma::{Cdma, IRQ_BASE};
    use std::sync::{Arc, Mutex};

    fn hex(b: &[u8]) -> String { b.iter().map(|b| format!("{b:02x}")).collect() }

    fn pad(algorithm: Algorithm, message: &[u8]) -> Vec<u8> {
        let (block, length) = if algorithm.wide() { (128, 16) } else { (64, 8) };
        let mut m = message.to_vec();
        m.push(0x80);
        while m.len() % block != block - length { m.push(0) }
        m.extend_from_slice(&(message.len() as u128 * 8).to_be_bytes()[16 - length..]);
        m
    }

    /// FIPS 180 examples: "abc" and the two-block messages.
    const VECTORS: [(Algorithm, &str, &str); 10] = [
        (Algorithm::Sha1, "abc", "a9993e364706816aba3e25717850c26c9cd0d89d"),
        (Algorithm::Sha224, "abc", "23097d223405d8228642a477bda255b32aadbce4bda0b3f7e36c9da7"),
        (Algorithm::Sha256, "abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        (Algorithm::Sha384, "abc", "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7"),
        (Algorithm::Sha512, "abc", "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"),
        (Algorithm::Sha1, TWO, "84983e441c3bd26ebaae4aa1f95129e5e54670f1"),
        (Algorithm::Sha224, TWO, "75388b16512776cc5dba5da1fd890150b0c6455cb4f58b1952522525"),
        (Algorithm::Sha256, TWO, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
        (Algorithm::Sha384, TWO_WIDE, "09330c33f71147e83d192fc782cd1b4753111b173b3b05d22fa08086e3b0f712fcc7c71a557e2db966c3e9fa91746039"),
        (Algorithm::Sha512, TWO_WIDE, "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909"),
    ];
    const TWO: &str = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    const TWO_WIDE: &str = "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";

    fn config(algorithm: Algorithm) -> u32 { (0x10..0x15).find(|&c| Algorithm::from_config(c) == Some(algorithm)).unwrap() }

    fn digest(sha: &mut Sha, ctx: &Ctx, algorithm: Algorithm) -> String {
        let bytes: Vec<u8> = (0..algorithm.digest_len() as u32 / 4)
            .flat_map(|i| Device::read(sha, ctx, 0x40 + 4 * i, Size::Word).to_le_bytes()).collect();
        hex(&bytes)
    }

    #[test]
    fn polled_blocks_match_the_standard_vectors() {
        let (ram, irq) = (Ram::new(0x1000), IrqLines::default());
        let ctx = Ctx { ram: &ram, irq: &irq, now: 0 };
        let mut sha = Sha::new();
        for (algorithm, message, want) in VECTORS {
            Device::write(&mut sha, &ctx, CONFIG, Size::Word, config(algorithm));
            for (i, block) in pad(algorithm, message.as_bytes()).chunks(algorithm.block_len()).enumerate() {
                for (j, w) in block.chunks(4).enumerate() {
                    Device::write(&mut sha, &ctx, 0x80 + 4 * j as u32, Size::Word, u32::from_le_bytes(w.try_into().unwrap()));
                }
                Device::write(&mut sha, &ctx, CONTROL, Size::Word, if i == 0 { FIRST | START } else { START });
                assert_eq!(Device::read(&mut sha, &ctx, BUSY, Size::Word), 0);
            }
            assert_eq!(digest(&mut sha, &ctx, algorithm), want);
        }
    }

    #[test]
    fn dma_feeds_the_fifo_and_interrupts() {
        let (ram, irq) = (Ram::new(0x1_0000), IrqLines::default());
        let ctx = Ctx { ram: &ram, irq: &irq, now: 0 };
        let sha = Arc::new(Mutex::new(Sha::new()));
        let mut cdma = Cdma::new();
        cdma.attach(FIFO, Box::new(sha.clone()));
        let message = vec![b'a'; 1000];
        let data = pad(Algorithm::Sha1, &message);
        assert!(ram.write(0x8000_1001, &data));
        for (i, w) in [0x8000_0020, 0x103, 0x8000_1001, data.len() as u32, 0, 0, 0, 0, 0, 0].into_iter().enumerate() {
            assert!(ram.write_u32(0x8000_0000 + 4 * i as u32, w));
        }
        {
            let mut sha = sha.lock().unwrap();
            Device::write(&mut *sha, &ctx, CONFIG, Size::Word, 0x10);
            Device::write(&mut *sha, &ctx, IRQ_ENABLE, Size::Word, 1);
        }
        // Channel 4, request 1, 16-beat bursts of words, as in the device tree.
        for (offset, v) in [(0x0, 1 << 4), (0x4004, 0x1_0000 | 0x40 | 8 | 2), (0x4008, FIFO), (0x400c, data.len() as u32), (0x4014, 0x8000_0000), (0x4000, 0x1c_0009)] {
            Device::write(&mut cdma, &ctx, offset, Size::Word, v);
        }
        let mut sha = sha.lock().unwrap();
        assert_eq!(digest(&mut sha, &ctx, Algorithm::Sha1), "291e9a6c66994949b57ba5e650361e98fc36b1ba");
        assert_ne!(irq.word(IRQ / 32) & 1 << (IRQ % 32), 0);
        assert_ne!(irq.word((IRQ_BASE + 4) / 32) & 1 << ((IRQ_BASE + 4) % 32), 0);
        Device::write(&mut *sha, &ctx, IRQ_STATUS, Size::Word, 1);
        assert_eq!(irq.word(IRQ / 32) & 1 << (IRQ % 32), 0);
    }

    #[test]
    fn an_unknown_configuration_hashes_nothing() {
        let (ram, irq) = (Ram::new(0x1000), IrqLines::default());
        let ctx = Ctx { ram: &ram, irq: &irq, now: 0 };
        let mut sha = Sha::new();
        let before = digest(&mut sha, &ctx, Algorithm::Sha1);
        Device::write(&mut sha, &ctx, CONFIG, Size::Word, 0x77);
        Device::write(&mut sha, &ctx, CONTROL, Size::Word, FIRST | START);
        assert_eq!(digest(&mut sha, &ctx, Algorithm::Sha1), before);
        assert_eq!(sha.unmodelled().get(&CONFIG), Some(&0x77));
        assert_eq!(sha.room(&ctx, FIFO), 0);
    }
}
