//! SplitMix64: small, seedable, and identical on every host.
#[derive(Clone)]
pub struct Rng(pub u64);

/// Integers near the edges where carries, saturation and sign handling change.
const EDGES: [u32; 16] = [
    0, 1, 2, 0xffff_ffff, 0xffff_fffe, 0x7fff_ffff, 0x8000_0000, 0x8000_0001, 0x7fff, 0x8000, 0xffff, 0x1_0000,
    0x7fff_8000, 0x8000_7fff, 0x7f80_7f80, 0x8080_8080,
];
/// Single-precision zeros, denormals, limits, infinities, NaNs and integer-conversion boundaries.
const F32: [u32; 24] = [
    0, 0x8000_0000, 1, 0x8000_0001, 0x007f_ffff, 0x0080_0000, 0x0080_0001, 0x3f80_0000, 0xbf80_0000, 0x3fc0_0000,
    0x3f00_0000, 0x7f7f_ffff, 0xff7f_ffff, 0x7f80_0000, 0xff80_0000, 0x7fc0_0001, 0xffc1_2345, 0x7f80_0001,
    0xffa0_0000, 0x4f00_0000, 0xcf00_0000, 0x4f80_0000, 0x4eff_ffff, 0x3380_0000,
];
const F64: [u64; 20] = [
    0, 1 << 63, 1, 0x000f_ffff_ffff_ffff, 0x0010_0000_0000_0000, 0x3ff0_0000_0000_0000, 0xbff8_0000_0000_0000,
    0x7fef_ffff_ffff_ffff, 0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000, 0x7ff8_0000_0000_0001, 0xfffc_1234_0000_0000,
    0x7ff0_0000_0000_0001, 0x41df_ffff_ffc0_0000, 0x41e0_0000_0000_0000, 0xc1e0_0000_0000_0000,
    0xc1e0_0000_0010_0000, 0x3690_0000_0000_0000, 0x47ef_ffff_f000_0000, 0x3fe0_0000_0000_0000,
];

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }
    pub fn word(&mut self) -> u32 { (self.next() >> 32) as u32 }
    pub fn below(&mut self, n: u32) -> u32 { ((self.word() as u64 * n as u64) >> 32) as u32 }
    /// True `percent` times out of 100.
    pub fn chance(&mut self, percent: u32) -> bool { self.below(100) < percent }
    pub fn pick<T: Copy>(&mut self, items: &[T]) -> T { items[self.below(items.len() as u32) as usize] }
    pub fn int(&mut self) -> u32 {
        match self.below(4) { 0 => self.pick(&EDGES), 1 => self.below(66), _ => self.word() }
    }
    fn f32(&mut self) -> u32 {
        match self.below(8) {
            0..=3 => self.pick(&F32),
            // Exponents close to each other make rounding, cancellation and conversions interesting.
            4..=6 => self.word() & 0x807f_ffff | (110 + self.below(52)) << 23,
            _ => self.word(),
        }
    }
    fn f64(&mut self) -> u64 {
        match self.below(8) {
            0..=3 => self.pick(&F64),
            4..=6 => self.next() & 0x800f_ffff_ffff_ffff | (1000 + self.below(90) as u64) << 52,
            _ => self.next(),
        }
    }
    /// A D register holding two singles, one double, or integer lanes.
    pub fn dreg(&mut self) -> u64 {
        match self.below(8) {
            0..=2 => (self.f32() as u64) << 32 | self.f32() as u64,
            3..=4 => self.f64(),
            5 => (self.int() as u64) << 32 | self.int() as u64,
            6 => { let b = self.pick(&[0u8, 1, 7, 9, 0x7f, 0x80, 0x81, 0xff]); self.next() & 0x00ff_00ff_00ff_00ff | u64::from_ne_bytes([0, b, 0, b, 0, b, 0, b]) }
            _ => self.next(),
        }
    }
}
