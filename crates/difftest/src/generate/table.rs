//! Encoding patterns, most significant bit first. `0` and `1` are fixed, `.` is any bit, letters
//! name fields. `ok` rejects what the architecture leaves UNPREDICTABLE. By convention `c` is the
//! condition, `n` the base or first operand and `m` the index or second operand register.
use crate::case::Isa;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Setup {
    None,
    /// `n` is an address with this natural alignment, `m` a small index.
    Mem(u32),
    /// SP is an address.
    Stack,
    /// `m` holds a branch target.
    Target,
    /// Memory at the base register holds branch targets.
    LoadTarget,
    /// Direct branch or table branch: needs breakpoints around the code.
    Fence,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum It { Any, Last, Never }

pub struct Pattern {
    pub class: &'static str,
    pub name: &'static str,
    pub isa: Isa,
    pub text: Vec<u8>,
    pub setup: Setup,
    pub it: It,
    pub ok: fn(&Fields) -> bool,
}
pub struct Fields<'a> { pub word: u32, pub text: &'a [u8] }
impl Fields<'_> {
    /// Value of the field named `name`, its bits joined in order.
    pub fn g(&self, name: u8) -> u32 {
        let top = self.text.len() - 1;
        self.text.iter().enumerate().filter(|(_, c)| **c == name).fold(0, |v, (i, _)| v << 1 | self.word >> (top - i) & 1)
    }
    pub fn has(&self, name: u8) -> bool { self.text.contains(&name) }
    /// No listed register is the PC.
    fn no_pc(&self, names: &[u8]) -> bool { names.iter().all(|n| self.g(*n) != 15) }
    /// No listed register is SP or PC (the usual Thumb-2 restriction).
    fn low(&self, names: &[u8]) -> bool { names.iter().all(|n| !matches!(self.g(*n), 13 | 15)) }
}

struct Table { all: Vec<Pattern>, class: &'static str, isa: Isa }
impl Table {
    fn add(&mut self, name: &'static str, text: &str, setup: Setup, it: It, ok: fn(&Fields) -> bool) {
        let text: Vec<u8> = text.bytes().filter(|b| *b != b' ').collect();
        assert_eq!(text.len(), if self.isa == Isa::T16 { 16 } else { 32 }, "{name}");
        self.all.push(Pattern { class: self.class, name, isa: self.isa, text, setup, it, ok });
    }
    fn p(&mut self, name: &'static str, text: &str, ok: fn(&Fields) -> bool) { self.add(name, text, Setup::None, It::Any, ok) }
    fn m(&mut self, name: &'static str, text: &str, align: u32, ok: fn(&Fields) -> bool) { self.add(name, text, Setup::Mem(align), It::Any, ok) }
}

pub fn patterns() -> Vec<Pattern> {
    let mut t = Table { all: Vec::new(), class: "", isa: Isa::A32 };
    a32_integer(&mut t);
    a32_memory(&mut t);
    a32_branch(&mut t);
    t16(&mut t);
    t32_integer(&mut t);
    t32_memory(&mut t);
    t32_branch(&mut t);
    vfp(&mut t);
    neon(&mut t);
    t.all
}

fn always(_: &Fields) -> bool { true }

fn a32_integer(t: &mut Table) {
    t.class = "a32-int"; t.isa = Isa::A32;
    // Opcodes 8-11 are the flag-only compares (Rd is zero); 13 and 15 have no first operand.
    fn dp(f: &Fields) -> bool {
        match f.g(b'o') { 8..=11 => f.g(b'S') == 1 && f.g(b'd') == 0, 13 | 15 => f.g(b'n') == 0 && f.g(b'd') != 15, _ => f.g(b'd') != 15 }
    }
    t.p("dp-imm", "cccc 001o oooS nnnn dddd iiii iiii iiii", dp);
    t.p("dp-reg", "cccc 000o oooS nnnn dddd iiii itt0 mmmm", dp);
    t.p("dp-reg-shift", "cccc 000o oooS nnnn dddd ssss 0tt1 mmmm", |f| dp(f) && f.no_pc(b"nsm"));
    t.p("movw", "cccc 0011 0000 iiii dddd iiii iiii iiii", |f| f.no_pc(b"d"));
    t.p("movt", "cccc 0011 0100 iiii dddd iiii iiii iiii", |f| f.no_pc(b"d"));
    t.p("mul", "cccc 0000 000. dddd 0000 mmmm 1001 nnnn", |f| f.no_pc(b"dmn"));
    t.p("mla", "cccc 0000 001. dddd aaaa mmmm 1001 nnnn", |f| f.no_pc(b"damn"));
    t.p("mls", "cccc 0000 0110 dddd aaaa mmmm 1001 nnnn", |f| f.no_pc(b"damn"));
    t.p("umaal", "cccc 0000 0100 hhhh llll mmmm 1001 nnnn", |f| f.no_pc(b"hlmn") && f.g(b'h') != f.g(b'l'));
    t.p("mull", "cccc 0000 1ooS hhhh llll mmmm 1001 nnnn", |f| f.no_pc(b"hlmn") && f.g(b'h') != f.g(b'l'));
    t.p("smlaxy", "cccc 0001 0000 dddd aaaa mmmm 1..0 nnnn", |f| f.no_pc(b"damn"));
    t.p("smlawy", "cccc 0001 0010 dddd aaaa mmmm 1.00 nnnn", |f| f.no_pc(b"damn"));
    t.p("smulwy", "cccc 0001 0010 dddd 0000 mmmm 1.10 nnnn", |f| f.no_pc(b"dmn"));
    t.p("smlalxy", "cccc 0001 0100 hhhh llll mmmm 1..0 nnnn", |f| f.no_pc(b"hlmn") && f.g(b'h') != f.g(b'l'));
    t.p("smulxy", "cccc 0001 0110 dddd 0000 mmmm 1..0 nnnn", |f| f.no_pc(b"dmn"));
    t.p("qadd", "cccc 0001 0oo0 nnnn dddd 0000 0101 mmmm", |f| f.no_pc(b"ndm"));
    t.p("clz", "cccc 0001 0110 1111 dddd 1111 0001 mmmm", |f| f.no_pc(b"dm"));
    t.p("parallel", "cccc 0110 0uuu nnnn dddd 1111 ooo1 mmmm", |f| f.no_pc(b"ndm") && !matches!(f.g(b'u'), 0 | 4) && !matches!(f.g(b'o'), 5 | 6));
    t.p("pkh", "cccc 0110 1000 nnnn dddd iiii i.01 mmmm", |f| f.no_pc(b"ndm"));
    t.p("ssat", "cccc 0110 101w wwww dddd iiii i.01 nnnn", |f| f.no_pc(b"dn"));
    t.p("usat", "cccc 0110 111w wwww dddd iiii i.01 nnnn", |f| f.no_pc(b"dn"));
    t.p("ssat16", "cccc 0110 1010 wwww dddd 1111 0011 nnnn", |f| f.no_pc(b"dn"));
    t.p("usat16", "cccc 0110 1110 wwww dddd 1111 0011 nnnn", |f| f.no_pc(b"dn"));
    t.p("extend", "cccc 0110 1ooo nnnn dddd rr00 0111 mmmm", |f| f.no_pc(b"dm") && !matches!(f.g(b'o'), 1 | 5));
    t.p("sel", "cccc 0110 1000 nnnn dddd 1111 1011 mmmm", |f| f.no_pc(b"ndm"));
    t.p("rev", "cccc 0110 1o11 1111 dddd 1111 q011 mmmm", |f| f.no_pc(b"dm"));
    t.p("smlad", "cccc 0111 0000 dddd aaaa mmmm 0..1 nnnn", |f| f.no_pc(b"dmn"));
    t.p("smlald", "cccc 0111 0100 hhhh llll mmmm 0..1 nnnn", |f| f.no_pc(b"hlmn") && f.g(b'h') != f.g(b'l'));
    t.p("smmla", "cccc 0111 0101 dddd aaaa mmmm 00.1 nnnn", |f| f.no_pc(b"dmn"));
    t.p("smmls", "cccc 0111 0101 dddd aaaa mmmm 11.1 nnnn", |f| f.no_pc(b"damn"));
    t.p("sdiv", "cccc 0111 0001 dddd 1111 mmmm 0001 nnnn", |f| f.no_pc(b"dmn"));
    t.p("udiv", "cccc 0111 0011 dddd 1111 mmmm 0001 nnnn", |f| f.no_pc(b"dmn"));
    t.p("usada8", "cccc 0111 1000 dddd aaaa mmmm 0001 nnnn", |f| f.no_pc(b"dmn"));
    t.p("bitfield-extract", "cccc 0111 1.1w wwww dddd llll l101 nnnn", |f| f.no_pc(b"dn") && f.g(b'l') + f.g(b'w') <= 31);
    t.p("bfi", "cccc 0111 110w wwww dddd llll l001 nnnn", |f| f.no_pc(b"d") && f.g(b'w') >= f.g(b'l'));
    t.p("mrs-cpsr", "cccc 0001 0000 1111 dddd 0000 0000 0000", |f| f.no_pc(b"d"));
    t.p("msr-imm", "cccc 0011 0010 ss00 1111 iiii iiii iiii", |f| f.g(b's') != 0);
    t.p("msr-reg", "cccc 0001 0010 ss00 1111 0000 0000 nnnn", |f| f.g(b's') != 0 && f.no_pc(b"n"));
    t.p("nop-hints", "cccc 0011 0010 0000 1111 0000 0000 000.", always);
    t.p("sev", "cccc 0011 0010 0000 1111 0000 0000 0100", always);
    t.p("dbg", "cccc 0011 0010 0000 1111 0000 1111 ....", always);
    t.p("barriers", "1111 0101 0111 1111 1111 0000 01oo ....", |f| f.g(b'o') != 3);
    t.p("clrex", "1111 0101 0111 1111 1111 0000 0001 1111", always);
    t.p("udf", "1110 0111 1111 .... .... .... 1111 ....", always);
}

fn a32_memory(t: &mut Table) {
    t.class = "a32-mem"; t.isa = Isa::A32;
    fn writeback(f: &Fields) -> bool { f.g(b'P') == 0 || f.g(b'W') == 1 }
    fn base(f: &Fields) -> bool { !writeback(f) || f.g(b'n') != 15 && f.g(b'n') != f.g(b't') }
    t.m("ldr-str-imm", "cccc 010P U0WL nnnn tttt iiii iiii iiii", 4, |f| base(f) && f.no_pc(b"t"));
    t.m("ldrb-strb-imm", "cccc 010P U1WL nnnn tttt iiii iiii iiii", 1, |f| base(f) && f.no_pc(b"t"));
    t.m("ldr-str-reg", "cccc 011P U0WL nnnn tttt iiii ihh0 mmmm", 4, |f| base(f) && f.no_pc(b"tm"));
    t.m("ldrb-strb-reg", "cccc 011P U1WL nnnn tttt iiii ihh0 mmmm", 1, |f| base(f) && f.no_pc(b"tm"));
    t.m("ldrh-strh-imm", "cccc 000P U1WL nnnn tttt iiii 1011 iiii", 2, |f| base(f) && f.no_pc(b"t"));
    t.m("ldrh-strh-reg", "cccc 000P U0WL nnnn tttt 0000 1011 mmmm", 2, |f| base(f) && f.no_pc(b"tm"));
    t.m("ldrs-imm", "cccc 000P U1W1 nnnn tttt iiii 11h1 iiii", 2, |f| base(f) && f.no_pc(b"t"));
    t.m("ldrs-reg", "cccc 000P U0W1 nnnn tttt 0000 11h1 mmmm", 2, |f| base(f) && f.no_pc(b"tm"));
    fn pair(f: &Fields) -> bool {
        let (rt, n) = (f.g(b't'), f.g(b'n'));
        rt % 2 == 0 && rt != 14 && !(f.g(b'P') == 0 && f.g(b'W') == 1) && (!writeback(f) || n != 15 && n != rt && n != rt + 1)
    }
    t.m("ldrd-imm", "cccc 000P U1W0 nnnn tttt iiii 1101 iiii", 4, pair);
    t.m("strd-imm", "cccc 000P U1W0 nnnn tttt iiii 1111 iiii", 4, pair);
    t.m("ldrd-reg", "cccc 000P U0W0 nnnn tttt 0000 1101 mmmm", 4, |f| pair(f) && f.no_pc(b"m") && f.g(b'm') >> 1 != f.g(b't') >> 1);
    t.m("strd-reg", "cccc 000P U0W0 nnnn tttt 0000 1111 mmmm", 4, |f| pair(f) && f.no_pc(b"m"));
    t.m("ldm-stm", "cccc 100P U0WL nnnn 0lll llll llll llll", 4, |f| {
        let list = f.g(b'l');
        list != 0 && f.no_pc(b"n") && !(f.g(b'W') == 1 && list >> f.g(b'n') & 1 != 0)
    });
    t.m("ldrex", "cccc 0001 1001 nnnn tttt 1111 1001 1111", 4, |f| f.no_pc(b"nt"));
    t.m("ldrexb", "cccc 0001 1101 nnnn tttt 1111 1001 1111", 1, |f| f.no_pc(b"nt"));
    t.m("ldrexh", "cccc 0001 1111 nnnn tttt 1111 1001 1111", 2, |f| f.no_pc(b"nt"));
    t.m("ldrexd", "cccc 0001 1011 nnnn tttt 1111 1001 1111", 8, |f| f.no_pc(b"n") && f.g(b't') % 2 == 0 && f.g(b't') != 14);
    t.m("pld", "1111 0101 U.01 nnnn 1111 iiii iiii iiii", 1, |f| f.g(b'n') != 15);

    t.class = "a32-branch";
    t.add("ldr-pc", "cccc 010P U0W1 nnnn 1111 0000 0iii ii00", Setup::LoadTarget, It::Any, |f| (!writeback(f) || f.no_pc(b"n")) && !(f.g(b'P') == 0 && f.g(b'W') == 1) && f.no_pc(b"n"));
    t.add("ldm-pc", "cccc 100P U0W1 nnnn 1lll llll llll llll", Setup::LoadTarget, It::Any, |f| f.no_pc(b"n") && !(f.g(b'W') == 1 && f.word >> f.g(b'n') & 1 != 0));
}

fn a32_branch(t: &mut Table) {
    t.class = "a32-branch"; t.isa = Isa::A32;
    t.add("b-bl", "cccc 101. .... .... .... .... .... ....", Setup::Fence, It::Any, always);
    t.add("blx-imm", "1111 101. .... .... .... .... .... ....", Setup::Fence, It::Any, always);
    t.add("bx-blx", "cccc 0001 0010 1111 1111 1111 00l1 mmmm", Setup::Target, It::Any, |f| f.no_pc(b"m"));
    t.add("mov-pc", "cccc 0001 1010 0000 1111 0000 0000 mmmm", Setup::Target, It::Any, |f| f.no_pc(b"m"));
    t.add("add-pc-pc", "cccc 0010 1000 1111 1111 0000 iiii ii00", Setup::Fence, It::Any, always);
}

fn t16(t: &mut Table) {
    t.class = "t16"; t.isa = Isa::T16;
    t.add("shift-imm", "000o oiii iimm mddd", Setup::None, It::Any, |f| f.g(b'o') != 3 && !(f.g(b'o') == 0 && f.g(b'i') == 0));
    t.add("movs-reg", "0000 0000 00mm mddd", Setup::None, It::Never, always);
    t.p("add-sub", "0001 1.om mmnn nddd", always);
    t.p("imm8", "001o oddd iiii iiii", always);
    t.p("dp", "0100 00oo oomm mddd", always);
    t.p("add-hi", "0100 0100 dmmm mddd", |f| !matches!(f.g(b'd'), 13 | 15));
    t.p("cmp-hi", "0100 0101 nmmm mnnn", |f| f.no_pc(b"nm") && (f.g(b'n') >= 8 || f.g(b'm') >= 8));
    t.p("mov-hi", "0100 0110 dmmm mddd", |f| !matches!(f.g(b'd'), 13 | 15));
    t.p("ldr-literal", "0100 1ttt iiii iiii", always);
    t.m("ldr-str-reg", "0101 ooom mmnn nttt", 4, always);
    t.m("ldr-str-imm", "011b liii iinn nttt", 4, always);
    t.m("ldrh-strh-imm", "1000 liii iinn nttt", 2, always);
    t.add("ldr-str-sp", "1001 lttt iiii iiii", Setup::Stack, It::Any, always);
    t.p("adr-add-sp", "1010 sddd iiii iiii", always);
    t.p("sp-adjust", "1011 0000 oiii iiii", always);
    t.p("extend", "1011 0010 oomm mddd", always);
    t.p("rev", "1011 1010 oomm mddd", |f| f.g(b'o') != 2);
    t.add("push", "1011 010r rrrr rrrr", Setup::Stack, It::Any, |f| f.g(b'r') != 0);
    t.add("pop", "1011 1100 rrrr rrrr", Setup::Stack, It::Any, |f| f.g(b'r') != 0);
    t.p("hints", "1011 1111 000. 0000", always);
    t.m("stm", "1100 0nnn llll llll", 4, |f| { let (l, n) = (f.g(b'l'), f.g(b'n')); l != 0 && (l >> n & 1 == 0 || l.trailing_zeros() == n) });
    t.m("ldm", "1100 1nnn llll llll", 4, |f| f.g(b'l') != 0);
    t.p("udf", "1101 1110 iiii iiii", always);

    t.class = "t-branch";
    t.add("cbz", "1011 o0i1 iiii innn", Setup::Fence, It::Never, always);
    t.add("b-cond", "1101 cccc iiii iiii", Setup::Fence, It::Never, |f| f.g(b'c') < 14);
    t.add("b", "1110 0iii iiii iiii", Setup::Fence, It::Last, always);
    t.add("bx-blx", "0100 0111 lmmm m000", Setup::Target, It::Last, |f| f.no_pc(b"m"));
    t.add("mov-pc", "0100 0110 1mmm m111", Setup::Target, It::Last, |f| f.no_pc(b"m"));
    t.add("pop-pc", "1011 1101 rrrr rrrr", Setup::LoadTarget, It::Last, always);
}

fn t32_integer(t: &mut Table) {
    t.class = "t32-int"; t.isa = Isa::T32;
    // Rd = 15 selects the compares, Rn = 15 the moves.
    fn dp(f: &Fields) -> bool {
        let (o, d, n) = (f.g(b'o'), f.g(b'd'), f.g(b'n'));
        let compare = d == 15 && f.g(b'S') == 1 && matches!(o, 0 | 4 | 8 | 13);
        matches!(o, 0..=4 | 8 | 10 | 11 | 13 | 14) && (compare || !matches!(d, 13 | 15)) && (n == 15 && matches!(o, 2 | 3) || !matches!(n, 13 | 15))
    }
    t.p("dp-reg", "1110 101o oooS nnnn 0iii dddd iitt mmmm", |f| dp(f) && f.low(b"m"));
    t.p("pkh", "1110 1010 1100 nnnn 0iii dddd ii.0 mmmm", |f| f.low(b"ndm"));
    fn constant(f: &Fields) -> bool { !(matches!(f.g(b'i') >> 8, 1..=3) && f.g(b'i') & 0xff == 0) }
    t.p("dp-imm", "1111 0i0o oooS nnnn 0iii dddd iiii iiii", |f| dp(f) && constant(f));
    t.p("add-sp-imm", "1111 0i01 000S 1101 0iii dddd iiii iiii", |f| constant(f) && f.no_pc(b"d"));
    t.p("sub-sp-imm", "1111 0i01 101S 1101 0iii dddd iiii iiii", |f| constant(f) && f.no_pc(b"d"));
    t.p("addw", "1111 0i10 0000 nnnn 0iii dddd iiii iiii", |f| f.low(b"d"));
    t.p("subw", "1111 0i10 1010 nnnn 0iii dddd iiii iiii", |f| f.low(b"d"));
    t.p("movw", "1111 0i10 0100 iiii 0iii dddd iiii iiii", |f| f.low(b"d"));
    t.p("movt", "1111 0i10 1100 iiii 0iii dddd iiii iiii", |f| f.low(b"d"));
    t.p("sat", "1111 0011 u0s0 nnnn 0iii dddd ii0w wwww", |f| f.low(b"nd") && !(f.g(b's') == 1 && f.g(b'i') == 0));
    t.p("sat16", "1111 0011 u010 nnnn 0000 dddd 0000 wwww", |f| f.low(b"nd"));
    t.p("bitfield-extract", "1111 0011 u100 nnnn 0lll dddd ll0w wwww", |f| f.low(b"nd") && f.g(b'l') + f.g(b'w') <= 31);
    t.p("bfi", "1111 0011 0110 nnnn 0lll dddd ll0w wwww", |f| f.low(b"d") && f.g(b'n') != 13 && f.g(b'w') >= f.g(b'l'));
    t.p("shift-reg", "1111 1010 0ooS nnnn 1111 dddd 0000 mmmm", |f| f.low(b"ndm"));
    t.p("extend", "1111 1010 0ooo nnnn 1111 dddd 10rr mmmm", |f| f.g(b'o') < 6 && f.low(b"dm") && f.g(b'n') != 13);
    t.p("parallel", "1111 1010 1ooo nnnn 1111 dddd 0uuu mmmm", |f| f.low(b"ndm") && !matches!(f.g(b'o'), 3 | 7) && !matches!(f.g(b'u'), 3 | 7));
    t.p("qadd", "1111 1010 1000 nnnn 1111 dddd 10oo mmmm", |f| f.low(b"ndm"));
    t.p("rev", "1111 1010 1001 nnnn 1111 dddd 10oo mmmm", |f| f.low(b"dm") && f.g(b'n') == f.g(b'm'));
    t.p("sel", "1111 1010 1010 nnnn 1111 dddd 1000 mmmm", |f| f.low(b"ndm"));
    t.p("clz", "1111 1010 1011 nnnn 1111 dddd 1000 mmmm", |f| f.low(b"dm") && f.g(b'n') == f.g(b'm'));
    t.p("mul", "1111 1011 0ooo nnnn aaaa dddd 00pp mmmm", |f| {
        f.low(b"ndm") && f.g(b'a') != 13 && match (f.g(b'o'), f.g(b'p')) {
            (0, 0) | (1, _) | (2..=5, 0 | 1) | (7, 0) => true,
            (0, 1) | (6, 0 | 1) => f.g(b'a') != 15,
            _ => false,
        }
    });
    t.p("mul-long", "1111 1011 1ooo nnnn llll hhhh pppp mmmm", |f| {
        f.low(b"nlhm") && f.g(b'l') != f.g(b'h') && matches!((f.g(b'o'), f.g(b'p')), (0 | 2 | 4 | 6, 0) | (4, 8..=13) | (5, 12 | 13) | (6, 6))
    });
    t.p("div", "1111 1011 10o1 nnnn 1111 dddd 1111 mmmm", |f| f.low(b"ndm"));
    t.p("mrs-cpsr", "1111 0011 1110 1111 1000 dddd 0000 0000", |f| f.low(b"d"));
    t.p("msr-reg", "1111 0011 1000 nnnn 1000 ss00 0000 0000", |f| f.g(b's') != 0 && f.low(b"n"));
    t.p("hints", "1111 0011 1010 1111 1000 0000 0000 000.", always);
    t.p("barriers", "1111 0011 1011 1111 1000 1111 01oo ....", |f| f.g(b'o') != 3);
    t.p("clrex", "1111 0011 1011 1111 1000 1111 0010 1111", always);
    t.p("udf", "1111 0111 1111 .... 1010 .... .... ....", always);
}

fn t32_memory(t: &mut Table) {
    t.class = "t32-mem"; t.isa = Isa::T32;
    // `z` is the size, `S` the sign extension; word loads have no signed form.
    fn kind(f: &Fields) -> bool { f.g(b'z') != 3 && (f.g(b'S') == 0 || f.g(b'L') == 1 && f.g(b'z') != 2) }
    fn target(f: &Fields) -> bool { let x = f.g(b't'); x != 15 && (x != 13 || f.g(b'z') == 2) }
    t.m("imm12", "1111 100S 1zzL nnnn tttt iiii iiii iiii", 4, |f| kind(f) && target(f) && f.no_pc(b"n"));
    t.m("imm8", "1111 100S 0zzL nnnn tttt 1PUW iiii iiii", 4, |f| {
        let (p, u, w) = (f.g(b'P'), f.g(b'U'), f.g(b'W'));
        let unprivileged = p == 1 && u == 1 && w == 0;
        kind(f) && target(f) && f.no_pc(b"n") && (p, w) != (0, 0) && !(unprivileged && f.g(b't') == 13) && (w == 0 || f.g(b'n') != f.g(b't'))
    });
    t.m("reg", "1111 100S 0zzL nnnn tttt 0000 00ii mmmm", 4, |f| kind(f) && target(f) && f.no_pc(b"n") && f.low(b"m"));
    t.p("literal", "1111 100S Uzz1 1111 tttt iiii iiii iiii", |f| f.g(b'z') != 3 && !(f.g(b'S') == 1 && f.g(b'z') == 2) && target(f));
    fn pair(f: &Fields) -> bool {
        let (a, d, n) = (f.g(b't'), f.g(b'd'), f.g(b'n'));
        (f.g(b'P'), f.g(b'W')) != (0, 0) && f.low(b"td") && (f.g(b'W') == 0 || n != 15 && n != a && n != d) && if f.g(b'L') == 1 { a != d } else { n != 15 }
    }
    t.m("ldrd-strd", "1110 100P U1WL nnnn tttt dddd iiii iiii", 4, pair);
    fn list(f: &Fields) -> bool { let l = f.word & 0xffff; l.count_ones() >= 2 && f.no_pc(b"n") && !(f.g(b'W') == 1 && l >> f.g(b'n') & 1 != 0) }
    t.m("ldmia-stmia", "1110 1000 10WL nnnn 0l0l llll llll llll", 4, list);
    t.m("ldmdb-stmdb", "1110 1001 00WL nnnn 0l0l llll llll llll", 4, list);
    t.m("ldrex", "1110 1000 0101 nnnn tttt 1111 iiii iiii", 4, |f| f.no_pc(b"n") && f.low(b"t"));
    t.m("ldrexb", "1110 1000 1101 nnnn tttt 1111 0100 1111", 1, |f| f.no_pc(b"n") && f.low(b"t"));
    t.m("ldrexh", "1110 1000 1101 nnnn tttt 1111 0101 1111", 2, |f| f.no_pc(b"n") && f.low(b"t"));
    t.m("ldrexd", "1110 1000 1101 nnnn tttt dddd 0111 1111", 8, |f| f.no_pc(b"n") && f.low(b"td") && f.g(b't') != f.g(b'd'));
    t.m("pld", "1111 1000 1001 nnnn 1111 iiii iiii iiii", 1, |f| f.no_pc(b"n"));
}

fn t32_branch(t: &mut Table) {
    t.class = "t-branch"; t.isa = Isa::T32;
    t.add("b-cond-w", "1111 0icc ccii iiii 10j0 kiii iiii iiii", Setup::Fence, It::Never, |f| f.g(b'c') < 14);
    t.add("b-w", "1111 0iii iiii iiii 10i1 iiii iiii iiii", Setup::Fence, It::Last, always);
    t.add("bl", "1111 0iii iiii iiii 11i1 iiii iiii iiii", Setup::Fence, It::Last, always);
    t.add("blx-imm", "1111 0iii iiii iiii 11i0 iiii iiii iii0", Setup::Fence, It::Last, always);
    t.add("tbb-tbh", "1110 1000 1101 nnnn 1111 0000 000h mmmm", Setup::Fence, It::Last, |f| f.g(b'n') != 13 && f.low(b"m"));
    t.add("ldr-pc", "1111 1000 1101 nnnn 1111 0000 0iii ii00", Setup::LoadTarget, It::Last, |f| f.no_pc(b"n"));
    t.add("ldm-pc", "1110 1000 10W1 nnnn 100l llll llll llll", Setup::LoadTarget, It::Last, |f| f.g(b'l') != 0 && f.no_pc(b"n") && !(f.g(b'W') == 1 && f.word >> f.g(b'n') & 1 != 0));
}

/// VFP patterns are A32; the T32 forms are the same words with condition `1110`.
fn vfp(t: &mut Table) {
    t.isa = Isa::A32; t.class = "vfp-arith";
    t.p("vmla-vmls", "cccc 1110 0.00 .... .... 101. ...0 ....", always);
    t.p("vnmla-vnmls", "cccc 1110 0.01 .... .... 101. ...0 ....", always);
    t.p("vmul-vnmul", "cccc 1110 0.10 .... .... 101. ...0 ....", always);
    t.p("vadd-vsub", "cccc 1110 0.11 .... .... 101. ...0 ....", always);
    t.p("vdiv", "cccc 1110 1.00 .... .... 101. .0.0 ....", always);
    t.p("vfnma-vfnms", "cccc 1110 1.01 .... .... 101. ...0 ....", always);
    t.p("vfma-vfms", "cccc 1110 1.10 .... .... 101. ...0 ....", always);
    t.p("vmov-imm", "cccc 1110 1.11 .... .... 101. 0000 ....", always);
    t.p("vmov-vabs-vneg-vsqrt", "cccc 1110 1.11 000. .... 101. .1.0 ....", always);
    t.p("vcmp", "cccc 1110 1.11 0100 .... 101. .1.0 ....", always);
    t.p("vcmp-zero", "cccc 1110 1.11 0101 .... 101. .100 0000", always);

    t.class = "vfp-convert";
    t.p("vcvt-half", "cccc 1110 1.11 001. .... 1010 .1.0 ....", always);
    t.p("vcvt-single-double", "cccc 1110 1.11 0111 .... 101. 11.0 ....", always);
    t.p("vcvt-from-int", "cccc 1110 1.11 1000 .... 101. .1.0 ....", always);
    t.p("vcvt-to-int", "cccc 1110 1.11 110. .... 101. .1.0 ....", always);
    t.p("vcvt-fixed", "cccc 1110 1.11 1.1. .... 101. x1i0 iiii", |f| {
        // `i` reads as i:imm4, the encoding is imm4:i.
        let imm = (f.g(b'i') & 15) << 1 | f.g(b'i') >> 4;
        imm <= if f.g(b'x') == 1 { 32 } else { 16 }
    });

    t.class = "vfp-move";
    t.p("vmov-core-single", "cccc 1110 000. .... tttt 1010 .001 0000", |f| f.no_pc(b"t"));
    t.p("vmov-to-lane", "cccc 1110 0oo0 .... tttt 1011 .qq1 0000", |f| f.no_pc(b"t"));
    t.p("vmov-from-lane", "cccc 1110 Uoo1 .... tttt 1011 .qq1 0000", |f| f.no_pc(b"t"));
    t.p("vdup-core", "cccc 1110 1.Q0 dddv tttt 1011 .0.1 0000", |f| f.no_pc(b"t") && !(f.g(b'Q') == 1 && f.g(b'v') == 1));
    t.p("vmov-two-singles", "cccc 1100 010L uuuu tttt 1010 00m1 mmmm", |f| f.no_pc(b"ut") && !(f.g(b'L') == 1 && f.g(b'u') == f.g(b't')) && f.g(b'm') != 31);
    t.p("vmov-two-double", "cccc 1100 010L uuuu tttt 1011 00.1 ....", |f| f.no_pc(b"ut") && !(f.g(b'L') == 1 && f.g(b'u') == f.g(b't')));
    t.p("vmrs-fpscr", "cccc 1110 1111 0001 tttt 1010 0001 0000", always);
    t.p("vmsr-fpscr", "cccc 1110 1110 0001 tttt 1010 0001 0000", |f| f.no_pc(b"t"));

    t.class = "vfp-mem";
    t.m("vldr-vstr", "cccc 1101 .D0L nnnn dddd 101z iiii iiii", 4, always);
    fn multiple(f: &Fields) -> bool {
        let (count, d) = (f.g(b'i'), f.g(b'd'));
        if f.g(b'z') == 1 { count % 2 == 0 && (2..=32).contains(&count) && (f.g(b'D') << 4 | d) + count / 2 <= 32 }
        else { count != 0 && (d << 1 | f.g(b'D')) + count <= 32 }
    }
    t.m("vldmia-vstmia", "cccc 1100 1DWL nnnn dddd 101z iiii iiii", 4, |f| multiple(f) && !(f.g(b'W') == 1 && f.g(b'n') == 15));
    t.m("vldmdb-vstmdb", "cccc 1101 0D1L nnnn dddd 101z iiii iiii", 4, |f| multiple(f) && f.no_pc(b"n"));
}

fn neon(t: &mut Table) {
    t.isa = Isa::A32;
    // Q forms with odd registers are UNDEFINED, which is worth checking but not three quarters of
    // the time; these patterns keep them valid and "any" covers the whole space.
    fn even(f: &Fields) -> bool { f.g(b'Q') == 0 || !(f.g(b'v') == 1 || f.g(b'w') == 1 || f.g(b'x') == 1) }
    t.class = "neon-3same";
    t.p("integer", "1111 001. 0.ss ...v ...w oooo .Q.o ...x", |f| even(f) && f.g(b'o') >> 1 != 12 && f.g(b'o') < 26);
    t.p("float", "1111 001. 0..0 ...v ...w 11oo .Q.o ...x", even);
    t.p("bitwise", "1111 001. 0... ...v ...w 0001 .Q.1 ...x", even);
    t.p("saturating-multiply", "1111 001. 0.ss ...v ...w 1011 .Q.0 ...x", |f| even(f) && matches!(f.g(b's'), 1 | 2));
    t.class = "neon-3diff";
    t.p("long", "1111 001. 1.ss ...0 ...w oooo .0.0 ....", |f| f.g(b's') != 3 && !(!matches!(f.g(b'o'), 4 | 6) && f.g(b'w') == 1));
    t.class = "neon-scalar";
    t.p("scalar", "1111 001Q 1.ss ...v ...w oooo .1.0 ....", |f| matches!(f.g(b's'), 1 | 2) && !(f.g(b'Q') == 1 && (f.g(b'v') == 1 || f.g(b'w') == 1)));
    t.class = "neon-shift";
    t.p("shift", "1111 001. 1.ii iiii ...w oooo LQ.1 ...x", |f| (f.g(b'L') == 1 || f.g(b'i') >> 3 != 0) && !(f.g(b'Q') == 1 && f.g(b'o') < 8 && (f.g(b'w') == 1 || f.g(b'x') == 1)));
    t.p("modified-immediate", "1111 001. 1.00 0... ...w .... 0Q.1 ....", |f| f.g(b'Q') == 0 || f.g(b'w') == 0);
    t.class = "neon-2misc";
    // VTRN, VUZP, VZIP and VSWP with both operands equal leave the registers UNKNOWN.
    fn permute(f: &Fields) -> bool { !(f.g(b'b') == 2 && f.g(b'o') < 4 && f.g(b'd') == f.g(b'm') && f.g(b'w') == f.g(b'x')) }
    t.p("two-register", "1111 0011 1d11 ssbb dddw 0ooo oQm0 mmmx", |f| {
        permute(f) && (f.g(b'Q') == 0 || f.g(b'w') == 0 && f.g(b'x') == 0)
    });
    t.p("vext", "1111 0010 1.11 ...v ...w iiii .Q.0 ...x", even);
    t.p("vtbl", "1111 0011 1.11 nnnn .... 10ll N..0 ....", |f| (f.g(b'N') << 4 | f.g(b'n')) + f.g(b'l') < 32);
    t.p("vdup-lane", "1111 0011 1.11 .... ...w 1100 0Q.0 ....", |f| f.g(b'Q') == 0 || f.g(b'w') == 0);
    t.class = "neon-any";
    t.p("any", "1111 001u D.bb nnnn dddd oooo Nqme mmmm", |f| {
        let special = f.g(b'D') == 1 && f.g(b'b') == 3 && f.g(b'e') == 0;
        let (o, w) = (f.g(b'o'), f.word);
        let same = (w >> 22 & 1, w >> 12 & 15) == (w >> 5 & 1, w & 15);
        // Leave out the UNPREDICTABLE table lookups and permutes with equal registers.
        !(special && f.g(b'u') == 1 && (o >> 2 == 2 && (f.g(b'N') << 4 | f.g(b'n')) + (o & 3) > 31 || o < 4 && same))
    });
    t.class = "neon-mem";
    fn multiple(f: &Fields) -> bool {
        // Registers used and their spacing, by type.
        let (regs, inc, align_ok) = match f.g(b't') {
            0 => (4, 1, true), 1 => (4, 2, true), 2 => (4, 1, true), 3 => (4, 2, true), 4 => (3, 1, f.g(b'a') < 2), 5 => (3, 2, f.g(b'a') < 2),
            6 => (3, 1, f.g(b'a') < 2), 7 => (1, 1, f.g(b'a') < 2), 8 => (2, 1, f.g(b'a') != 3), 9 => (2, 2, f.g(b'a') != 3), 10 => (2, 1, f.g(b'a') != 3), _ => return false,
        };
        let last = f.g(b'D') * 16 + f.g(b'd') + match f.g(b't') { 3 => 3, _ => (regs - 1) * inc };
        align_ok && last < 32 && f.no_pc(b"n") && (f.g(b'z') != 3 || matches!(f.g(b't'), 2 | 6 | 7 | 10))
    }
    t.m("vld-vst-multiple", "1111 0100 0DL0 nnnn dddd tttt zzaa mmmm", 32, multiple);
    fn lane(f: &Fields) -> bool {
        let (z, i, count) = (f.g(b'z'), f.g(b'i'), f.g(b'e') + 1);
        let (step, ok) = match (z, count) {
            (0, 1) => (1, i & 1 == 0), (1, 1) => (1, i & 2 == 0), (2, 1) => (1, i & 4 == 0 && matches!(i & 3, 0 | 3)),
            (0, 2) => (1, true), (1, 2) => (1 + (i >> 1 & 1), true), (2, 2) => (1 + (i >> 2 & 1), i & 2 == 0),
            (0, 3) => (1, i & 1 == 0), (1, 3) => (1 + (i >> 1 & 1), i & 1 == 0), (2, 3) => (1 + (i >> 2 & 1), i & 3 == 0),
            (0, _) => (1, true), (1, _) => (1 + (i >> 1 & 1), true), _ => (1 + (i >> 2 & 1), i & 3 != 3),
        };
        z != 3 && ok && f.no_pc(b"n") && f.g(b'D') * 16 + f.g(b'd') + (count - 1) * step < 32
    }
    t.m("vld-vst-lane", "1111 0100 1DL0 nnnn dddd zzee iiii mmmm", 16, lane);
    t.m("vld-all-lanes", "1111 0100 1D10 nnnn dddd 11ee zzTa mmmm", 16, |f| {
        let (z, count, step) = (f.g(b'z'), f.g(b'e') + 1, f.g(b'T') + 1);
        let ok = match count { 1 => z != 3 && !(z == 0 && f.g(b'a') == 1), 2 => z != 3, 3 => z != 3 && f.g(b'a') == 0, _ => !(z == 3 && f.g(b'a') == 0) };
        let span = if count == 1 { step - 1 } else { (count - 1) * step };
        ok && f.no_pc(b"n") && f.g(b'D') * 16 + f.g(b'd') + span < 32
    });
}
