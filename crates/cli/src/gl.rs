//! A GPU worker that draws nothing: it takes every record from the ring at once and answers the calls that wait for
//! a value, so that the guest's graphics library works in a run without a browser. The display stays empty.
use n42_core::cpu::{CpuState, Trap};
use n42_core::gpu::{HVC_GLES, protocol::{Gl, Op, Park, operations, status}};
use crate::Processes;
use n42_core::bus::Ctx;
use n42_core::machine::{Hypercall, HypercallResult};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Arena offsets, from docs/gles-protocol.md section 8.
const RING_WORDS: u32 = 0x08;
const RING: u32 = 0x0c;
const GPU_STATE: u32 = 0x1c;
const HEAD: u32 = 0x40;
const TAIL: u32 = 0x80;
const PADDING: u32 = 0xffff;
/// n42Attach, the first call of every process.
const ATTACH: u32 = 1;

#[derive(Default)]
pub struct Parking { lock: Mutex<()>, changed: Condvar }
impl Parking {
    fn wait(&self, word: &AtomicU32, expected: u32, max_ns: u64) {
        let guard = self.lock.lock().unwrap();
        if word.load(Acquire) == expected { drop(self.changed.wait_timeout(guard, Duration::from_nanos(max_ns)).unwrap()) }
    }
    fn wake(&self) {
        // Taken so that a thread between its check and its sleep does not miss the wake-up.
        drop(self.lock.lock().unwrap());
        self.changed.notify_all();
    }
}
pub struct Threads(pub Arc<Parking>);
impl Park for Threads {
    fn wait(&self, word: &AtomicU32, expected: u32, max_ns: u64) { self.0.wait(word, expected, max_ns) }
    fn wake(&self, _: &AtomicU32) { self.0.wake() }
}

/// Until `on` is set, tells the window server that there is no GPU. It then draws on the CPU: slow, but the
/// display shows it. Other processes always get their contexts, because SpringBoard crashes without one.
pub struct Late { pub gl: Arc<Gl>, pub on: Arc<AtomicBool> }
impl Hypercall for Late {
    fn call(&self, ctx: &Ctx, cpu: &mut CpuState, number: u32) -> Result<HypercallResult, Trap> {
        if number != HVC_GLES { return Err(Trap::Undefined) }
        let refused = cpu.r[0] == ATTACH && !self.on.load(Relaxed)
            && Processes::current(ctx.ram, cpu.cp15.ttbr1, cpu).is_some_and(|(name, _)| name == "backboardd");
        cpu.r[0] = if !refused { self.gl.call(cpu, ctx.ram, cpu.r[0], cpu.r[1], cpu.r[2]).map_err(Trap::Fault)? } else { status::NO_RESOURCES };
        Ok(HypercallResult::Done)
    }
}

pub struct Discard<'a> {
    gl: &'a Gl, parking: &'a Parking, ops: Vec<Op>, tail: u32,
    /// API of each context.
    contexts: HashMap<u32, u32>,
    /// Numbers handed out for the names of uniforms and attributes, per program.
    locations: HashMap<(u32, Vec<u8>), i32>,
    counts: Vec<u64>,
}
impl<'a> Discard<'a> {
    pub fn new(gl: &'a Gl, parking: &'a Parking) -> Self {
        let ops = operations();
        let counts = vec![0; ops.len()];
        let new = Self { gl, parking, ops, tail: 0, contexts: HashMap::new(), locations: HashMap::new(), counts };
        new.word(GPU_STATE).store(1, Release);
        new
    }
    fn word(&self, offset: u32) -> &AtomicU32 {
        assert!(offset.is_multiple_of(4));
        // SAFETY: offsets come from the ring, which only the host writes; the arena lives as long as `gl`.
        unsafe { AtomicU32::from_ptr(self.gl.arena().base().add(offset as usize).cast()) }
    }
    fn get(&self, offset: u32) -> u32 { self.word(offset).load(Relaxed) }
    /// The bytes behind a pointer argument.
    #[allow(clippy::mut_from_ref)]
    fn bytes(&self, at: u32) -> &mut [u8] {
        let (offset, len) = (self.get(at), self.get(at + 4));
        if offset == 0 || len == u32::MAX { return &mut [] }
        // SAFETY: a payload or output buffer belongs to this thread until the record is released or answered.
        unsafe { std::slice::from_raw_parts_mut(self.gl.arena().base().add(offset as usize), len as usize) }
    }
    fn put(&self, at: u32, values: &[u32]) {
        for (to, v) in self.bytes(at).chunks_exact_mut(4).zip(values) { to.copy_from_slice(&v.to_le_bytes()) }
    }

    /// Consumes everything in the ring; sleeps for up to 10 ms if it is empty.
    pub fn run(&mut self) {
        let head = self.word(HEAD).load(Acquire);
        if head == self.tail { return self.parking.wait(self.word(HEAD), head, 10_000_000) }
        let mask = self.get(RING_WORDS) - 1;
        while self.tail != head {
            let record = self.get(RING) + (self.tail & mask) * 4;
            let (len, op, context, reply) = (self.get(record), self.get(record + 4), self.get(record + 8), self.get(record + 16));
            if op != PADDING {
                self.counts[op as usize] += 1;
                let value = self.execute(op, context, record + 24);
                if reply != 0 {
                    self.word(reply + 4).store(value, Relaxed);
                    self.word(reply).store(2, Release);
                }
            }
            self.tail = self.tail.wrapping_add(len);
        }
        self.word(TAIL).store(self.tail, Release);
        self.parking.wake();
    }
    fn execute(&mut self, op: u32, context: u32, a: u32) -> u32 {
        let name = self.ops[op as usize].name;
        let arg = |n: u32| self.get(a + n * 4);
        match name {
            "n42ContextCreate" => { let api = arg(0); self.contexts.insert(context, api); }
            "n42ContextDestroy" => { self.contexts.remove(&context); }
            "n42SurfaceDestroy" => { self.gl.surfaces().detach(arg(0), arg(1)); }
            "n42Log" => eprintln!("[gl] guest: {}", String::from_utf8_lossy(self.bytes(a + 4))),
            "glGetString" => {
                let text = string(arg(0), self.contexts.get(&context) == Some(&1));
                let out = self.bytes(a + 4);
                let len = text.len().min(out.len().saturating_sub(1));
                out[..len].copy_from_slice(&text.as_bytes()[..len]);
                return len as u32;
            }
            "glGetIntegerv" => { let v = limit(arg(0)); self.put(a + 4, v) }
            "glGetFloatv" => { let v: Vec<_> = limit(arg(0)).iter().map(|v| (*v as f32).to_bits()).collect(); self.put(a + 4, &v) }
            "glGetShaderiv" => { let v = [(arg(1) == 0x8b81) as u32]; self.put(a + 8, &v) }
            "glGetProgramiv" => { let v = [matches!(arg(1), 0x8b82 | 0x8b83) as u32]; self.put(a + 8, &v) }
            "glGetShaderPrecisionFormat" => {
                let float = arg(1) <= 0x8df2;
                self.put(a + 8, if float { &[127, 127] } else { &[31, 30] });
                self.put(a + 16, &[if float { 23 } else { 0 }]);
            }
            // Which names a program really uses is known only after translating it, so every name exists.
            "glGetUniformLocation" | "glGetAttribLocation" => {
                let key = (arg(0), self.bytes(a + 4).to_vec());
                let next = self.locations.keys().filter(|(program, _)| *program == key.0).count() as i32;
                return *self.locations.entry(key).or_insert(next) as u32;
            }
            "glDeleteProgram" => { let program = arg(0); self.locations.retain(|(p, _), _| *p != program) }
            "glGetSynciv" | "glGetSyncivAPPLE" => {
                let v = match arg(1) { 0x9112 => 0x9116, 0x9113 => 0x9117, 0x9114 => 0x9119, _ => 0 };
                self.put(a + 12, &[1]);
                self.put(a + 20, &[v]);
            }
            "glGetQueryObjectuiv" | "glGetQueryObjectuivEXT" | "glGetQueryObjectivEXT" => { let v = [(arg(1) == 0x8867) as u32]; self.put(a + 8, &v) }
            "glCheckFramebufferStatus" | "glCheckFramebufferStatusOES" => return 0x8cd5,
            "glClientWaitSync" | "glClientWaitSyncAPPLE" => return 0x911a,
            "glTestFenceAPPLE" | "glTestObjectAPPLE" => return 1,
            _ if name.starts_with("glIs") => return 1,
            // Outputs were zeroed, and zero stands for success where a value is returned.
            _ => {}
        }
        0
    }
    /// How often each operation arrived, most frequent first.
    pub fn report(&self) {
        let mut used: Vec<_> = self.ops.iter().zip(&self.counts).filter(|(_, n)| **n != 0).collect();
        used.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
        for (op, n) in used { eprintln!("[gl] {n:9} {}", op.name) }
    }
}

/// The same answers as web/gpu/limits.js, for the values that do not depend on state.
fn limit(name: u32) -> &'static [u32] {
    match name {
        0x0d33 | 0x851c | 0x84e8 => &[4096],
        0x0d3a => &[4096, 4096],
        0x8872 | 0x8b4c | 0x8b4d | 0x0d31 | 0x84e2 | 0x0d38 | 0x0d39 | 0x8dfc => &[8],
        0x8869 | 0x84ff => &[16],
        0x8dfb => &[128], 0x8b4a => &[512], 0x8dfd => &[64], 0x8b49 => &[256], 0x8b4b | 0x0d36 => &[32],
        0x8dfa | 0x8cdf | 0x8824 => &[1],
        0x0d50 | 0x8d57 | 0x86a4 | 0x0cf5 | 0x0d05 => &[4],
        0x846d | 0x0b12 => &[1, 511],
        0x846e | 0x0b22 => &[1, 1],
        0x8b9a => &[0x1401], 0x8b9b => &[0x80e1], 0x8d6b => &[u32::MAX], 0x0d32 => &[6], 0x8842 => &[11], 0x84fd => &[2],
        0x0d52..=0x0d55 => &[8], 0x84e0 | 0x84e1 => &[0x84c0],
        _ => &[0],
    }
}
fn string(name: u32, es1: bool) -> String {
    match name {
        0x1f00 => "Imagination Technologies".into(),
        0x1f01 => "PowerVR SGX 543".into(),
        0x1f02 => if es1 { "OpenGL ES-CM 1.1 IMGSGX543-129" } else { "OpenGL ES 2.0 IMGSGX543-129" }.into(),
        0x8b8c if !es1 => "OpenGL ES GLSL ES 1.00".into(),
        0x1f03 => {
            // Taken from the browser's renderer, so that the guest sees one list everywhere.
            const LIMITS: &str = include_str!("../../../web/gpu/limits.js");
            let names = |list: &str| {
                let text = LIMITS.split_once(&format!("const {list} = [")).and_then(|(_, rest)| rest.split_once("];"));
                text.expect("limits.js names its extensions").0.split('\'').skip(1).step_by(2)
                    .filter(|e| !es1 || *e != "GL_OES_compressed_paletted_texture").map(|e| format!("{e} ")).collect::<String>()
            };
            let last = if es1 { "" } else { "GL_EXT_pvrtc_sRGB " };
            names("COMMON") + &names(if es1 { "ES1" } else { "ES2" }) + &names("PVRTC") + last
        }
        _ => String::new(),
    }
}
