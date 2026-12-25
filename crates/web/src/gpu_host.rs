//! What the GPU worker (web/gpu/host.js) calls, and how a CPU core waits for it.
use crate::{machine, notify, wait};
use n42_core::gpu::formats::Pvrtc;
use n42_core::gpu::protocol::{Gl, Op, Park, operations};
use n42_core::gpu::shader::{self, Options, Stage};
use n42_core::gpu::surface::Written;
use std::cell::RefCell;
use std::sync::atomic::AtomicU32;

/// For `Config::gl`.
pub struct Sleep;
impl Park for Sleep {
    fn wait(&self, word: &AtomicU32, expected: u32, max_ns: u64) { wait(word, expected, max_ns as f64 / 1e6) }
    fn wake(&self, word: &AtomicU32) { notify(word) }
}
fn gl() -> Option<&'static Gl> { Some(&**machine()?.gl()?) }

thread_local! {
    /// Strings returned to JavaScript; valid until the next call on this thread that returns strings.
    static TEXTS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}
/// Writes address and length of each text, then `numbers`, to `out`.
/// # Safety
/// `out` points to enough writable words.
unsafe fn give(out: *mut u32, texts: Vec<String>, numbers: &[u32]) {
    let words = texts.iter().flat_map(|t| [t.as_ptr() as u32, t.len() as u32]).chain(numbers.iter().copied());
    // SAFETY: promised by the caller.
    for (i, word) in words.enumerate() { unsafe { out.add(i).write(word) } }
    // Moving a `String` does not move its text.
    TEXTS.set(texts);
}
/// # Safety
/// `at` points to `len` readable bytes that nobody writes during the call.
unsafe fn bytes<'a>(at: *const u8, len: usize) -> &'a [u8] {
    // SAFETY: promised by the caller.
    if len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(at, len) } }
}

/// Address of the arena of docs/gles-protocol.md; null until the machine exists.
#[unsafe(no_mangle)]
extern "C" fn gpu_ring() -> *const u8 { gl().map_or(std::ptr::null(), |gl| gl.arena().base()) }
/// Operations in order, one per line: name, space, argument letters or `-`. Address and length go to
/// `out[0..2]`.
/// # Safety
/// `out` points to two writable words.
#[unsafe(no_mangle)]
unsafe extern "C" fn gpu_operations(out: *mut u32) {
    let line = |op: &Op| format!("{} {}", op.name, if op.args.is_empty() { "-" } else { op.args });
    let names = operations().iter().map(line).collect::<Vec<_>>().join("\n");
    // SAFETY: promised by the caller.
    unsafe { give(out, vec![names], &[]) }
}

const GL_FRAGMENT_SHADER: u32 = 0x8b30;
const GL_VERTEX_SHADER: u32 = 0x8b31;

/// Translates one shader. Returns 0 if the guest's source is wrong. `out`: text (address, length), log
/// (address, length), mask of colour attachments it reads, clip distances it writes, GLSL version.
/// # Safety
/// `source` points to `len` readable bytes and `out` to seven writable words.
#[unsafe(no_mangle)]
unsafe extern "C" fn gpu_translate_shader(kind: u32, source: *const u8, len: usize, out: *mut u32) -> u32 {
    let stage = match kind { GL_VERTEX_SHADER => Stage::Vertex, GL_FRAGMENT_SHADER => Stage::Fragment, _ => return 0 };
    // SAFETY: promised by the caller, here and below.
    match shader::compile(unsafe { bytes(source, len) }, stage, &Options::default()) {
        Ok(s) => {
            let numbers = [s.fetch_mask.into(), s.clip_distances.into(), s.version];
            unsafe { give(out, vec![s.text(0), s.log], &numbers) }
            1
        }
        Err(log) => { unsafe { give(out, vec![String::new(), log], &[0; 3]) } 0 }
    }
}
/// Pairs two shaders, given as the guest wrote them. Returns 0 if they do not match. `out`: vertex
/// text, fragment text and log (address and length each), mask of colour attachments that are read,
/// emulated clip distances.
/// # Safety
/// The sources point to that many readable bytes and `out` to eight writable words.
#[unsafe(no_mangle)]
unsafe extern "C" fn gpu_link_shaders(vertex: *const u8, vertex_len: usize, fragment: *const u8, fragment_len: usize, out: *mut u32) -> u32 {
    // SAFETY: promised by the caller, here and below.
    let (vertex, fragment) = unsafe { (bytes(vertex, vertex_len), bytes(fragment, fragment_len)) };
    let options = Options::default();
    let linked = shader::compile(vertex, Stage::Vertex, &options)
        .and_then(|v| shader::link(&v, &shader::compile(fragment, Stage::Fragment, &options)?));
    match linked {
        Ok(p) => {
            let numbers = [p.fetch_mask.into(), p.emulated_clip_distances.into()];
            unsafe { give(out, vec![p.vertex, p.fragment, String::new()], &numbers) }
            1
        }
        Err(log) => { unsafe { give(out, vec![String::new(), String::new(), log], &[0; 2]) } 0 }
    }
}
/// Host name of a guest attribute or uniform.
/// # Safety
/// For these three: `text` points to `len` readable bytes and `out` to two writable words.
#[unsafe(no_mangle)]
unsafe extern "C" fn gpu_host_name(text: *const u8, len: usize, version: u32, out: *mut u32) {
    // SAFETY: promised by the caller.
    unsafe { give(out, vec![shader::host_name(&String::from_utf8_lossy(bytes(text, len)), version).into_owned()], &[]) }
}
/// Guest name of a host attribute or uniform. Returns 0 for names that the translator added.
/// # Safety
/// As for `gpu_host_name`.
#[unsafe(no_mangle)]
unsafe extern "C" fn gpu_guest_name(text: *const u8, len: usize, out: *mut u32) -> u32 {
    // SAFETY: promised by the caller, here and below.
    let text = String::from_utf8_lossy(unsafe { bytes(text, len) });
    let Some(name) = shader::guest_name(&text) else { return 0 };
    unsafe { give(out, vec![name.into_owned()], &[]) }
    1
}
/// A host compiler or linker log in terms of the guest's names.
/// # Safety
/// As for `gpu_host_name`.
#[unsafe(no_mangle)]
unsafe extern "C" fn gpu_guest_log(text: *const u8, len: usize, out: *mut u32) {
    // SAFETY: promised by the caller.
    unsafe { give(out, vec![shader::guest_log(&String::from_utf8_lossy(bytes(text, len))).into_owned()], &[]) }
}
/// Decodes one level of a PVRTC texture to RGBA8. Returns 0 for other formats and bad sizes.
/// # Safety
/// `source` points to `source_len` readable bytes and `out` to `out_len` writable bytes.
#[unsafe(no_mangle)]
unsafe extern "C" fn gpu_decode_texture(
    internal: u32, width: usize, height: usize, source: *const u8, source_len: usize, out: *mut u8, out_len: usize,
) -> u32 {
    let Some(format) = Pvrtc::from_gl(internal) else { return 0 };
    // SAFETY: promised by the caller.
    let (source, out) = unsafe { (bytes(source, source_len), std::slice::from_raw_parts_mut(out, out_len)) };
    format.decode(source, width, height, out).is_ok() as u32
}

// ---- Surfaces: thin wrappers of `SurfaceTable`; unknown ids answer "nothing to do" ----

/// `out[0..2]`: first row and number of rows to upload. Returns 0 if the texture is current.
/// # Safety
/// `out` points to two writable words.
#[unsafe(no_mangle)]
unsafe extern "C" fn gpu_surface_dirty(id: u32, out: *mut u32) -> u32 {
    let Some((first, count)) = gl().and_then(|gl| gl.surfaces().take_dirty(id)) else { return 0 };
    // SAFETY: promised by the caller.
    unsafe { out.write(first); out.add(1).write(count) }
    1
}
/// # Safety
/// `out` points to `len` writable bytes.
#[unsafe(no_mangle)]
unsafe extern "C" fn gpu_surface_read(id: u32, first: u32, out: *mut u8, len: usize) -> u32 {
    let (Some(gl), Some(machine)) = (gl(), machine()) else { return 0 };
    // SAFETY: promised by the caller.
    let out = unsafe { std::slice::from_raw_parts_mut(out, len) };
    gl.surfaces().read_rows(&machine.ram, id, first, out) as u32
}
/// Returns the version of the image, 0 for an unknown surface.
#[unsafe(no_mangle)]
extern "C" fn gpu_surface_rendered(id: u32) -> u32 { gl().map_or(0, |gl| gl.surfaces().mark_rendered(id)) }
/// Returns 1 if the texture is newer than guest memory.
#[unsafe(no_mangle)]
extern "C" fn gpu_surface_wants_write_back(id: u32) -> u32 { gl().is_some_and(|gl| gl.surfaces().rendered(id)) as u32 }
/// `version` is 0 for all but the last part of an image. Returns 0 when written, 1 when the pages have another owner now, 2 for an unknown surface.
/// # Safety
/// `data` points to `len` readable bytes.
#[unsafe(no_mangle)]
unsafe extern "C" fn gpu_surface_write(id: u32, first: u32, data: *const u8, len: usize, version: u32) -> u32 {
    let (Some(gl), Some(machine)) = (gl(), machine()) else { return 2 };
    // SAFETY: promised by the caller.
    match gl.surfaces().write_rows(&machine.ram, id, first, unsafe { bytes(data, len) }, version) {
        Written::Done => 0,
        Written::Stale => 1,
        Written::Unknown => 2,
    }
}
/// Returns 1 if that was the last mapping and the texture can be freed.
#[unsafe(no_mangle)]
extern "C" fn gpu_surface_detach(id: u32, owner: u32) -> u32 { gl().is_some_and(|gl| gl.surfaces().detach(id, owner)) as u32 }
/// The surface whose first pixel is at physical address `pa`, or 0.
#[unsafe(no_mangle)]
extern "C" fn gpu_surface_find(pa: u32) -> u32 {
    gl().and_then(|gl| gl.surfaces().find(pa)).map_or(0, |(id, offset)| if offset == 0 { id } else { 0 })
}
