//! Translates guest GLSL ES 1.00 / 3.00 into GLSL ES 3.00 for WebGL2.
//!
//! The guest source is fully preprocessed here, so extension macros, conditionals and line numbers
//! are the guest's own. Precision qualifiers are dropped and everything defaults to `highp`, so the
//! two stages always agree on the precision of a uniform, which WebGL2 requires.
//!
//! Names: `host_name` maps a guest attribute/uniform name to the name used in the translated source
//! and `guest_name` maps it back. Names starting with `_gi_` are added by the translator:
//! `_gi_fb<N>` is a `sampler2D` that must hold a copy of colour attachment N at the same pixel
//! positions (framebuffer fetch, see `Shader::fetch_mask`), and `_gi_clip_mask` is an `int` holding
//! the enabled GL_CLIP_DISTANCEi bits (only without native clip distances).
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::rc::Rc;

const MAX_SOURCE: usize = 1 << 20;
const MAX_TOKENS: usize = 1 << 20;
const MAX_DEPTH: usize = 64;
const MAX_DRAW_BUFFERS: u32 = 8;
const MAX_CLIP_DISTANCES: u32 = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    Vertex,
    Fragment,
}

/// Extensions of the guest GPU whose shader syntax is translated.
pub const EXTENSIONS: &[&str] = &[
    "GL_OES_standard_derivatives",
    "GL_EXT_shader_framebuffer_fetch",
    "GL_EXT_shader_texture_lod",
    "GL_EXT_shadow_samplers",
    "GL_EXT_separate_shader_objects",
    "GL_EXT_draw_instanced",
    "GL_APPLE_clip_distance",
];

#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    /// Extensions the guest library advertises. Leaving out `GL_EXT_shader_framebuffer_fetch`
    /// makes shaders that test for it choose their own fallback.
    pub extensions: &'a [&'a str],
    /// The host has WEBGL_clip_cull_distance. Otherwise clipping is done per fragment.
    pub native_clip_distance: bool,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Options { extensions: EXTENSIONS, native_clip_distance: false }
    }
}

/// A vertex attribute, or a value passed from the vertex to the fragment stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variable {
    pub name: String,
    pub host_name: String,
    pub ty: String,
    /// Array size text including brackets, or empty.
    pub array: String,
    pub location: Option<u32>,
    /// The name occurs outside its own declaration.
    pub used: bool,
}

#[derive(Clone, Debug)]
pub struct Shader {
    pub stage: Stage,
    /// 100 or 300.
    pub version: u32,
    /// Attributes of a vertex shader, varyings read by a fragment shader.
    pub inputs: Vec<Variable>,
    /// Varyings of a vertex shader; empty for a fragment shader.
    pub outputs: Vec<Variable>,
    /// Bit N: colour attachment N is read. The renderer must end the current pass and copy the
    /// attachment into the texture bound to `_gi_fb<N>` before each draw.
    pub fetch_mask: u8,
    /// Number of clip distances a vertex shader writes.
    pub clip_distances: u8,
    /// Warnings in the form a guest expects from glGetShaderInfoLog.
    pub log: String,
    emulate_clip: bool,
    head: String,
    body: String,
    prologue: String,
}

#[derive(Clone, Debug)]
pub struct Program {
    pub vertex: String,
    pub fragment: String,
    pub fetch_mask: u8,
    /// Nonzero: the fragment shader has `_gi_clip_mask` and needs the enabled clip planes.
    pub emulated_clip_distances: u8,
}

/// Translates one shader. The error is the guest's info log.
pub fn compile(source: &[u8], stage: Stage, options: &Options) -> Result<Shader, String> {
    let mut pre = Preprocessor::new(options);
    let result = pre
        .run(source)
        .and_then(|toks| Translator::new(toks, stage, &pre, options.native_clip_distance)?.run());
    match result {
        Ok(mut shader) => {
            shader.log = pre.log;
            Ok(shader)
        }
        Err(e) => {
            let _ = writeln!(pre.log, "ERROR: 0:{}: {}", e.line, e.message);
            Err(pre.log)
        }
    }
}

impl Shader {
    /// Complete host source. A fragment shader's text depends on how many clip distances its vertex
    /// shader emulates; pass 0 when compiling it on its own.
    pub fn text(&self, clip_distances: u8) -> String {
        let clip = if self.stage == Stage::Fragment { clip_distances } else { 0 };
        let mut s = String::with_capacity(self.head.len() + self.body.len() + self.prologue.len() + 512);
        s.push_str(&self.head);
        if clip > 0 {
            let _ = writeln!(s, "in float _gi_clip[{clip}];\nuniform int _gi_clip_mask;");
        }
        s.push_str(&self.body);
        s.push_str("\nvoid main() {\n");
        s.push_str(&self.prologue);
        s.push_str("\n_gi_main();\n");
        // After the guest code, so that its derivatives are still defined at the clip edge.
        for i in 0..clip {
            let _ = writeln!(s, "if ((_gi_clip_mask & {}) != 0 && _gi_clip[{i}] < 0.0) discard;", 1u32 << i);
        }
        s.push_str("}\n");
        s
    }

    pub fn host_name<'a>(&self, guest: &'a str) -> Cow<'a, str> {
        host_name(guest, self.version)
    }
}

/// Pairs two shaders. The error is the guest's program info log.
pub fn link(vertex: &Shader, fragment: &Shader) -> Result<Program, String> {
    if vertex.stage != Stage::Vertex || fragment.stage != Stage::Fragment {
        return Err("ERROR: OpenGL ES requires exactly one vertex and one fragment shader to validly link.\n".into());
    }
    if vertex.version != fragment.version {
        return Err("ERROR: Version 100 and Version 300 shaders may not be linked together.\n".into());
    }
    let outputs: HashMap<&str, &Variable> = vertex.outputs.iter().map(|v| (v.host_name.as_str(), v)).collect();
    let mut log = String::new();
    for input in fragment.inputs.iter().filter(|v| v.used) {
        match outputs.get(input.host_name.as_str()) {
            None => {
                let _ = writeln!(log, "ERROR: Input of fragment shader '{}' not written by vertex shader", input.name);
            }
            Some(o) if o.ty != input.ty || o.array != input.array => {
                let _ = writeln!(
                    log,
                    "ERROR: Input of fragment shader '{}' differs in type to that written by vertex shader ({}{} and {}{})",
                    input.name, input.ty, input.array, o.ty, o.array
                );
            }
            Some(_) => {}
        }
    }
    if !log.is_empty() {
        return Err(log);
    }
    let clip = if vertex.emulate_clip { vertex.clip_distances } else { 0 };
    Ok(Program {
        vertex: vertex.text(0),
        fragment: fragment.text(clip),
        fetch_mask: fragment.fetch_mask,
        emulated_clip_distances: clip,
    })
}

// ---------------------------------------------------------------------------------------------
// Names

/// Words that are ordinary identifiers in GLSL ES 1.00 but keywords, reserved words or built-in
/// functions in 3.00 (built-in functions cannot be redeclared there).
/// `sampler2DShadow`, `samplerCubeShadow`, `sampler3D`, `switch`, `case` and `default` keep their
/// 3.00 meaning.
const RENAMED: &[&str] = &[
    "layout", "centroid", "flat", "smooth", "uint", "uvec2", "uvec3", "uvec4", "mat2x2", "mat2x3", "mat2x4",
    "mat3x2", "mat3x3", "mat3x4", "mat4x2", "mat4x3", "mat4x4", "sampler2DArray", "sampler2DArrayShadow",
    "isampler2D", "isampler3D", "isamplerCube", "isampler2DArray", "usampler2D", "usampler3D", "usamplerCube",
    "usampler2DArray", "coherent", "restrict", "readonly", "writeonly", "resource", "atomic_uint",
    "noperspective", "patch", "sample", "subroutine", "common", "partition", "active", "filter", "asm", "class",
    "union", "enum", "typedef", "template", "this", "goto", "inline", "noinline", "volatile", "public", "static",
    "extern", "external", "interface", "long", "short", "double", "half", "fixed", "unsigned", "superp", "input",
    "output", "hvec2", "hvec3", "hvec4", "dvec2", "dvec3", "dvec4", "fvec2", "fvec3", "fvec4", "sizeof", "cast",
    "namespace", "using", "shared", "buffer", "precise", "image1D", "image2D", "image3D", "imageCube", "iimage1D", "iimage2D", "iimage3D",
    "iimageCube", "uimage1D", "uimage2D", "uimage3D", "uimageCube", "image1DArray", "image2DArray",
    "iimage1DArray", "iimage2DArray", "uimage1DArray", "uimage2DArray", "image1DShadow", "image2DShadow",
    "image1DArrayShadow", "image2DArrayShadow", "imageBuffer", "iimageBuffer", "uimageBuffer", "samplerBuffer",
    "isamplerBuffer", "usamplerBuffer", "sampler1D", "sampler1DShadow", "sampler1DArray", "sampler1DArrayShadow",
    "isampler1D", "isampler1DArray", "usampler1D", "usampler1DArray", "sampler2DMS", "isampler2DMS",
    "usampler2DMS", "sampler2DMSArray", "isampler2DMSArray", "usampler2DMSArray", "sinh", "cosh", "tanh", "asinh",
    "acosh", "atanh", "trunc", "round", "roundEven", "modf", "isnan", "isinf", "floatBitsToInt",
    "floatBitsToUint", "intBitsToFloat", "uintBitsToFloat", "packSnorm2x16", "unpackSnorm2x16", "packUnorm2x16",
    "unpackUnorm2x16", "packHalf2x16", "unpackHalf2x16", "outerProduct", "transpose", "determinant", "inverse",
    "textureSize", "texture", "textureProj", "textureLod", "textureOffset", "texelFetch", "texelFetchOffset",
    "textureProjOffset", "textureLodOffset", "textureProjLod", "textureProjLodOffset", "textureGrad",
    "textureGradOffset", "textureProjGrad", "textureProjGradOffset",
];

/// Built-in functions of GLSL ES 1.00 (texture functions excluded) with their argument counts.
const BUILTINS_100: &[(&str, &[usize])] = &[
    ("radians", &[1]), ("degrees", &[1]), ("sin", &[1]), ("cos", &[1]), ("tan", &[1]), ("asin", &[1]),
    ("acos", &[1]), ("atan", &[1, 2]), ("pow", &[2]), ("exp", &[1]), ("log", &[1]), ("exp2", &[1]),
    ("log2", &[1]), ("sqrt", &[1]), ("inversesqrt", &[1]), ("abs", &[1]), ("sign", &[1]), ("floor", &[1]),
    ("ceil", &[1]), ("fract", &[1]), ("mod", &[2]), ("min", &[2]), ("max", &[2]), ("clamp", &[3]),
    ("mix", &[3]), ("step", &[2]), ("smoothstep", &[3]), ("length", &[1]), ("distance", &[2]), ("dot", &[2]),
    ("cross", &[2]), ("normalize", &[1]), ("faceforward", &[3]), ("reflect", &[2]), ("refract", &[3]),
    ("matrixCompMult", &[2]), ("lessThan", &[2]), ("lessThanEqual", &[2]), ("greaterThan", &[2]),
    ("greaterThanEqual", &[2]), ("equal", &[2]), ("notEqual", &[2]), ("any", &[1]), ("all", &[1]),
    ("not", &[1]), ("dFdx", &[1]), ("dFdy", &[1]), ("fwidth", &[1]),
];

/// 1.00 texture functions, their 3.00 names, and the coordinate types they take (used to select
/// from sampler arrays). The flag tells whether an explicit level argument follows.
const TEXTURE_FUNCTIONS: &[(&str, &str, &[&str], TextureArgs)] = &[
    ("texture2D", "texture", &["vec2"], TextureArgs::Bias),
    ("texture2DProj", "textureProj", &["vec3", "vec4"], TextureArgs::Bias),
    ("texture2DLod", "textureLod", &["vec2"], TextureArgs::Level),
    ("texture2DLodEXT", "textureLod", &["vec2"], TextureArgs::Level),
    ("texture2DProjLod", "textureProjLod", &["vec3", "vec4"], TextureArgs::Level),
    ("texture2DProjLodEXT", "textureProjLod", &["vec3", "vec4"], TextureArgs::Level),
    ("texture2DGradEXT", "textureGrad", &["vec2"], TextureArgs::Gradient("vec2")),
    ("texture2DProjGradEXT", "textureProjGrad", &["vec3", "vec4"], TextureArgs::Gradient("vec2")),
    ("textureCube", "texture", &["vec3"], TextureArgs::Bias),
    ("textureCubeLod", "textureLod", &["vec3"], TextureArgs::Level),
    ("textureCubeLodEXT", "textureLod", &["vec3"], TextureArgs::Level),
    ("textureCubeGradEXT", "textureGrad", &["vec3"], TextureArgs::Gradient("vec3")),
    ("shadow2DEXT", "texture", &["vec3"], TextureArgs::Shadow),
    ("shadow2DProjEXT", "textureProj", &["vec4"], TextureArgs::Shadow),
];

#[derive(Clone, Copy)]
enum TextureArgs {
    Bias,
    Level,
    Gradient(&'static str),
    Shadow,
}

fn rename(name: &str, version: u32) -> Option<String> {
    if name.starts_with("gl_") {
        return None;
    }
    let ours = name.starts_with("_g_") || name.starts_with("_ge_") || name.starts_with("_gi_");
    if ours || name.contains("__") {
        // Every underscore becomes "0_", which removes "__" and stays reversible.
        return Some(format!("_ge_{}", name.replace('_', "0_")));
    }
    let reserved = name.starts_with("webgl_") || name.starts_with("_webgl_");
    (reserved || version == 100 && RENAMED.contains(&name)).then(|| format!("_g_{name}"))
}

fn map_words(text: &str, f: impl Fn(&str) -> Option<String>) -> Cow<'_, str> {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out: Option<String> = None;
    let mut rest = text;
    while !rest.is_empty() {
        let split = |inside: bool| rest.find(|c| word(c) != inside).unwrap_or(rest.len());
        let start = split(false);
        let end = start + rest[start..].find(|c| !word(c)).unwrap_or(rest.len() - start);
        let mapped = f(&rest[start..end]);
        if mapped.is_some() && out.is_none() {
            out = Some(text[..text.len() - rest.len()].to_string());
        }
        if let Some(o) = &mut out {
            o.push_str(&rest[..start]);
            o.push_str(mapped.as_deref().unwrap_or(&rest[start..end]));
        }
        rest = &rest[end..];
    }
    out.map_or(Cow::Borrowed(text), Cow::Owned)
}

/// Host name of a guest attribute or uniform; accepts paths such as `light[2].sample`.
pub fn host_name(guest: &str, version: u32) -> Cow<'_, str> {
    map_words(guest, |w| rename(w, version))
}

fn unescape(host: &str) -> Option<String> {
    if let Some(n) = host.strip_prefix("_g_") {
        return Some(n.to_string());
    }
    host.strip_prefix("_ge_").map(|n| n.replace("0_", "_"))
}

/// Guest name of an active host attribute or uniform, or None if the translator added it.
pub fn guest_name(host: &str) -> Option<Cow<'_, str>> {
    (!host.starts_with("_gi_")).then(|| map_words(host, unescape))
}

/// Rewrites a host compiler or linker log in terms of the guest's names.
pub fn guest_log(log: &str) -> Cow<'_, str> {
    map_words(log, |w| {
        let Some(n) = w.strip_prefix("_gi_") else { return unescape(w) };
        Some(match n {
            "main" => "main".into(),
            "color" => "gl_FragColor".into(),
            "clip" => "gl_ClipDistance".into(),
            _ => {
                if let Some(i) = n.strip_prefix("frag") {
                    format!("gl_FragData[{i}]")
                } else {
                    format!("gl_LastFragData[{}]", n.strip_prefix("last")?)
                }
            }
        })
    })
}

// ---------------------------------------------------------------------------------------------
// Tokens

struct Error {
    line: u32,
    message: String,
}

type Res<T> = Result<T, Error>;

fn err<T>(line: u32, message: impl Into<String>) -> Res<T> {
    Err(Error { line, message: message.into() })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Ident,
    Number,
    Punct,
    /// A character that is not part of the language; an error unless it is skipped by `#if`.
    Bad,
}

struct Hide {
    name: Rc<str>,
    depth: usize,
    next: Option<Rc<Hide>>,
}

#[derive(Clone)]
struct Tok {
    kind: Kind,
    text: Rc<str>,
    line: u32,
    /// First token of a logical line.
    first: bool,
    /// Preceded by white space.
    space: bool,
    /// Macros this token must not expand again.
    hide: Option<Rc<Hide>>,
}

impl Tok {
    fn new(kind: Kind, text: &str, line: u32) -> Tok {
        Tok { kind, text: text.into(), line, first: false, space: true, hide: None }
    }
    fn is(&self, s: &str) -> bool {
        &*self.text == s
    }
}

const OPERATORS: &[&str] = &[
    "<<=", ">>=", "++", "--", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "==", "!=", "<=", ">=", "&&", "||",
    "^^", "<<", ">>", "##",
];

fn lex(src: &[u8]) -> Vec<Tok> {
    let mut out = Vec::with_capacity(src.len() / 4);
    let (mut i, mut line, mut first, mut space) = (0, 1u32, true, false);
    let at = |i: usize| src.get(i).copied().unwrap_or(0);
    let newline = |i: usize| match (at(i), at(i + 1)) {
        (b'\r', b'\n') => 2,
        (b'\r' | b'\n', _) => 1,
        _ => 0,
    };
    while i < src.len() {
        let c = src[i];
        if newline(i) > 0 {
            i += newline(i);
            line += 1;
            (first, space) = (true, true);
            continue;
        }
        if c == b'\\' && newline(i + 1) > 0 {
            i += 1 + newline(i + 1);
            line += 1;
            continue;
        }
        if matches!(c, b' ' | b'\t' | 0x0b | 0x0c) {
            i += 1;
            space = true;
            continue;
        }
        if c == b'/' && at(i + 1) == b'/' {
            while i < src.len() && newline(i) == 0 {
                if src[i] == b'\\' && newline(i + 1) > 0 {
                    i += newline(i + 1);
                    line += 1;
                }
                i += 1;
            }
            continue;
        }
        if c == b'/' && at(i + 1) == b'*' {
            i += 2;
            while i < src.len() && !(src[i] == b'*' && at(i + 1) == b'/') {
                let n = newline(i);
                line += (n > 0) as u32;
                i += n.max(1);
            }
            i += 2;
            space = true;
            continue;
        }
        let start = i;
        let kind = if c.is_ascii_alphabetic() || c == b'_' {
            while at(i).is_ascii_alphanumeric() || at(i) == b'_' {
                i += 1;
            }
            Kind::Ident
        } else if c.is_ascii_digit() || c == b'.' && at(i + 1).is_ascii_digit() {
            let hex = c == b'0' && matches!(at(i + 1), b'x' | b'X');
            while at(i).is_ascii_alphanumeric()
                || at(i) == b'.'
                || !hex && matches!(at(i), b'+' | b'-') && matches!(src[i - 1], b'e' | b'E')
            {
                i += 1;
            }
            Kind::Number
        } else if b"+-*/%<>=!&|^~?:;,.()[]{}#".contains(&c) {
            i += OPERATORS.iter().find(|o| src[i..].starts_with(o.as_bytes())).map_or(1, |o| o.len());
            Kind::Punct
        } else {
            i += 1;
            Kind::Bad
        };
        let text = std::str::from_utf8(&src[start..i]).unwrap_or("?");
        out.push(Tok { kind, text: text.into(), line, first, space, hide: None });
        (first, space) = (false, false);
    }
    out
}

/// Appends tokens to `out`, keeping the guest's line numbers for host error messages.
fn print(toks: &[Tok], out: &mut String, line: &mut u32) {
    let mut glue = true;
    for t in toks {
        if t.line != *line {
            let ahead = t.line.wrapping_sub(*line);
            if ahead <= 8 {
                (0..ahead).for_each(|_| out.push('\n'));
            } else {
                let _ = write!(out, "\n#line {}\n", t.line);
            }
            *line = t.line;
            glue = true;
        }
        let tight = matches!(&*t.text, "(" | ")" | "[" | "]" | ";" | "," | ".");
        if !glue && !tight {
            out.push(' ');
        }
        out.push_str(&t.text);
        glue = matches!(&*t.text, "(" | "[" | ".");
    }
}

// ---------------------------------------------------------------------------------------------
// Preprocessor

struct Macro {
    params: Option<Vec<Rc<str>>>,
    body: Vec<Tok>,
}

struct Branch {
    /// This group is being kept.
    active: bool,
    /// Some group of this chain was already kept, or the whole chain is skipped.
    done: bool,
    seen_else: bool,
}

struct Preprocessor<'a> {
    extensions: &'a [&'a str],
    macros: HashMap<Rc<str>, Macro>,
    branches: Vec<Branch>,
    version: u32,
    invariant_all: bool,
    log: String,
    fuel: usize,
}

impl<'a> Preprocessor<'a> {
    fn new(options: &Options<'a>) -> Self {
        Preprocessor {
            extensions: options.extensions,
            macros: HashMap::new(),
            branches: Vec::new(),
            version: 100,
            invariant_all: false,
            log: String::new(),
            fuel: MAX_TOKENS,
        }
    }

    fn define(&mut self, name: &str, value: &str) {
        let body = vec![Tok::new(Kind::Number, value, 0)];
        self.macros.insert(name.into(), Macro { params: None, body });
    }

    fn run(&mut self, source: &[u8]) -> Res<Vec<Tok>> {
        if source.len() > MAX_SOURCE {
            return err(0, "shader source is too long");
        }
        let toks = lex(source);
        let mut rest = &toks[..];
        if let [hash, word, ..] = rest {
            if hash.is("#") && word.is("version") && !word.first {
                let n = line_len(rest);
                self.set_version(&rest[2..n], word.line)?;
                rest = &rest[n..];
            }
        }
        self.define("GL_ES", "1");
        self.define("GL_FRAGMENT_PRECISION_HIGH", "1");
        self.define("__VERSION__", if self.version == 300 { "300" } else { "100" });
        self.define("__FILE__", "0");
        for e in self.extensions {
            self.define(e, "1");
        }

        let mut out = Vec::with_capacity(rest.len());
        let mut text = Vec::new();
        // `#line` renumbers what follows it.
        let mut delta = 0u32;
        while let Some(t) = rest.first() {
            let n = line_len(rest);
            let (line, tail) = rest.split_at(n);
            rest = tail;
            if t.is("#") && t.first {
                if !text.is_empty() {
                    out.append(&mut self.expand(std::mem::take(&mut text), 0)?);
                }
                self.directive(&line[1..], t.line, &mut delta)?;
            } else if self.active() {
                text.extend(line.iter().map(|t| Tok { line: t.line.wrapping_add(delta), ..t.clone() }));
            }
        }
        if !text.is_empty() {
            out.append(&mut self.expand(text, 0)?);
        }
        if !self.branches.is_empty() {
            return err(toks.last().map_or(0, |t| t.line), "#endif missing!! Compilation stopped");
        }
        Ok(out)
    }

    fn active(&self) -> bool {
        self.branches.last().map_or(true, |b| b.active)
    }

    fn set_version(&mut self, args: &[Tok], line: u32) -> Res<()> {
        self.version = match args {
            [v] if v.is("100") => 100,
            [v, es] if v.is("300") && es.is("es") => 300,
            _ => return err(line, format!("'' :  version '{}' is not supported", spell(args))),
        };
        Ok(())
    }

    fn directive(&mut self, toks: &[Tok], physical: u32, delta: &mut u32) -> Res<()> {
        let line = physical.wrapping_add(*delta);
        // A lone '#' is allowed.
        let Some((word, args)) = toks.split_first() else { return Ok(()) };
        match &*word.text {
            "if" | "ifdef" | "ifndef" => {
                if self.branches.len() >= MAX_DEPTH {
                    return err(line, "max #if nesting depth exceeded");
                }
                let parent = self.active();
                let active = parent
                    && match (&*word.text, args) {
                        ("if", _) => self.condition(args, line)?,
                        (w, [name, ..]) if name.kind == Kind::Ident => {
                            self.macros.contains_key(&name.text) == (w == "ifdef")
                        }
                        _ => return err(line, format!("#{} needs a macro name", word.text)),
                    };
                self.branches.push(Branch { active, done: active || !parent, seen_else: false });
            }
            "elif" | "else" => {
                let is_else = word.is("else");
                let Some(b) = self.branches.last() else {
                    return err(line, format!("#{} without a matching #if", word.text));
                };
                if b.seen_else {
                    return err(line, format!("#{} after a #else", word.text));
                }
                let active = !b.done && (is_else || self.condition(args, line)?);
                if let Some(b) = self.branches.last_mut() {
                    b.active = active;
                    b.done |= active;
                    b.seen_else = is_else;
                }
            }
            "endif" => {
                if self.branches.pop().is_none() {
                    return err(line, "#endif without a matching #if");
                }
            }
            _ if !self.active() => {}
            "define" => self.define_directive(args, line)?,
            "undef" => match args {
                [name] if name.kind == Kind::Ident => {
                    self.check_macro_name(name, line)?;
                    self.macros.remove(&name.text);
                }
                _ => return err(line, "#undef needs a macro name"),
            },
            "error" => return err(line, format!("#error {}", spell(args))),
            "pragma" => {
                let words: Vec<&str> = args.iter().map(|t| &*t.text).collect();
                self.invariant_all |= words == ["STDGL", "invariant", "(", "all", ")"];
            }
            "extension" => self.extension(args, line)?,
            "version" => return err(line, "#version must occur before any other statement in the program"),
            "line" => {
                let args = self.expand(args.to_vec(), 0)?;
                match args.first().and_then(|t| parse_int(&t.text)) {
                    Some(n) if args.len() <= 2 => *delta = (n as u32).wrapping_sub(physical.wrapping_add(1)),
                    _ => return err(line, "#line needs a line number"),
                }
            }
            other => return err(line, format!("incorrect preprocessor directive '#{other}'")),
        }
        Ok(())
    }

    fn check_macro_name(&self, name: &Tok, line: u32) -> Res<()> {
        let builtin = name.text.starts_with("GL_") || matches!(&*name.text, "__LINE__" | "__FILE__" | "__VERSION__");
        if builtin || name.is("defined") {
            return err(line, format!("#define of reserved name '{}'", name.text));
        }
        Ok(())
    }

    fn define_directive(&mut self, args: &[Tok], line: u32) -> Res<()> {
        let Some((name, mut rest)) = args.split_first().filter(|(n, _)| n.kind == Kind::Ident) else {
            return err(line, "#define needs a macro name");
        };
        self.check_macro_name(name, line)?;
        let mut params = None;
        if rest.first().is_some_and(|t| t.is("(") && !t.space) {
            let Some(end) = rest.iter().position(|t| t.is(")")) else {
                return err(line, "')' missing in macro parameters");
            };
            let mut list: Vec<Rc<str>> = Vec::new();
            for (i, t) in rest[1..end].iter().enumerate() {
                let expected = if i % 2 == 0 { t.kind == Kind::Ident } else { t.is(",") };
                if !expected || (i % 2 == 1 && i + 2 == end) {
                    return err(line, "malformed macro parameters");
                }
                if i % 2 == 0 {
                    if list.contains(&t.text) {
                        return err(line, "#define has duplicate argument names");
                    }
                    list.push(t.text.clone());
                }
            }
            params = Some(list);
            rest = &rest[end + 1..];
        }
        if rest.iter().any(|t| t.is("##")) {
            return err(line, "'##' is not supported");
        }
        self.macros.insert(name.text.clone(), Macro { params, body: rest.to_vec() });
        Ok(())
    }

    fn extension(&mut self, args: &[Tok], line: u32) -> Res<()> {
        let [name, colon, behavior] = args else {
            return err(line, "malformed #extension directive");
        };
        if !colon.is(":") {
            return err(line, "':' missing after extension name");
        }
        let known = self.extensions.contains(&&*name.text);
        match &*behavior.text {
            "require" | "enable" if name.is("all") => {
                err(line, "extension 'all' cannot have 'require' or 'enable' behavior")
            }
            "require" if !known => err(line, format!("'' :  extension '{}' is not supported", name.text)),
            "require" | "enable" | "warn" | "disable" => {
                if !known && !name.is("all") {
                    let _ = writeln!(self.log, "WARNING: 0:{line}: extension '{}' is not supported", name.text);
                }
                Ok(())
            }
            other => err(line, format!("'' :  behavior '{other}' is not supported")),
        }
    }

    fn burn(&mut self, n: usize, line: u32) -> Res<()> {
        match self.fuel.checked_sub(n) {
            Some(f) => {
                self.fuel = f;
                Ok(())
            }
            None => err(line, "macro expansion is too large"),
        }
    }

    /// Expands macros; each produced token remembers which macros it came from.
    fn expand(&mut self, mut stack: Vec<Tok>, depth: usize) -> Res<Vec<Tok>> {
        if depth > MAX_DEPTH {
            return err(stack.first().map_or(0, |t| t.line), "macro arguments are nested too deeply");
        }
        let mut out = Vec::with_capacity(stack.len());
        stack.reverse();
        while let Some(t) = stack.pop() {
            if t.kind != Kind::Ident {
                out.push(t);
                continue;
            }
            if t.is("__LINE__") {
                out.push(Tok { kind: Kind::Number, text: t.line.to_string().into(), ..t });
                continue;
            }
            let Some(m) = self.macros.get(&t.text) else {
                out.push(t);
                continue;
            };
            let mut hidden = &t.hide;
            while let Some(h) = hidden.as_ref().filter(|h| h.name != t.text) {
                hidden = &h.next;
            }
            if hidden.is_some() || m.params.is_some() && !stack.last().is_some_and(|n| n.is("(")) {
                out.push(t);
                continue;
            }
            let level = t.hide.as_ref().map_or(0, |h| h.depth) + 1;
            if level > 4 * MAX_DEPTH {
                return err(t.line, "macros are nested too deeply");
            }
            let mut args: Vec<Vec<Tok>> = Vec::new();
            if let Some(params) = &m.params {
                let count = params.len();
                stack.pop();
                let (mut nesting, mut arg) = (0usize, Vec::new());
                loop {
                    let Some(a) = stack.pop() else {
                        return err(t.line, format!("EOF in Macro {}", t.text));
                    };
                    match &*a.text {
                        ")" if nesting == 0 => break,
                        "," if nesting == 0 => {
                            args.push(std::mem::take(&mut arg));
                            continue;
                        }
                        "(" => nesting += 1,
                        ")" => nesting -= 1,
                        _ => {}
                    }
                    arg.push(a);
                }
                if count > 0 || !arg.is_empty() || !args.is_empty() {
                    args.push(arg);
                }
                if args.len() != count {
                    let few = if args.len() < count { "few" } else { "many" };
                    return err(t.line, format!("Too {few} args in Macro {}", t.text));
                }
                for a in &mut args {
                    self.burn(a.len(), t.line)?;
                    *a = self.expand(std::mem::take(a), depth + 1)?;
                }
            }
            let Some(m) = self.macros.get(&t.text) else { continue };
            let hide = Some(Rc::new(Hide { name: t.text.clone(), depth: level, next: t.hide.clone() }));
            let param = |b: &Tok| m.params.as_ref().and_then(|p| p.iter().position(|n| *n == b.text));
            let size: usize = m.body.iter().map(|b| param(b).map_or(1, |i| args[i].len())).sum();
            let base = stack.len();
            // Checked before producing anything, so nested doubling cannot exhaust memory.
            if size > self.fuel {
                return err(t.line, "macro expansion is too large");
            }
            self.fuel -= size;
            for b in &m.body {
                match param(b) {
                    Some(i) => stack.extend(args[i].iter().cloned()),
                    None => stack.push(Tok { line: t.line, first: false, hide: hide.clone(), ..b.clone() }),
                }
            }
            stack[base..].reverse();
        }
        Ok(out)
    }

    fn condition(&mut self, args: &[Tok], line: u32) -> Res<bool> {
        let mut toks = Vec::with_capacity(args.len());
        let mut i = 0;
        while i < args.len() {
            if !args[i].is("defined") {
                toks.push(args[i].clone());
                i += 1;
                continue;
            }
            let (name, used) = match &args[i + 1..] {
                [open, name, close, ..] if open.is("(") && close.is(")") => (name, 4),
                [name, ..] => (name, 2),
                [] => return err(line, "'defined' needs a macro name"),
            };
            if name.kind != Kind::Ident {
                return err(line, "'defined' needs a macro name");
            }
            let value = if self.macros.contains_key(&name.text) { "1" } else { "0" };
            toks.push(Tok::new(Kind::Number, value, line));
            i += used;
        }
        let toks = self.expand(toks, 0)?;
        let mut e = Expression { toks: &toks, line, depth: 0 };
        let v = e.binary(0)?;
        if !e.toks.is_empty() {
            return err(line, "unexpected tokens following #if preprocessor directive - expected a newline");
        }
        Ok(v != 0)
    }
}

/// Number of tokens in the logical line starting at `toks[0]`.
fn line_len(toks: &[Tok]) -> usize {
    toks[1..].iter().position(|t| t.first).map_or(toks.len(), |n| n + 1)
}

fn spell(toks: &[Tok]) -> String {
    toks.iter().map(|t| &*t.text).collect::<Vec<_>>().join(" ")
}

fn parse_int(s: &str) -> Option<i64> {
    let s = s.trim_end_matches(['u', 'U']);
    if let Some(h) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        return i64::from_str_radix(h, 16).ok();
    }
    if s.len() > 1 && s.starts_with('0') {
        return i64::from_str_radix(s, 8).ok();
    }
    s.parse().ok()
}

/// `#if` expression evaluator. Undefined names are 0, as the guest's own shaders expect.
struct Expression<'a> {
    toks: &'a [Tok],
    line: u32,
    depth: usize,
}

const BINARY: &[&[&str]] = &[
    &["||"], &["&&"], &["|"], &["^"], &["&"], &["==", "!="], &["<", ">", "<=", ">="], &["<<", ">>"], &["+", "-"],
    &["*", "/", "%"],
];

impl<'a> Expression<'a> {
    fn next(&mut self) -> Res<&'a Tok> {
        let Some((t, rest)) = self.toks.split_first() else {
            return err(self.line, "#if expression is incomplete");
        };
        self.toks = rest;
        Ok(t)
    }

    fn binary(&mut self, level: usize) -> Res<i64> {
        let Some(ops) = BINARY.get(level) else { return self.unary() };
        let mut a = self.binary(level + 1)?;
        while let Some(op) = self.toks.first().filter(|t| ops.contains(&&*t.text)) {
            self.toks = &self.toks[1..];
            let b = self.binary(level + 1)?;
            a = match &*op.text {
                "||" => (a != 0 || b != 0) as i64,
                "&&" => (a != 0 && b != 0) as i64,
                "|" => a | b,
                "^" => a ^ b,
                "&" => a & b,
                "==" => (a == b) as i64,
                "!=" => (a != b) as i64,
                "<" => (a < b) as i64,
                ">" => (a > b) as i64,
                "<=" => (a <= b) as i64,
                ">=" => (a >= b) as i64,
                "<<" => a.wrapping_shl(b as u32),
                ">>" => a.wrapping_shr(b as u32),
                "+" => a.wrapping_add(b),
                "-" => a.wrapping_sub(b),
                "*" => a.wrapping_mul(b),
                // Reached with a zero divisor also in the unevaluated half of `x != 0 && 1 / x`.
                "/" => a.checked_div(b).unwrap_or(0),
                _ => a.checked_rem(b).unwrap_or(0),
            };
        }
        Ok(a)
    }

    fn unary(&mut self) -> Res<i64> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return err(self.line, "#if expression is nested too deeply");
        }
        let t = self.next()?;
        let v = match (&*t.text, t.kind) {
            ("(", _) => {
                let v = self.binary(0)?;
                if !self.next()?.is(")") {
                    return err(self.line, "')' missing in #if expression");
                }
                v
            }
            ("!", _) => (self.unary()? == 0) as i64,
            ("-", _) => self.unary()?.wrapping_neg(),
            ("+", _) => self.unary()?,
            ("~", _) => !self.unary()?,
            (_, Kind::Ident) => 0,
            (s, Kind::Number) if parse_int(s).is_some() => parse_int(s).unwrap_or(0),
            (s, _) => return err(self.line, format!("'{s}' is not valid in a #if expression")),
        };
        self.depth -= 1;
        Ok(v)
    }
}

// ---------------------------------------------------------------------------------------------
// Translator

#[derive(Default)]
struct Qualifiers {
    /// One of const, attribute, varying, uniform, in, out, inout.
    storage: Option<Rc<str>>,
    invariant: bool,
    /// flat, smooth, centroid in source order.
    interpolation: Vec<Rc<str>>,
    location: Option<u32>,
    /// Token range of `layout(...)`.
    layout: Option<(usize, usize)>,
}

struct Translator {
    toks: Vec<Tok>,
    /// Index of the matching bracket of every bracket.
    mate: Vec<usize>,
    /// For '(' tokens: number of arguments.
    args: Vec<u32>,
    stage: Stage,
    version: u32,
    native_clip: bool,
    invariant_all: bool,
    /// Argument counts of guest functions named like a built-in one.
    overloads: HashMap<Rc<str>, Vec<usize>>,
    /// Names replaced because of an explicit varying location.
    located: HashMap<Rc<str>, String>,
    /// Values of `const int` globals.
    constants: HashMap<Rc<str>, i64>,
    /// Sizes of uniform sampler arrays.
    sampler_arrays: HashMap<Rc<str>, i64>,
    selectors: HashSet<(Rc<str>, &'static str)>,
    /// Closing brackets removed by a sampler array selection.
    dropped: HashSet<usize>,
    used: HashSet<Rc<str>>,
    out: Vec<Tok>,
    /// Helper functions needed by the declaration being translated.
    helpers: Vec<Tok>,
    prologue: Vec<Tok>,
    inputs: Vec<Variable>,
    outputs: Vec<Variable>,
    color: bool,
    frag_data: u32,
    fetch: u32,
    depth: bool,
    clip_declared: Option<u32>,
    clip_used: u32,
    has_main: bool,
}

impl Translator {
    fn new(toks: Vec<Tok>, stage: Stage, pre: &Preprocessor, native_clip: bool) -> Res<Self> {
        let mut mate = vec![0; toks.len()];
        let mut args = vec![0; toks.len()];
        let mut open: Vec<usize> = Vec::new();
        for (i, t) in toks.iter().enumerate() {
            if t.kind == Kind::Bad {
                return err(t.line, format!("'{}' : syntax error: invalid character", t.text.escape_default()));
            }
            let expected = match &*t.text {
                "(" | "[" | "{" => {
                    open.push(i);
                    continue;
                }
                ")" => "(",
                "]" => "[",
                "}" => "{",
                "," => {
                    if let Some(&o) = open.last() {
                        args[o] += 1;
                    }
                    continue;
                }
                _ => continue,
            };
            let Some(o) = open.pop().filter(|&o| toks[o].is(expected)) else {
                return err(t.line, format!("'{}' : syntax error: no matching '{expected}'", t.text));
            };
            (mate[o], mate[i]) = (i, o);
            let empty = i == o + 1 || i == o + 2 && toks[o + 1].is("void");
            args[o] += !empty as u32;
        }
        if let Some(&o) = open.last() {
            return err(toks[o].line, format!("'premature EOF' : syntax error: '{}' is not closed", toks[o].text));
        }
        Ok(Translator {
            out: Vec::with_capacity(toks.len()),
            toks,
            mate,
            args,
            stage,
            version: pre.version,
            native_clip,
            invariant_all: pre.invariant_all,
            overloads: HashMap::new(),
            located: HashMap::new(),
            constants: HashMap::new(),
            sampler_arrays: HashMap::new(),
            selectors: HashSet::new(),
            dropped: HashSet::new(),
            used: HashSet::new(),
            helpers: Vec::new(),
            prologue: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            color: false,
            frag_data: 0,
            fetch: 0,
            depth: false,
            clip_declared: None,
            clip_used: 0,
            has_main: false,
        })
    }

    fn is(&self, i: usize, s: &str) -> bool {
        self.toks.get(i).is_some_and(|t| t.is(s))
    }

    fn ident(&self, i: usize) -> bool {
        self.toks.get(i).is_some_and(|t| t.kind == Kind::Ident)
    }

    fn line(&self, i: usize) -> u32 {
        self.toks.get(i).or(self.toks.last()).map_or(0, |t| t.line)
    }

    fn syntax<T>(&self, i: usize) -> Res<T> {
        let found = self.toks.get(i).map_or("end of source", |t| &t.text);
        err(self.line(i), format!("'{found}' : syntax error"))
    }

    fn emit(&mut self, text: &str, line: u32) {
        self.out.push(Tok::new(Kind::Punct, text, line));
    }

    fn run(mut self) -> Res<Shader> {
        self.find_overloads();
        let mut body = Vec::with_capacity(self.toks.len());
        let mut i = 0;
        while i < self.toks.len() {
            i = self.external(i)?;
            body.append(&mut self.helpers);
            body.append(&mut self.out);
        }
        if !self.has_main {
            let stage = if self.stage == Stage::Vertex { "vertex" } else { "fragment" };
            return err(0, format!("No definition of main in {stage} shader"));
        }
        if self.color && self.frag_data != 0 {
            return err(0, "Cannot mix builtin fragment outputs 'gl_FragColor' and 'gl_FragData'.");
        }
        for v in self.inputs.iter_mut().chain(&mut self.outputs) {
            v.used = self.used.contains(v.name.as_str());
        }
        let clip = self.clip_declared.unwrap_or(0).max(self.clip_used);
        let head = self.head(clip);
        let mut prologue = self.fixed_prologue(clip);
        print(&self.prologue, &mut prologue, &mut u32::MAX.clone());
        let (mut text, mut line) = (String::from("#line 1\n"), 1);
        print(&body, &mut text, &mut line);
        Ok(Shader {
            stage: self.stage,
            version: self.version,
            inputs: self.inputs,
            outputs: self.outputs,
            fetch_mask: self.fetch as u8,
            clip_distances: clip as u8,
            log: String::new(),
            emulate_clip: !self.native_clip,
            head,
            body: text,
            prologue,
        })
    }

    fn head(&self, clip: u32) -> String {
        let mut h = String::from("#version 300 es\n");
        if clip > 0 && self.native_clip {
            h.push_str("#extension GL_ANGLE_clip_cull_distance : require\n");
        }
        if self.invariant_all && self.stage == Stage::Vertex {
            h.push_str("#pragma STDGL invariant(all)\n");
        }
        h.push_str("precision highp float;\nprecision highp int;\n");
        for shape in ["2D", "Cube", "3D", "2DArray"] {
            for prefix in ["", "i", "u"] {
                let _ = writeln!(h, "precision highp {prefix}sampler{shape};");
            }
        }
        for shape in ["2D", "Cube", "2DArray"] {
            let _ = writeln!(h, "precision highp sampler{shape}Shadow;");
        }
        if clip > 0 {
            let name = if self.native_clip { "gl_ClipDistance" } else { "_gi_clip" };
            let _ = writeln!(h, "out float {name}[{clip}];");
        }
        if self.color {
            h.push_str("layout(location = 0) out vec4 _gi_color;\n");
        }
        for n in bits(self.frag_data) {
            let _ = writeln!(h, "layout(location = {n}) out vec4 _gi_frag{n};");
        }
        for n in bits(self.fetch) {
            let _ = writeln!(h, "uniform sampler2D _gi_fb{n};\nvec4 _gi_last{n};");
        }
        h
    }

    fn fixed_prologue(&self, clip: u32) -> String {
        let mut p = String::new();
        for n in bits(self.fetch) {
            let _ = writeln!(p, "_gi_last{n} = texelFetch(_gi_fb{n}, ivec2(gl_FragCoord.xy), 0);");
        }
        if self.depth {
            p.push_str("gl_FragDepth = gl_FragCoord.z;\n");
        }
        if !self.native_clip {
            // A plane that is enabled but never written must not clip.
            for i in 0..clip {
                let _ = writeln!(p, "_gi_clip[{i}] = 0.0;");
            }
        }
        p
    }

    /// Finds guest functions that overload a 1.00 built-in, which 3.00 forbids.
    fn find_overloads(&mut self) {
        if self.version != 100 {
            return;
        }
        let mut i = 1;
        while i + 1 < self.toks.len() {
            if self.is(i, "{") {
                i = self.mate[i];
            } else if self.ident(i) && self.ident(i - 1) && self.is(i + 1, "(") {
                let name = &self.toks[i].text;
                if BUILTINS_100.iter().any(|(b, _)| *b == &**name) {
                    let count = self.args[i + 1] as usize;
                    self.overloads.entry(name.clone()).or_default().push(count);
                }
                i = self.mate[i + 1];
            }
            i += 1;
        }
    }

    /// Translates one declaration at global scope and returns the index after it.
    fn external(&mut self, start: usize) -> Res<usize> {
        if self.is(start, ";") {
            return Ok(start + 1);
        }
        if self.is(start, "precision") {
            if !self.is(start + 3, ";") {
                return self.syntax(start + 1);
            }
            return Ok(start + 4);
        }
        let (q, mut i) = self.qualifiers(start)?;
        let line = self.line(start);
        let storage = q.storage.clone();
        let storage = storage.as_deref();

        if self.is(i, ";") {
            // For example `layout(std140) uniform;`.
            self.range(start, i + 1)?;
            return Ok(i + 1);
        }
        if q.invariant && storage.is_none() && (self.is(i + 1, ",") || self.is(i + 1, ";")) {
            return self.invariant(i);
        }
        if storage == Some("uniform") && self.is(i + 1, "{") || q.layout.is_some() && storage.is_none() {
            return self.block(start, i);
        }

        // Type
        let ty: String;
        if self.is(i, "struct") {
            let named = self.ident(i + 1);
            let open = i + 1 + named as usize;
            if !self.is(open, "{") {
                return self.syntax(open);
            }
            let close = self.mate[open];
            ty = if named {
                self.host_ident(&self.toks[i + 1].text.clone())
            } else if self.ident(close + 1) {
                format!("_gi_struct_{}", self.toks[close + 1].text.replace("__", "_"))
            } else {
                return self.syntax(close + 1);
            };
            self.emit("struct", line);
            self.emit(&ty.clone(), line);
            self.range(open, close + 1)?;
            self.emit(";", self.line(close));
            i = close + 1;
            if self.is(i, ";") {
                return Ok(i + 1);
            }
        } else if self.ident(i) {
            let name = self.toks[i].text.clone();
            if name.starts_with("sampler2DRect") || name.starts_with("samplerExternal") {
                return err(line, format!("'{name}' : textures of this type are not supported"));
            }
            ty = self.host_ident(&name);
            i += 1;
        } else {
            return self.syntax(i);
        }
        // `float[2] a`
        let (mut type_array, mut type_size) = (String::new(), None);
        if self.is(i, "[") {
            type_size = self.constant(i + 1, self.mate[i]);
            type_array = self.capture(i, self.mate[i] + 1)?;
            i = self.mate[i] + 1;
        }

        if self.ident(i) && self.is(i + 1, "(") {
            return self.function(&format!("{ty}{type_array}"), i, line);
        }
        loop {
            if !self.ident(i) {
                return self.syntax(i);
            }
            let name = i;
            i += 1;
            let (mut array, mut size) = (type_array.clone(), type_size);
            if self.is(i, "[") {
                size = self.constant(i + 1, self.mate[i]);
                array = self.capture(i, self.mate[i] + 1)?;
                i = self.mate[i] + 1;
            }
            let init = i;
            if !["=", ",", ";"].iter().any(|s| self.is(i, s)) {
                return self.syntax(i);
            }
            while !self.is(i, ",") && !self.is(i, ";") {
                match self.toks.get(i).map(|t| &*t.text) {
                    None => return self.syntax(i),
                    Some("(" | "[" | "{") => i = self.mate[i],
                    _ => {}
                }
                i += 1;
            }
            self.variable(&q, &ty, (&array, size), name, (init, i))?;
            i += 1;
            if self.is(i - 1, ";") {
                return Ok(i);
            }
        }
    }

    fn qualifiers(&mut self, mut i: usize) -> Res<(Qualifiers, usize)> {
        let mut q = Qualifiers::default();
        while self.ident(i) {
            let text = self.toks[i].text.clone();
            match &*text {
                "layout" if self.is(i + 1, "(") => {
                    let end = self.mate[i + 1];
                    for k in i + 2..end {
                        if self.is(k, "location") && self.is(k + 1, "=") {
                            let n = self.toks.get(k + 2).and_then(|t| parse_int(&t.text));
                            q.location = n.and_then(|n| u32::try_from(n).ok()).filter(|&n| n < 1024);
                            if q.location.is_none() {
                                return err(self.line(k), "layout location must be a small integer constant");
                            }
                        }
                    }
                    q.layout = Some((i, end + 1));
                    i = end;
                }
                "const" | "attribute" | "varying" | "uniform" => q.storage = Some(text),
                "in" | "out" | "inout" if self.version == 300 => q.storage = Some(text),
                "flat" | "smooth" | "centroid" if self.version == 300 => q.interpolation.push(text),
                "invariant" => q.invariant = true,
                "lowp" | "mediump" | "highp" => {}
                _ => break,
            }
            i += 1;
        }
        Ok((q, i))
    }

    /// `invariant a, b;`. Fragment inputs cannot be invariant in 3.00.
    fn invariant(&mut self, mut i: usize) -> Res<usize> {
        loop {
            let line = self.line(i);
            if !self.ident(i) {
                return self.syntax(i);
            }
            if self.stage == Stage::Vertex {
                self.emit("invariant", line);
                self.range(i, i + 1)?;
                self.emit(";", line);
            }
            i += 2;
            if self.is(i - 1, ";") {
                return Ok(i);
            }
            if !self.is(i - 1, ",") {
                return self.syntax(i - 1);
            }
        }
    }

    /// Uniform block; `i` is its name.
    fn block(&mut self, start: usize, i: usize) -> Res<usize> {
        if self.version != 300 || !self.is(i + 1, "{") {
            return self.syntax(i);
        }
        let mut end = self.mate[i + 1];
        while !self.is(end, ";") {
            end += 1;
            if end >= self.toks.len() {
                return self.syntax(end);
            }
        }
        self.range(start, end + 1)?;
        Ok(end + 1)
    }

    fn function(&mut self, ty: &str, name: usize, line: u32) -> Res<usize> {
        let close = self.mate[name + 1];
        let text = self.toks[name].text.clone();
        self.emit(ty, line);
        let host = if self.is(name, "main") {
            "_gi_main".to_string()
        } else if self.overloads.contains_key(&text) {
            format!("_g_{text}")
        } else {
            self.host_ident(&text)
        };
        self.emit(&host, line);
        self.range(name + 1, close + 1)?;
        if self.is(close + 1, ";") {
            self.emit(";", line);
            return Ok(close + 2);
        }
        if !self.is(close + 1, "{") {
            return self.syntax(close + 1);
        }
        self.has_main |= self.is(name, "main");
        let end = self.mate[close + 1];
        self.range(close + 1, end + 1)?;
        Ok(end + 1)
    }

    /// One declarator of a global variable: its array suffix with the size if known, its name and
    /// the token range of `= value`, possibly empty.
    fn variable(
        &mut self,
        q: &Qualifiers,
        ty: &str,
        (array, size): (&str, Option<i64>),
        i: usize,
        init: (usize, usize),
    ) -> Res<()> {
        let line = self.line(i);
        let name = self.toks[i].text.clone();
        if name.starts_with("gl_") {
            // Redeclarations only change precision or give an array its size.
            if &*name == "gl_ClipDistance" {
                let Some(n) = size.filter(|n| (1..=MAX_CLIP_DISTANCES as i64).contains(n)) else {
                    return err(line, "gl_ClipDistance needs a constant size from 1 to 8");
                };
                self.clip_declared = Some(n as u32);
            }
            return Ok(());
        }
        let mut host = self.host_ident(&name);
        let vertex = self.stage == Stage::Vertex;
        let storage = match (q.storage.as_deref(), vertex) {
            (Some("attribute"), true) => "attribute",
            (Some("attribute"), false) => return err(line, "'attribute' is only allowed in a vertex shader"),
            (Some("varying"), _) => "varying",
            (Some("in"), true) => "attribute",
            (Some("in"), false) | (Some("out"), true) => "varying",
            (Some("inout"), true) => return err(line, "'inout' is not allowed for vertex shader variables"),
            (Some(s), _) => s,
            (None, _) => "",
        };
        let mut layout = String::new();
        let mut before = String::new();
        let keyword = match storage {
            "attribute" => {
                if let Some(n) = q.location {
                    layout = format!("layout(location = {n})");
                }
                "in"
            }
            "varying" => {
                if let Some(n) = q.location {
                    host = format!("_gi_loc{n}");
                    self.located.insert(name.clone(), host.clone());
                }
                if q.invariant && vertex {
                    before.push_str("invariant ");
                }
                q.interpolation.iter().for_each(|s| {
                    before.push_str(s);
                    before.push(' ');
                });
                if vertex { "out" } else { "in" }
            }
            "out" | "inout" => {
                let n = q.location.unwrap_or(0);
                if q.location.is_some() || storage == "inout" {
                    layout = format!("layout(location = {n})");
                }
                if storage == "inout" {
                    self.inout_output(&host, ty, array, n, line)?;
                }
                "out"
            }
            "uniform" => {
                if q.location.is_some() {
                    return err(line, "layout locations on uniforms are not supported");
                }
                if let Some(n) = size.filter(|_| ty.starts_with("sampler")) {
                    self.sampler_arrays.insert(name.clone(), n);
                }
                "uniform"
            }
            other => {
                if other == "const" && ty == "int" && array.is_empty() {
                    if let Some(n) = self.constant(init.0 + 1, init.1) {
                        self.constants.insert(name.clone(), n);
                    }
                }
                other
            }
        };
        if matches!(storage, "attribute" | "varying") {
            let v = Variable {
                name: name.to_string(),
                host_name: host.clone(),
                ty: ty.into(),
                array: array.into(),
                location: q.location,
                used: false,
            };
            let list = if (storage == "attribute") == vertex { &mut self.inputs } else { &mut self.outputs };
            list.push(v);
        }
        // 3.00 only accepts constant initializers at global scope, so these run at the start of main.
        let hoist = storage.is_empty() && self.version == 100 && init.0 < init.1;
        let decl = format!("{layout} {before}{keyword} {ty} {host}{array}");
        self.emit(decl.trim_start(), line);
        if !hoist {
            self.range(init.0, init.1)?;
        }
        self.emit(";", line);
        if hoist {
            let saved = std::mem::take(&mut self.out);
            self.emit(&host, line);
            self.range(init.0, init.1)?;
            self.emit(";", line);
            let mut code = std::mem::replace(&mut self.out, saved);
            self.prologue.append(&mut code);
        }
        Ok(())
    }

    /// `inout vec4 color;` in a 3.00 fragment shader starts out as the framebuffer's colour.
    fn inout_output(&mut self, host: &str, ty: &str, array: &str, n: u32, line: u32) -> Res<()> {
        let swizzle = match ty {
            "vec4" => "",
            "vec3" => ".xyz",
            "vec2" => ".xy",
            "float" => ".x",
            _ => return err(line, format!("'inout' fragment output of type '{ty}' is not supported")),
        };
        if !array.is_empty() || n >= MAX_DRAW_BUFFERS {
            return err(line, "'inout' fragment output must be a single value with a valid location");
        }
        self.fetch |= 1 << n;
        self.prologue.push(Tok::new(Kind::Punct, &format!("{host} = _gi_last{n}{swizzle};"), line));
        Ok(())
    }

    /// Translates a token range and returns it as text instead of emitting it.
    fn capture(&mut self, from: usize, to: usize) -> Res<String> {
        let saved = std::mem::take(&mut self.out);
        let result = self.range(from, to);
        let toks = std::mem::replace(&mut self.out, saved);
        result?;
        Ok(toks.iter().map(|t| &*t.text).collect::<Vec<_>>().join(" ").replace("[ ", "[").replace(" ]", "]"))
    }

    fn host_ident(&self, name: &str) -> String {
        rename(name, self.version).unwrap_or_else(|| name.to_string())
    }

    /// Value of an integer expression made of literals and `const int` globals.
    fn constant(&self, from: usize, to: usize) -> Option<i64> {
        // Long expressions are not worth evaluating; the host compiler still sees them.
        let toks = self.toks.get(from..to).filter(|t| t.len() <= MAX_DEPTH)?;
        let toks: Option<Vec<Tok>> = toks
            .iter()
            .map(|t| match t.kind {
                Kind::Ident => self.constants.get(&t.text).map(|n| Tok::new(Kind::Number, &n.to_string(), t.line)),
                _ => Some(t.clone()),
            })
            .collect();
        let toks = toks?;
        let mut e = Expression { toks: &toks, line: 0, depth: 0 };
        let n = e.binary(0).ok()?;
        e.toks.is_empty().then_some(n)
    }

    /// Index and closing bracket of the constant subscript, below `limit`, after token `i`.
    fn subscript(&self, i: usize, limit: u32) -> Res<(u32, usize)> {
        if self.is(i + 1, "[") {
            let close = self.mate[i + 1];
            if let Some(n) = self.constant(i + 2, close).filter(|n| (0..limit as i64).contains(n)) {
                return Ok((n as u32, close));
            }
        }
        err(self.line(i), format!("'{}' must be indexed with a constant below {limit}", self.toks[i].text))
    }

    /// Translates the tokens of an expression, statement list, parameter list or struct body.
    fn range(&mut self, from: usize, to: usize) -> Res<()> {
        let mut i = from;
        while i < to {
            let t = self.toks[i].clone();
            if t.kind == Kind::Number {
                self.number(&t);
            } else if t.kind != Kind::Ident {
                if !self.dropped.remove(&i) {
                    self.out.push(t);
                }
            } else if i > 0 && self.is(i - 1, ".") {
                self.emit(&self.host_ident(&t.text), t.line);
            } else {
                i = self.word(i, &t)?;
            }
            i += 1;
        }
        Ok(())
    }

    fn number(&mut self, t: &Tok) {
        // The guest compiler accepts C and Metal style suffixes such as `1.h`.
        let hex = t.text.starts_with("0x") || t.text.starts_with("0X");
        let digits = t.text.trim_end_matches(['f', 'F', 'h', 'H']);
        if hex || digits.len() == t.text.len() {
            self.out.push(t.clone());
        } else if digits.contains(['.', 'e', 'E']) {
            self.emit(digits, t.line);
        } else {
            self.emit(&format!("{digits}.0"), t.line);
        }
    }

    /// Translates the identifier at `i`; returns the index of the last token consumed.
    fn word(&mut self, i: usize, t: &Tok) -> Res<usize> {
        let fragment = self.stage == Stage::Fragment;
        let line = t.line;
        match &*t.text {
            "lowp" | "mediump" | "highp" => return Ok(i),
            "precision" if self.is(i + 3, ";") => return Ok(i + 3),
            "main" => {
                self.emit("_gi_main", line);
                return Ok(i);
            }
            "gl_FragColor" if fragment && self.version == 100 => {
                self.color = true;
                self.emit("_gi_color", line);
                return Ok(i);
            }
            "gl_FragData" if fragment && self.version == 100 => {
                let (n, close) = self.subscript(i, MAX_DRAW_BUFFERS)?;
                self.frag_data |= 1 << n;
                self.emit(&format!("_gi_frag{n}"), line);
                return Ok(close);
            }
            "gl_LastFragData" if fragment => {
                let (n, close) = self.subscript(i, MAX_DRAW_BUFFERS)?;
                self.fetch |= 1 << n;
                self.emit(&format!("_gi_last{n}"), line);
                return Ok(close);
            }
            "gl_FragDepth" | "gl_FragDepthEXT" if fragment => {
                self.depth |= self.version == 100;
                self.emit("gl_FragDepth", line);
                return Ok(i);
            }
            "gl_ClipDistance" => {
                if fragment {
                    return err(line, "'gl_ClipDistance' is only supported in a vertex shader");
                }
                if self.clip_declared.is_none() {
                    self.clip_used = self.clip_used.max(self.subscript(i, MAX_CLIP_DISTANCES)?.0 + 1);
                }
                self.emit(if self.native_clip { "gl_ClipDistance" } else { "_gi_clip" }, line);
                return Ok(i);
            }
            "gl_InstanceIDEXT" => {
                self.emit("gl_InstanceID", line);
                return Ok(i);
            }
            _ => {}
        }
        let call = self.is(i + 1, "(");
        if call && self.version == 100 {
            if let Some(&(name, host, coords, extra)) = TEXTURE_FUNCTIONS.iter().find(|f| f.0 == &*t.text) {
                if self.select_sampler(i, name, host, coords, extra)? {
                    return Ok(i + 3);
                }
                self.emit(host, line);
                return Ok(i);
            }
            if t.text.starts_with("texture2DRect") || t.text.starts_with("texture3D") {
                return err(line, format!("'{}' : textures of this type are not supported", t.text));
            }
            if let Some(counts) = self.overloads.get(&t.text) {
                let n = self.args[i + 1] as usize;
                if counts.contains(&n) {
                    let builtin = BUILTINS_100.iter().find(|b| b.0 == &*t.text).map_or(&[][..], |b| b.1);
                    if builtin.contains(&n) {
                        return err(line, format!("Function '{}' overloads a built-in function; this is not supported", t.text));
                    }
                    self.emit(&format!("_g_{}", t.text), line);
                    return Ok(i);
                }
            }
        }
        self.used.insert(t.text.clone());
        let host = match self.located.get(&t.text) {
            Some(h) => h.clone(),
            None => self.host_ident(&t.text),
        };
        self.emit(&host, line);
        Ok(i)
    }

    /// 1.00 shaders may use a loop index to pick from a sampler array; 3.00 needs a constant. Emits a call to
    /// a generated function that compares the index, and returns true if that was needed.
    fn select_sampler(
        &mut self,
        i: usize,
        name: &'static str,
        host: &str,
        coords: &[&str],
        extra: TextureArgs,
    ) -> Res<bool> {
        if !self.is(i + 3, "[") || self.constant(i + 4, self.mate[i + 3]).is_some() {
            return Ok(false);
        }
        let array = self.toks[i + 2].text.clone();
        let Some(&size) = self.sampler_arrays.get(&array) else { return Ok(false) };
        let line = self.toks[i].line;
        if !(1..=32).contains(&size) {
            return err(line, format!("sampler array '{array}' has an unsupported size"));
        }
        let plain = self.host_ident(&array);
        let select = format!("_gi_select_{name}_{plain}").replace("__", "_");
        self.used.insert(array.clone());
        if self.selectors.insert((array, name)) {
            let result = if matches!(extra, TextureArgs::Shadow) { "float" } else { "vec4" };
            let mut code = String::new();
            let mut define = |params: String, args: &str| {
                let _ = write!(code, "{result} {select}(int i, {params}) {{ ");
                for k in 0..size - 1 {
                    let _ = write!(code, "if (i == {k}) return {host}({plain}[{k}], {args}); ");
                }
                let _ = write!(code, "return {host}({plain}[{}], {args}); }} ", size - 1);
            };
            for c in coords {
                match extra {
                    TextureArgs::Bias => {
                        define(format!("{c} p"), "p");
                        if self.stage == Stage::Fragment {
                            define(format!("{c} p, float b"), "p, b");
                        }
                    }
                    TextureArgs::Level => define(format!("{c} p, float l"), "p, l"),
                    TextureArgs::Gradient(g) => define(format!("{c} p, {g} x, {g} y"), "p, x, y"),
                    TextureArgs::Shadow => define(format!("{c} p"), "p"),
                }
            }
            self.helpers.push(Tok::new(Kind::Punct, &code, line));
        }
        self.emit(&select, line);
        self.emit("(", line);
        self.dropped.insert(self.mate[i + 3]);
        Ok(true)
    }
}

fn bits(mask: u32) -> impl Iterator<Item = u32> {
    (0..32).filter(move |n| mask >> n & 1 != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vs(source: &str) -> Result<Shader, String> {
        compile(source.as_bytes(), Stage::Vertex, &Options::default())
    }

    fn fs(source: &str) -> Result<Shader, String> {
        compile(source.as_bytes(), Stage::Fragment, &Options::default())
    }

    fn fragment(source: &str) -> String {
        fs(source).unwrap().text(0)
    }

    fn squeeze(s: &str) -> String {
        s.split_whitespace().collect()
    }

    /// Compares without regard to white space.
    #[track_caller]
    fn has(text: &str, part: &str) {
        assert!(squeeze(text).contains(&squeeze(part)), "missing {part:?} in\n{text}");
    }

    #[track_caller]
    fn lacks(text: &str, part: &str) {
        assert!(!squeeze(text).contains(&squeeze(part)), "unexpected {part:?} in\n{text}");
    }

    const LAYER_VS: &str = r#"
#extension GL_EXT_separate_shader_objects : enable
layout(location = 3) attribute highp vec4 corner;
attribute lowp vec4 tint, sample;
uniform highp mat4 view;
varying lowp vec4 shade[2];
invariant varying mediump vec2 uv;
void main() {
    uv = corner.zw;
    shade[0] = tint; shade[1] = sample;
    gl_Position = view * vec4(corner.xy, 0., 1.);
}"#;

    const LAYER_FS: &str = r#"
precision mediump float;
uniform sampler2D image;
uniform lowp float opacity;
varying lowp vec4 shade[2];
invariant varying mediump vec2 uv;
void main() {
    gl_FragColor = texture2D(image, uv) * shade[0] * opacity + shade[1];
}"#;

    #[test]
    fn qualifiers_and_linking() {
        let (v, f) = (vs(LAYER_VS).unwrap(), fs(LAYER_FS).unwrap());
        let p = link(&v, &f).unwrap();
        assert!(p.vertex.starts_with("#version 300 es\n") && p.fragment.starts_with("#version 300 es\n"));
        has(&p.vertex, "layout(location = 3) in vec4 corner;");
        has(&p.vertex, "in vec4 tint; in vec4 _g_sample;");
        has(&p.vertex, "invariant out vec2 uv;");
        has(&p.vertex, "out vec4 shade[2];");
        has(&p.fragment, "in vec4 shade[2]; in vec2 uv;");
        has(&p.fragment, "layout(location = 0) out vec4 _gi_color;");
        has(&p.fragment, "_gi_color = texture(image, uv)");
        lacks(&p.fragment, "mediump");
        lacks(&p.fragment, "invariant");
        let names: Vec<_> = v.inputs.iter().map(|a| (a.name.as_str(), a.host_name.as_str(), a.location)).collect();
        assert_eq!(names, [("corner", "corner", Some(3)), ("tint", "tint", None), ("sample", "_g_sample", None)]);
        assert_eq!((p.fetch_mask, p.emulated_clip_distances), (0, 0));
    }

    #[test]
    fn link_errors_name_the_varying() {
        let v = vs("varying vec2 a; void main() { a = vec2(0.); gl_Position = vec4(a, a); }").unwrap();
        let link_fs = |s: &str| link(&v, &fs(s).unwrap()).map(|_| ());
        let log = link_fs("varying lowp vec2 b; void main() { gl_FragColor = b.xyxy; }").unwrap_err();
        assert!(log.contains("'b' not written by vertex shader"), "{log}");
        let log = link_fs("varying lowp vec3 a; void main() { gl_FragColor = a.xyxy; }").unwrap_err();
        assert!(log.contains("(vec3 and vec2)"), "{log}");
        assert_eq!(link_fs("varying lowp vec4 unused; void main() { gl_FragColor = vec4(1.); }"), Ok(()));
        let modern = fs("#version 300 es\nout lowp vec4 o; void main() { o = vec4(1.); }").unwrap();
        assert!(link(&v, &modern).unwrap_err().contains("Version 100 and Version 300"));
        assert!(link(&modern, &v).is_err());
    }

    #[test]
    fn varyings_with_locations_match_by_location() {
        let v = vs("layout(location = 1) varying vec2 a; void main() { a = vec2(0.); gl_Position = vec4(1.); }");
        let f = fs("layout(location = 1) varying lowp vec2 b; void main() { gl_FragColor = b.xyxy; }");
        let p = link(&v.unwrap(), &f.unwrap()).unwrap();
        has(&p.vertex, "out vec2 _gi_loc1;");
        has(&p.fragment, "in vec2 _gi_loc1;");
        has(&p.fragment, "_gi_loc1.xyxy");
    }

    const FETCH_FS: &str = r#"
#extension GL_EXT_shader_framebuffer_fetch : require
uniform lowp vec4 source;
void main() {
    lowp vec4 below = gl_LastFragData[0];
    gl_FragData[0] = source + below * (1. - source.a);
    gl_FragData[0].rgb = min(gl_FragData[0].rgb, gl_FragData[0].aaa);
}"#;

    #[test]
    fn framebuffer_fetch_reads_a_copy() {
        let f = fs(FETCH_FS).unwrap();
        assert_eq!(f.fetch_mask, 1);
        let t = f.text(0);
        has(&t, "uniform sampler2D _gi_fb0;");
        has(&t, "_gi_last0 = texelFetch(_gi_fb0, ivec2(gl_FragCoord.xy), 0);");
        has(&t, "vec4 below = _gi_last0;");
        has(&t, "_gi_frag0.rgb = min(_gi_frag0.rgb, _gi_frag0.aaa);");
        // Fetched before any guest code runs.
        assert!(t.find("texelFetch").unwrap() < t.find("_gi_main();").unwrap());
        lacks(&t, "GL_EXT_shader_framebuffer_fetch");
        // The size-only redeclaration that the extension allows.
        let f = fs("mediump vec4 gl_LastFragData[2];\nvoid main() { gl_FragColor = gl_LastFragData[1]; }").unwrap();
        assert_eq!(f.fetch_mask, 2);
        assert!(fs("void main() { int i; gl_FragColor = gl_LastFragData[i]; }").is_err());
    }

    #[test]
    fn framebuffer_fetch_with_inout() {
        let f = fs("#version 300 es\nlayout(location = 1) inout mediump vec3 c;\nvoid main() { c *= .5; }").unwrap();
        assert_eq!((f.fetch_mask, f.version), (2, 300));
        let t = f.text(0);
        has(&t, "layout(location = 1) out vec3 c;");
        has(&t, "c = _gi_last1.xyz;");
    }

    #[test]
    fn unadvertised_extensions_take_the_fallback() {
        let source = b"#ifdef GL_EXT_shader_framebuffer_fetch\nvoid main() { gl_FragColor = gl_LastFragData[0]; }\n\
            #else\nuniform sampler2D copy; void main() { gl_FragColor = texture2D(copy, gl_FragCoord.xy); }\n#endif";
        let none = Options { extensions: &[], native_clip_distance: false };
        assert_eq!(compile(source, Stage::Fragment, &none).unwrap().fetch_mask, 0);
        assert_eq!(compile(source, Stage::Fragment, &Options::default()).unwrap().fetch_mask, 1);
        let require = b"#extension GL_EXT_shader_framebuffer_fetch : require\nvoid main() {}";
        let log = compile(require, Stage::Fragment, &none).unwrap_err();
        assert_eq!(log, "ERROR: 0:1: '' :  extension 'GL_EXT_shader_framebuffer_fetch' is not supported\n");
        let enable = b"#extension GL_NV_thing : enable\nvoid main() {}";
        assert!(compile(enable, Stage::Fragment, &none).unwrap().log.starts_with("WARNING: 0:1:"));
    }

    const CLIP_VS: &str = r#"
#extension GL_APPLE_clip_distance : require
attribute vec4 position;
uniform vec4 planes[3];
varying highp float gl_ClipDistance[3];
void main() {
    gl_Position = position;
    for (int i = 0; i < 2; i++) gl_ClipDistance[i] = dot(planes[i], position);
}"#;
    const PLAIN_FS: &str = "uniform lowp vec4 color; void main() { gl_FragColor = color; }";

    #[test]
    fn clip_distances() {
        let f = fs(PLAIN_FS).unwrap();
        let p = link(&vs(CLIP_VS).unwrap(), &f).unwrap();
        assert_eq!(p.emulated_clip_distances, 3);
        has(&p.vertex, "out float _gi_clip[3];");
        has(&p.vertex, "_gi_clip[2] = 0.0;");
        has(&p.vertex, "_gi_clip[i] = dot(planes[i], position)");
        has(&p.fragment, "in float _gi_clip[3];\nuniform int _gi_clip_mask;");
        has(&p.fragment, "if ((_gi_clip_mask & 4) != 0 && _gi_clip[2] < 0.0) discard;");

        let native = Options { native_clip_distance: true, ..Default::default() };
        let p = link(&compile(CLIP_VS.as_bytes(), Stage::Vertex, &native).unwrap(), &f).unwrap();
        assert_eq!(p.emulated_clip_distances, 0);
        has(&p.vertex, "#extension GL_ANGLE_clip_cull_distance : require");
        has(&p.vertex, "out float gl_ClipDistance[3];");
        lacks(&p.fragment, "clip");

        // Without a declaration the highest constant index gives the size.
        let v = vs("void main() { gl_Position = vec4(1.); gl_ClipDistance[1 + 1] = 1.; }").unwrap();
        assert_eq!(v.clip_distances, 3);
        assert!(vs("varying float gl_ClipDistance[9]; void main() {}").is_err());
    }

    #[test]
    fn texture_functions() {
        let t = fragment(
            "#extension GL_EXT_shader_texture_lod : enable\n\
             uniform sampler2D a; uniform samplerCube c; uniform sampler2DShadow s;\n\
             void main() { highp vec3 p = vec3(.5);\n\
             gl_FragColor = texture2D(a, p.xy, 1.) + texture2DProj(a, p) + texture2DLodEXT(a, p.xy, 2.)\n\
             + texture2DProjLodEXT(a, p, 1.) + texture2DGradEXT(a, p.xy, dFdx(p.xy), dFdy(p.xy))\n\
             + textureCube(c, p) + textureCubeLodEXT(c, p, 0.) + shadow2DEXT(s, p) + shadow2DProjEXT(s, p.xyzz); }",
        );
        for part in [
            "texture(a, p.xy, 1.)", "textureProj(a, p)", "textureLod(a, p.xy, 2.)", "textureProjLod(a, p, 1.)",
            "textureGrad(a, p.xy, dFdx(p.xy), dFdy(p.xy))", "texture(c, p)", "textureLod(c, p, 0.)", "texture(s, p)",
            "textureProj(s, p.xyzz)",
        ] {
            has(&t, part);
        }
        assert!(fs("uniform sampler2DRect r; void main() {}").unwrap_err().contains("'sampler2DRect'"));
    }

    const SELECT_FS: &str = r#"
const int COUNT = 1 + 2;
uniform sampler2D layers[COUNT];
varying highp vec2 at;
void main() {
    lowp vec4 sum = texture2D(layers[0], at);
    for (int i = 1; i < COUNT; i++) sum += texture2D(layers[i], at + vec2(float(i)));
    gl_FragColor = sum;
}"#;

    #[test]
    fn sampler_arrays_indexed_by_a_loop() {
        let t = fragment(SELECT_FS);
        has(&t, "vec4 sum = texture(layers[0], at);");
        has(&t, "_gi_select_texture2D_layers(i, at + vec2(float(i)))");
        has(&t, "vec4 _gi_select_texture2D_layers(int i, vec2 p) { if (i == 0) return texture(layers[0], p);");
        has(&t, "return texture(layers[2], p); }");
    }

    #[test]
    fn names_reserved_by_the_host_are_renamed() {
        let t = fragment(
            "struct Pack { lowp vec4 flat; };\n\
             uniform Pack texture; uniform lowp float a__b, webgl_x, _g_y;\n\
             lowp float round(lowp float smooth) { return smooth + a__b + webgl_x + _g_y; }\n\
             void main() { gl_FragColor = texture.flat * round(1.); }",
        );
        has(&t, "struct Pack { vec4 _g_flat; };");
        has(&t, "uniform Pack _g_texture;");
        has(&t, "float _g_round(float _g_smooth)");
        has(&t, "_gi_color = _g_texture._g_flat * _g_round(1.);");
        lacks(&t, "a__b");
        for name in ["texture.flat", "lights[2].sample[0]", "a__b", "webgl_x", "_g_y", "_ge_0", "___", "x0__y", "plain"] {
            let host = host_name(name, 100);
            assert!(!host.contains("__"), "{host}");
            assert_eq!(guest_name(&host).as_deref(), Some(name), "{host}");
        }
        assert_eq!(host_name("lights[2].sample[0]", 100), "lights[2]._g_sample[0]");
        assert_eq!(host_name("sample", 300), "sample");
        assert_eq!(guest_name("_gi_fb0"), None);
    }

    #[test]
    fn host_logs_use_guest_names() {
        assert_eq!(
            guest_log("ERROR: 0:7: '_g_sample' : bad\n'_gi_frag1' '_gi_last0' '_gi_color' '_gi_main' é"),
            "ERROR: 0:7: 'sample' : bad\n'gl_FragData[1]' 'gl_LastFragData[0]' 'gl_FragColor' 'main' é"
        );
    }

    #[test]
    fn built_in_functions_overloaded_by_the_guest() {
        let t = fragment(
            "lowp float mix(lowp float a) { return a; }\n\
             void main() { gl_FragColor = vec4(mix(1.) + mix(0., 1., .5)); }",
        );
        has(&t, "float _g_mix(float a)");
        has(&t, "_g_mix(1.) + mix(0., 1., .5)");
        let clash = "lowp vec4 mod(lowp vec4 a, lowp int b) { return a; }\nvoid main() { gl_FragColor = mod(vec4(1.), 2); }";
        assert!(fs(clash).unwrap_err().starts_with("ERROR: 0:2: Function 'mod' overloads"));
    }

    #[test]
    fn global_initializers_run_in_main() {
        let t = fragment(
            "uniform lowp float u;\nconst lowp float k = 2.;\nlowp float a = u * k, b = a + 1.;\n\
             void main() { gl_FragColor = vec4(a, b, 0., 1.); }",
        );
        has(&t, "const float k = 2.;");
        has(&t, "float a; float b;");
        let main = &t[t.find("void main()").unwrap()..];
        has(main, "a = u * k; b = a + 1.; _gi_main();");
    }

    #[test]
    fn invariant_and_pragmas() {
        let source = "#pragma STDGL invariant(all)\nvarying vec2 v; invariant v, gl_Position;\nvoid main() {}";
        let v = vs(source).unwrap().text(0);
        has(&v, "#pragma STDGL invariant(all)");
        has(&v, "invariant v; invariant gl_Position;");
        let f = fragment("#pragma STDGL invariant(all)\nvarying lowp vec2 v; invariant v;\nvoid main() {}");
        lacks(&f, "invariant");
    }

    #[test]
    fn literals_and_small_differences() {
        let t = fragment(
            "#extension GL_EXT_frag_depth : enable\n;precision highp float;;\nstruct { float a; } only;\n\
             void main() { precision lowp int; gl_FragColor = vec4(1.h, .5f, 1e2f, 0x1f); gl_FragDepthEXT = 1.; };",
        );
        has(&t, "vec4(1., .5, 1e2, 0x1f)");
        has(&t, "struct _gi_struct_only { float a; }; _gi_struct_only only;");
        has(&t, "gl_FragDepth = gl_FragCoord.z;");
        has(&t, "gl_FragDepth = 1.;");
        let v = vs("#extension GL_EXT_draw_instanced : enable\nvoid main() { gl_Position = vec4(gl_InstanceIDEXT); }");
        has(&v.unwrap().text(0), "vec4(gl_InstanceID)");
    }

    #[test]
    fn version_300_passes_through() {
        let t = fragment(
            "#version 300 es\nprecision mediump float;\nlayout(std140) uniform;\n\
             layout(std140) uniform Block { mat4 m; vec4 c[2]; } block;\n\
             uniform mediump sampler2D texture0; flat in int which; in vec2 uv; layout(location = 0) out vec4 o;\n\
             void main() { switch (which) { case 0: o = texture(texture0, uv); break; default: o = block.c[1u]; } }",
        );
        has(&t, "layout(std140) uniform; layout(std140) uniform Block { mat4 m; vec4 c[2]; } block;");
        has(&t, "flat in int which; in vec2 uv; layout(location = 0) out vec4 o;");
        has(&t, "o = texture(texture0, uv); break;");
        let v = vs("#version 300 es\nin vec2 p; out vec2 uv; void main() { uv = p; gl_Position = p.xyxy; }").unwrap();
        has(&v.text(0), "in vec2 p; out vec2 uv;");
        assert!(vs("#version 310 es\nvoid main() {}").unwrap_err().contains("version '310 es' is not supported"));
    }

    #[test]
    fn preprocessor() {
        let t = fragment(
            "#define ONE 1\n#define ADD(a, b) ((a) + (b))\n#define SELF SELF + ONE\n#define PICK(x) x\n\
             #if ONE == 1 && (defined(GL_ES) || UNKNOWN) && __VERSION__ < 300\nint yes;\n#elif 1\nint no;\n#else\n#error no\n#endif\n\
             #if 0\n #bogus \" '\n #if 1\n #endif\n#endif\n#undef ONE\n#ifndef ONE\n#define ONE 7 /* a\n b */\n#endif\n\
             int self = SELF;\nint z = ADD(PICK(ADD)(1, 2), ONE \\\n);\nint line = __LINE__; // é\nvoid main() {}",
        );
        has(&t, "int yes;");
        lacks(&t, "int no;");
        has(&t, "self = SELF + 7;");
        has(&t, "z = ((((1) + (2))) + (7));");
        has(&t, "line = 25;");
        for (source, message) in [
            ("#if 1\n", "ERROR: 0:1: #endif missing"),
            ("\n#error stop here", "ERROR: 0:2: #error stop here"),
            ("#line 40\n#error x", "ERROR: 0:40: #error x"),
            ("#define F(a) a\nvoid main() { F(1, 2); }", "ERROR: 0:2: Too many args in Macro F"),
            ("void main() { @ }", "ERROR: 0:1: '@' : syntax error"),
            ("void main() {\n", "ERROR: 0:1: 'premature EOF'"),
            ("void f() {}", "ERROR: 0:0: No definition of main in fragment shader"),
        ] {
            let log = fs(source).unwrap_err();
            assert!(log.starts_with(message), "{log}");
        }
    }

    #[test]
    fn host_lines_are_guest_lines() {
        let source = "uniform lowp vec4 a;\n\n#define B a\n\nvoid main() {\n    gl_FragColor = B;\n}";
        let t = fragment(source);
        let body = &t[t.find("#line 1\n").unwrap() + 8..];
        assert!(body.lines().nth(5).unwrap().contains("_gi_color = a;"), "{t}");
        let t = fragment("#line 900\nvoid main() { }");
        has(&t, "#line 900\nvoid _gi_main()");
    }

    #[test]
    fn hostile_sources_fail_cleanly() {
        let doubling: String = (0..64).map(|i| format!("#define A{} A{i} A{i}\n", i + 1)).collect();
        let chain: String = (0..5000).map(|i| format!("#define A{} A{i}\n", i + 1)).collect();
        for source in [
            format!("{doubling}void main() {{ A64 }}"),
            format!("{chain}void main() {{ A5000 }}"),
            format!("#if {}1\n#endif\nvoid main() {{}}", "(".repeat(100_000)),
            format!("#if {}1\n#endif\nvoid main() {{}}", "!".repeat(100_000)),
            format!("#define F(x) x\nvoid main() {{ {} }}", "F(".repeat(5000) + &")".repeat(5000)),
            "#if 1\n".repeat(1000),
            " ".repeat(MAX_SOURCE + 1),
        ] {
            assert!(fs(&source).is_err());
        }
        // Nesting that only the host compiler limits.
        let deep = format!("void main() {{ {}1{}; }}", "(".repeat(50_000), ")".repeat(50_000));
        assert!(fs(&deep).is_ok());
        // Every truncation of a shader that uses all features, and single damaged bytes.
        for source in [LAYER_VS, LAYER_FS, FETCH_FS, CLIP_VS, SELECT_FS] {
            for n in 0..source.len() {
                let mut bytes = source.as_bytes().to_vec();
                for b in [b'(', b'}', b'[', b';', 0xff, b'#'] {
                    bytes[n] = b;
                    let _ = compile(&bytes, Stage::Vertex, &Options::default());
                    let _ = compile(&bytes, Stage::Fragment, &Options::default());
                }
                let _ = compile(&source.as_bytes()[..n], Stage::Vertex, &Options::default());
                let _ = compile(&source.as_bytes()[..n], Stage::Fragment, &Options::default());
            }
        }
    }
}
