#!/usr/bin/env python3
"""Generates the entry points of the guest OpenGLES library from ops.txt.

usage: gen.py OUTDIR
Writes ops.h, protos.h, entries.c, exports.txt and one link stub per library in imports.txt. Output depends only on ops.txt and this file.

For every gl* operation there is an implementation `R i_glName(struct ctx *x, args...)`, which is what the
dispatch table holds, and an exported `glName(args...)` that calls it with the current context.
Arguments are named a, b, c, ... in the order of the C prototype.
"""
import os, re, sys

here = os.path.dirname(os.path.abspath(__file__))
ops = [tuple(l.split()) for l in open(os.path.join(here, "ops.txt")) if l.strip()]
index = {name: i for i, (name, _, _) in enumerate(ops)}
sigs = {name: ("" if sig == "-" else sig) for name, sig, _ in ops}
mode = {name: m for name, _, m in ops}

# Implemented by hand in state.c, draw.c, pixels.c and query.c.
CUSTOM = set("""
glActiveTexture glBindBuffer glBindBufferBase glBindBufferRange glBindFramebuffer glBindProgramPipelineEXT
glBindRenderbuffer glBindTexture glBindTransformFeedback glBindVertexArray glBindSampler
glBufferData glBufferSubData glClientActiveTexture glClientWaitSync glColorPointer glCopyBufferSubData
glCreateProgram glCreateShader glCreateShaderProgramvEXT glDeleteBuffers glDeleteFencesAPPLE
glDeleteFramebuffers glDeleteProgram glDeleteProgramPipelinesEXT glDeleteQueries glDeleteRenderbuffers
glDeleteSamplers glDeleteShader glDeleteTextures glDeleteTransformFeedbacks glDeleteVertexArrays
glDisable glDisableClientState glDisableVertexAttribArray glDrawArrays glDrawArraysInstanced glDrawElements
glDrawElementsInstanced glDrawRangeElements glEnable glEnableClientState glEnableVertexAttribArray
glFenceSync glFinish glFinishObjectAPPLE glFlush glFramebufferRenderbuffer glFramebufferTexture2D
glGenBuffers glGenFencesAPPLE glGenFramebuffers glGenProgramPipelinesEXT glGenQueries glGenRenderbuffers
glGenSamplers glGenTextures glGenTransformFeedbacks glGenVertexArrays
glGetActiveAttrib glGetActiveUniform glGetActiveUniformBlockName glGetActiveUniformBlockiv glGetAttachedShaders
glGetBooleanv glGetBufferParameteri64v glGetBufferParameteriv glGetError glGetFixedv glGetFloatv
glGetInteger64v glGetIntegerv glGetObjectLabelEXT glGetProgramBinary
glGetProgramInfoLog glGetProgramPipelineInfoLogEXT glGetShaderInfoLog glGetShaderSource glGetString
glGetStringi glGetSynciv glGetTexImage glGetTransformFeedbackVarying glGetUniformIndices glGetUniformfv
glGetUniformiv glGetUniformuiv glGetVertexAttribIiv glGetVertexAttribIuiv glGetVertexAttribfv
glGetVertexAttribiv glMatrixIndexPointerOES glNormalPointer glPixelStorei glPointSizePointerOES glReadPixels
glRenderbufferStorage glRenderbufferStorageMultisample glShaderSource glTexCoordPointer glTexImage2D
glTexImage3D glTexSubImage2D glTexSubImage3D glTransformFeedbackVaryings glVertexAttribDivisor
glVertexAttribIPointer glVertexAttribPointer glVertexPointer glWeightPointerOES
""".split()) | {n for n in sigs if n.startswith("gl") and mode[n] == "local"}

# Entry points that differ from a base name only by a vendor suffix share its implementation, as they share
# one dispatch slot in the stock library. The second kind of sharing is explicit.
ALIAS = {"glInvalidateFramebuffer": "glDiscardFramebufferEXT", "glDeleteProgram": "glDeleteShader"}
for n in sigs:
    b = re.sub("(OES|EXT|APPLE)$", "", n)
    if n.startswith("gl") and b != n and b in sigs:
        assert sigs[b] == sigs[n], n
        ALIAS[n] = b

# C prototypes that differ from the operation's argument letters (names are chosen by the guest, strings are
# joined, lengths are computed).
PROTO = {
    "glCreateProgram": "", "glCreateShader": "u", "glCreateShaderProgramvEXT": "uu<", "glFenceSync": "uu",
    "glShaderSource": "uu<<", "glTransformFeedbackVaryings": "uu<u", "glGetUniformIndices": "uu<>",
    "glGetString": "u", "glGetStringi": "uu", "glGetPointerv": "u>",
}
for n in sigs:
    if n.startswith("glGen") and sigs[n] == "u<":
        PROTO[n] = "u>"

# Byte length of each pointer argument, in order. count(n, size) records GL_INVALID_VALUE for a negative n.
LEN = {}
def rule(names, *exprs):
    for n in names.split():
        LEN[n] = exprs
for n in range(1, 5):
    for t in ("f", "i", "ui"):
        rule(f"glUniform{n}{t}v", f"count(x, b, {4*n})")
        rule(f"glProgramUniform{n}{t}vEXT", f"count(x, c, {4*n})")
    rule(f"glVertexAttrib{n}fv", str(4 * n))
    for m in range(2, 5):
        if n >= 2:
            s = f"{n}" if n == m else f"{n}x{m}"
            rule(f"glUniformMatrix{s}fv", f"count(x, b, {4*n*m})")
            rule(f"glProgramUniformMatrix{s}fvEXT", f"count(x, c, {4*n*m})")
rule("glVertexAttribI4iv glVertexAttribI4uiv glClipPlanef glClipPlanex glGetClipPlanef glGetClipPlanex", "16")
rule("glLoadMatrixf glLoadMatrixx glMultMatrixf glMultMatrixx", "64")
rule("glFogfv glFogxv glLightModelfv glLightModelxv glPointParameterfv glPointParameterxv", "4 * pcount(a)")
rule("glLightfv glLightxv glMaterialfv glMaterialxv glTexEnvfv glTexEnviv glTexEnvxv glTexParameterfv "
     "glTexParameteriv glTexParameterxv glSamplerParameterfv glSamplerParameteriv "
     "glGetLightfv glGetLightxv glGetMaterialfv glGetMaterialxv glGetTexEnvfv glGetTexEnviv glGetTexEnvxv "
     "glGetTexParameterfv glGetTexParameteriv glGetTexParameterxv glGetSamplerParameterfv "
     "glGetSamplerParameteriv", "4 * pcount(b)")
rule("glDrawTexfvOES glDrawTexivOES glDrawTexxvOES", "20")
rule("glDrawTexsvOES", "10")
rule("glClearBufferfv glClearBufferiv glClearBufferuiv", "a == 0x1800 ? 16 : 4")
rule("glDiscardFramebufferEXT glInvalidateSubFramebuffer", "count(x, b, 4)")
rule("glDrawBuffers", "count(x, a, 4)")
rule("glBindAttribLocation", "len0(c)")
rule("glGetAttribLocation glGetUniformLocation glGetUniformBlockIndex glGetFragDataLocation", "len0(b)")
rule("glInsertEventMarkerEXT glPushGroupMarkerEXT", "a ? count(x, a, 1) : len0(b)")
rule("glLabelObjectEXT", "c ? count(x, c, 1) : len0(d)")
rule("glCompressedTexImage2D", "count(x, g, 1)")
rule("glCompressedTexImage3D glCompressedTexSubImage2D", "count(x, h, 1)")
rule("glCompressedTexSubImage3D", "count(x, j, 1)")
rule("glProgramBinary", "count(x, d, 1)")
rule("glShaderBinary", "count(x, a, 4)", "count(x, e, 1)")
rule("glGetFramebufferAttachmentParameteriv glGetFramebufferParameteriAPPLE glGetIntegeri_v glGetProgramiv "
     "glGetProgramPipelineivEXT glGetQueryObjectuiv glGetQueryObjectivEXT glGetQueryiv "
     "glGetRenderbufferParameteriv glGetShaderiv glGetTexLevelParameterfv glGetTexLevelParameteriv", "4")
rule("glGetInteger64i_v", "8")
rule("glGetInternalformativ", "count(x, d, 4)")
rule("glGetShaderPrecisionFormat", "8", "4")
rule("glGetActiveUniformsiv", "count(x, b, 4)", "count(x, b, 4)")

# Statements before (PRE) or after (POST) a generated body.
PRE, POST = {}, {}
for n in """glClear glClearBufferfi glClearBufferfv glClearBufferiv glClearBufferuiv glBlitFramebuffer
            glResolveMultisampleFramebufferAPPLE glCopyTexImage2D glCopyTexSubImage2D glCopyTexSubImage3D""".split():
    PRE[n] = "prep_target(x);"
for n in "glDrawTexfOES glDrawTexfvOES glDrawTexiOES glDrawTexivOES glDrawTexsOES glDrawTexsvOES glDrawTexxOES glDrawTexxvOES".split():
    PRE[n] = "prep_draw(x);"
PRE["glUseProgram"] = "x->program = a;"
PRE["glBeginTransformFeedback"] = "buffers_written(x, 0x8c8e);"
PRE["glCompressedTexImage2D"] = PRE["glCompressedTexSubImage2D"] = PRE["glCompressedTexImage3D"] = PRE["glCompressedTexSubImage3D"] = \
    "int pbo = x->unpack.buffer != 0;"
for n in "glCopyTexImage2D glCompressedTexImage2D glTexStorage2D".split():
    POST[n] = "tex_respecified(x, a);"

CTYPE = {"u": "uint32_t", "f": "float", "h": "uint64_t", "<": "const void *", ">": "void *"}
letters = "abcdefghijklmn"

def params(sig):
    return [(CTYPE[s] + ("" if s in "<>" else " ") + letters[i]) for i, s in enumerate(sig)]

def proto(n):
    return PROTO.get(n, sigs[n])

def body(n):
    sig, sync = sigs[n], mode[n] == "sync"
    words = sum(2 if s in "<>h" else 1 for s in sig)
    lens = LEN.get(n, ())
    assert len(lens) == sum(s in "<>" for s in sig), n
    out = []
    if n in PRE:
        out.append(PRE[n])
    li, names = 0, []
    for i, s in enumerate(sig):
        if s in "<>":
            e = lens[li]
            v = f"n{letters[i]}"
            names.append(v)
            out.append(f"uint32_t {v} = {e};")
            if "count(" in e:
                out.append(f"if ({v} == BAD_LEN) return 0;")
            li += 1
    if sync:
        out.append(f"uint32_t w[{3 + words}];")
        at, k = "w", 3
    else:
        inputs = " + ".join(names)
        out.append(f"uint32_t *w = rec_data(x, OP_{n}, {words}, {inputs});" if names else
                   (f"uint32_t *w = rec(x, OP_{n}, {words});" if words else f"rec(x, OP_{n}, 0);"))
        k = 0
    li = 0
    for i, s in enumerate(sig):
        v = letters[i]
        if s == "u":
            out.append(f"w[{k}] = {v};"); k += 1
        elif s == "f":
            out.append(f"w[{k}] = fbits({v});"); k += 1
        elif s == "h":
            out.append(f"w[{k}] = (uint32_t){v}; w[{k+1}] = (uint32_t)({v} >> 32);"); k += 2
        else:
            ln = f"n{v}"
            if "int pbo" in PRE.get(n, ""):
                out.append(f"if (pbo) {{ w[{k}] = (uint32_t)(uintptr_t){v}; w[{k+1}] = AT_OFFSET; }} else put(x, w + {k}, {v}, {ln});")
            elif sync:
                out.append(f"w[{k}] = ADDR({v}); w[{k+1}] = {v} ? {ln} : 0;")
            else:
                out.append(f"put(x, w + {k}, {v}, {ln});")
            k += 2; li += 1
    if sync:
        out.append(f"return ask(x, OP_{n}, w, {words});")
    else:
        if names:
            out.append("fin(x);")
        if n in POST:
            out.append(POST[n])
        out.append("return 0;")
    return "\n    ".join(out)

def main():
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    gl = [n for n in sigs if n.startswith("gl")]
    with open(f"{outdir}/ops.h", "w") as f:
        f.write("#pragma once\nenum {\n" + "".join(f"    OP_{n} = {i},\n" for n, i in index.items()))
        f.write(f"    NOPS = {len(ops)},\n    NGL = {len(gl)},\n}};\n")
    with open(f"{outdir}/protos.h", "w") as f:
        f.write("#pragma once\n")
        for n in gl:
            if n not in ALIAS:
                f.write(f"R i_{n}({', '.join(['struct ctx *x'] + params(proto(n)))});\n")
    unknown = CUSTOM - set(sigs)
    assert not unknown, unknown
    with open(f"{outdir}/entries.c", "w") as f:
        f.write('#include "n42.h"\n\n')
        for n in gl:
            if n in ALIAS or n in CUSTOM:
                continue
            f.write(f"R i_{n}({', '.join(['struct ctx *x'] + params(proto(n)))}) {{\n    {body(n)}\n}}\n\n")
        f.write("#ifndef N42_TEST\n")
        for n in gl:
            t = ALIAS.get(n, n)
            sig = proto(t)
            args = ", ".join(["x"] + list(letters[:len(sig)]))
            f.write(f"EXPORT R {n}({', '.join(params(sig)) or 'void'}) {{\n"
                    f"    struct ctx *x = current();\n    return x ? i_{t}({args}) : 0;\n}}\n")
        f.write("#endif\n\nconst struct entry entries[NGL] = {\n")
        for n in sorted(gl):
            f.write(f'    {{"{n}", (void *)i_{ALIAS.get(n, n)}}},\n')
        f.write("};\n")
    with open(f"{outdir}/exports.txt", "w") as f:
        extra = open(os.path.join(here, "exports.extra")).read().split()
        f.write("\n".join(sorted(["_" + n for n in gl] + extra)) + "\n")

    # Link stubs: names only, so that no SDK is needed.
    for line in open(os.path.join(here, "imports.txt")):
        path, *symbols = line.split()
        quoted = ", ".join(f"'{s}'" for s in symbols)
        targets = "[ armv7-ios, armv7s-ios ]"
        with open(f"{outdir}/{os.path.basename(path)}.tbd", "w") as f:
            f.write(f"--- !tapi-tbd\ntbd-version: 4\ntargets: {targets}\ninstall-name: '{path}'\n"
                    f"exports:\n  - targets: {targets}\n    symbols: [ {quoted} ]\n...\n")

if __name__ == "__main__":
    main()
