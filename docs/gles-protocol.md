# GL ES bridge protocol, version 1

The guest OpenGLES library turns GL calls into *operations*. A vCPU decodes them
(`crates/core/src/gpu/protocol.rs`), copies everything they point at into a ring in shared memory, and the
GPU worker executes them with WebGL2. All words are 32-bit little-endian.

    guest library --HVC #0x4e42--> vCPU (protocol.rs) --ring--> GPU worker --reply slot--> vCPU --> guest

## 1. The operation list

`guest/gles/ops.txt` is the only list of operations. The zero-based line number is the operation number.
Lines are only ever appended. A line has three fields separated by one space:

    name arguments mode

`arguments` has one letter per argument, or is `-` when there are none:

| letter | words | meaning |
|---|---|---|
| `u` | 1 | integer, enum, bit field, boolean, 16.16 fixed value, object name. Signed values are sign-extended |
| `f` | 1 | bit pattern of a 32-bit float |
| `h` | 2 | 64-bit integer, low word first |
| `<` | 2 | input pointer: address, length in bytes |
| `>` | 2 | output pointer: address, capacity in bytes |

`mode`:

| mode | meaning |
|---|---|
| `async` | queued; finishes before it is executed; allowed in a batch |
| `sync` | the caller gets a value and/or output data after the GPU worker executed it; not allowed in a batch |
| `host` | executed by the vCPU during the HVC, returns a value; not allowed in a batch |
| `batch` | `n42Batch` only |
| `local` | exported by the library but never sent; the library implements it (section 6). The host answers BAD_OP |

The 457 `gl*` names are exactly those in the export trie of `OpenGLES.framework/OpenGLES` in the armv7s
shared cache of 14G61. The library's other exports (EAGL classes, `EAGLGetVersion`, `GLC*`, constants) are
not operations: the guest library implements them on top of the `n42*` operations.

## 2. The call

    r0 = operation, r1 = address of the call block (4-byte aligned), r2 = its length in words (3..=65536)
    HVC #0x4e42
    r0 = status

Call block:

| word | contents |
|---|---|
| 0 | context id; 0 only for the operations marked "no context" in section 4 |
| 1 | ticket. The guest writes 0 before the first issue and then leaves it alone; the host owns it |
| 2 | result. The guest writes 0 before the first issue; the host writes the value here, or batch progress |
| 3.. | argument words, exactly as many as the operation's argument letters need |

The block must be writable memory. Status:

| r0 | name | meaning |
|---|---|---|
| 0 | DONE | finished; word 2 holds the value (0 if the operation has none) |
| 1 | AGAIN | not finished: issue the same HVC again with the same registers and block |
| 0xffffffff | BAD_OP | unknown or `local` operation, or one that is not allowed in a batch |
| 0xfffffffe | BAD_ARGS | misaligned block, wrong word count, malformed batch, invalid value |
| 0xfffffffd | BAD_CONTEXT | unknown context, or one that belongs to another process |
| 0xfffffffc | TOO_LARGE | input or output data above 8 MiB |
| 0xfffffffb | BAD_SURFACE | unknown surface, or one this process has not registered |
| 0xfffffffa | LOST | the answer can no longer arrive (GPU worker failed or the ticket was reclaimed) |
| 0xfffffff9 | NO_RESOURCES | a host table is full |

So every call in the guest library is the same loop, and nothing else is needed for back-pressure or waiting:

    block[1] = block[2] = 0;
    do status = hvc(op, block, words); while (status == 1);

AGAIN covers a full ring, an answer that has not arrived, and a batch that is taken in several parts. The
host has already slept for up to a millisecond, so the guest does not need to sleep. Interrupts and thread
switches happen between two HVCs. On a negative status nothing of that operation was executed (in a batch:
of the record at word 2).

**Page faults.** If the host cannot read or write a guest address with the caller's own user permissions, the
HVC instruction takes a data abort with the usual DFSR/DFAR. The guest kernel pages the memory in and the HVC
runs again; block words 1 and 2 make that safe. The guest does not have to touch pages in advance. An address
that is really invalid crashes the caller, as with the original library.

**Pointers.** (0, 0) is NULL. A length of `0xffffffff` marks a *buffer offset*: the first word is a byte offset
into the buffer object bound to the matching target and no memory is accessed. Lengths are always given by the
guest library; it computes image sizes from format, type, size and `GL_UNPACK_ALIGNMENT` /
`GL_PACK_ALIGNMENT`, and uses the real length of strings without the terminating NUL. The sum of all inputs of
one call, and the sum of all outputs, is limited to 8 MiB (each rounded up to 8 bytes). Larger work is split
by the guest library: `glTexImage2D` with NULL followed by `glTexSubImage2D` bands, `glBufferData` with NULL
followed by `glBufferSubData` pieces, `glReadPixels` in row bands.

**Outputs.** The capacity must be exactly the size the GL call would write, because the host copies all of it
back on success. If the GPU worker reports that the call failed (a GL error), nothing is copied, so the
application's variables keep their values.

## 3. Batches

`n42Batch` (operation 0) carries many records in one HVC. Its argument words are

    record: word 0 = operation | (record length in words, this word included) << 16
            word 1.. = argument words of that operation

All records use the context id in word 0 of the block. Only `async` operations are allowed. Word 2 is the
progress: the number of record words that were taken. It is host-owned; on AGAIN or after a page fault the
host continues from there. On an error it is the offset of the offending record. When r0 is DONE, everything
was taken. The host may return AGAIN after about 1 MiB of payload to keep interrupt latency low.

Payloads are copied during the HVC, so memory passed to an `async` call must stay unchanged only until the HVC
that contains it has returned. A library that queues records must therefore copy small client data (uniforms,
strings, client arrays) into its own memory next to the batch, and submit at once after a record that points at
a large application buffer. Submit before every `sync` or `host` call, on `glFlush`, on present, on
`setCurrentContext:`, and when the batch is full.

## 4. Operations that are not plain GL

All ids are nonzero and are chosen by the host. A process can only use its own ids.

| operation | arguments | result and effect |
|---|---|---|
| `n42Attach` | cookie address, number of operations the library knows | first call of a process; no context. Value = owner id. BAD_ARGS if the host's list is shorter |
| `n42SharegroupCreate` | | no context. Value = sharegroup id |
| `n42SharegroupDestroy` | sharegroup | no context. Its objects are freed when its last context is gone too |
| `n42ContextCreate` | API (1, 2, 3), sharegroup, flags (0) | no context. Value = context id |
| `n42ContextDestroy` | | destroys the context in word 0 |
| `n42ContextParameter` | name, value | `setParameter:to:`; the GPU worker may ignore unknown names |
| `n42SurfaceCreate` | IOSurfaceID, plane, plane address, plane bytes, width, height, bytes per row, pixel format, bytes per element, flags | no context. Value = surface id (section 7). flags bit 0: the plane is mapped read-only in this process |
| `n42SurfaceDestroy` | surface | no context. After DONE the host never touches this mapping again |
| `n42SurfaceInvalidate` | surface, seed, first row, rows | the CPU changed these rows. rows = 0xffffffff means up to the last row |
| `n42SurfaceFlush` | surface, mode | earlier rendering is complete. mode 0: keep it on the GPU; 1: also write it to guest memory |
| `n42SurfaceSync` | surface | write rendering to guest memory now. Value 0 = memory is current, 1 = not written because the pages are not (or not writably) mapped as recorded |
| `n42TexImageSurface` | surface, target, internal format, width, height, format, type, invert | `texImageIOSurface:...`: the bound texture (or, for target `GL_RENDERBUFFER` 0x8d41, the bound renderbuffer) uses the surface as its storage |
| `n42Present` | surface, renderbuffer, flags (0) | end of a frame; implies `n42SurfaceFlush` mode 0 |
| `n42FrameSync` | n | answers when at most n presents of this context are unfinished |
| `n42ClientData` | block, stride, first vertex, data | section 5 |
| `n42ClientArray` | array, index, size, type, normalized, block, offset | section 5 |
| `n42ReadBuffer` | target, offset, output | reads a range of a buffer object |
| `n42Log` | level, UTF-8 text | no context. Diagnostic text |

"No context" operations accept 0 in word 0. `n42SurfaceDestroy`, `n42SurfaceInvalidate`, `n42SurfaceFlush`,
`n42SurfaceSync` and `n42Present` also accept 0.

**Attach.** The cookie is 16 bytes, 16-byte aligned, in a page the library allocates for this purpose,
writes once, locks with `mlock`, and marks `VM_INHERIT_NONE`. The host writes a random value into it. This
is how the host recognises the process: page tables move when an address space grows, and page-table addresses
are reused after a process exits. When the value has disappeared from physical memory the process is gone and
the host destroys its contexts, sharegroups and surface mappings. A second `n42Attach` from the same process
returns the same owner id. After `fork` the child must attach again.

### Plain GL operations that differ from their C prototype

Pointers become (address, length) pairs in place; everything else keeps its order. Exceptions:

| operation | argument words |
|---|---|
| `glGen*` | n, names. **Input**: the guest library chooses the names |
| `glCreateShader` | name, type |
| `glCreateProgram` | name |
| `glCreateShaderProgramvEXT` | name, type, source (all strings joined) |
| `glFenceSync`, `glFenceSyncAPPLE` | name, condition, flags |
| `glShaderSource` | shader, source (all strings joined) |
| `glTransformFeedbackVaryings` | program, count, names each followed by a NUL, mode |
| `glGetUniformIndices` | program, count, names each followed by a NUL, output indices |
| `glGetString`, `glGetStringi` | name (, index), output buffer. Value = length without NUL. The library caches it |
| `glGet*InfoLog`, `glGetShaderSource`, `glGetActive*`, `glGetProgramBinary` | as in C; the output length pointer is never NULL |

Object names: every `glGen*` / `glCreate*` / `glFenceSync` name is allocated by the guest library, per sharegroup
and per kind (textures, buffers, renderbuffers, samplers, queries, fences, syncs; shaders and programs share one
space). Framebuffers, vertex arrays, transform feedbacks and program pipelines are per context. Name 0 is never
allocated. A name that is bound without `glGen*` creates the object, except in ES 3.

`glFinish`, `glFinishFenceAPPLE` and `glFinishObjectAPPLE` are `sync` and have no value. `glClientWaitSync` answers when
the fence is signalled or the timeout is over; the GPU worker must not block on it. A pure state query may be
answered by the library from its own copy of the state without any HVC. `glGetError` must be sent after pending
records unless the library already knows of an earlier error of its own, which it returns first.

## 5. Vertex arrays and indices

The `*Pointer` operations are sent only with a buffer offset (length 0xffffffff), when a buffer is bound to
`GL_ARRAY_BUFFER`. For client memory the library keeps the pointer itself and, before each draw, sends the
vertices this draw uses:

* `n42ClientData` block, stride, first, data: `data` holds vertices `first`, `first + 1`, ... `stride` bytes apart;
  the last vertex may be shorter. Block numbers are 0..=15. Interleaved attributes share one block.
* `n42ClientArray` array, index, size, type, normalized, block, offset: attribute data for vertex *v* is at
  `(v - first) * stride + offset` of the block. `array` is `GL_VERTEX_ARRAY` (0x8074), `GL_NORMAL_ARRAY` (0x8075),
  `GL_COLOR_ARRAY` (0x8076), `GL_TEXTURE_COORD_ARRAY` (0x8078, index = texture unit), `GL_POINT_SIZE_ARRAY_OES` (0x8b9c),
  `GL_MATRIX_INDEX_ARRAY_OES` (0x8844), `GL_WEIGHT_ARRAY_OES` (0x86ad), or 0 with index = generic attribute.
  `size` may be `GL_BGRA` (0x80e1).

Both apply to the next draw operation of the same context only. They override the array's pointer for that
draw and do not change whether the array is enabled. `first` and the vertex indices of the draw itself are the
application's: the GPU worker places the block in its streaming buffer at an offset of at least `first * stride`
and subtracts it, so buffer-object and client arrays can be mixed.

`glDrawElements` and its variants take the index data as an input pointer, or as a buffer offset when a buffer is
bound to `GL_ELEMENT_ARRAY_BUFFER`. The library scans client indices for the smallest and largest index only if a
client array is enabled. If indices come from a buffer and an attribute comes from client memory, it uses the copy
of the index buffer described in the next section.

## 6. Buffer mapping

`glMapBufferOES`, `glMapBufferRange[EXT]`, `glFlushMappedBufferRange[EXT]`, `glUnmapBuffer[OES]` and the `glGet*Pointerv` queries are
`local`. Mapping returns memory of the guest library:

* `GL_MAP_READ_BIT`: fill it with `n42ReadBuffer` (`sync`) unless the library already has a valid copy.
* Invalidate bits: no contents are needed. Otherwise (this includes `glMapBufferOES`, whose unwritten bytes must
  survive) the copy must hold the current contents, from the library's own copy or `n42ReadBuffer`.
* Unmap sends `glBufferSubData` for the mapped range, or, with `GL_MAP_FLUSH_EXPLICIT_BIT`, flush sends the flushed
  ranges and unmap sends nothing. A buffer mapped for reading only sends nothing.
* The library may keep a copy of buffers that were mapped once or that hold indices, updated by
  `glBufferData` / `glBufferSubData`, and must drop it when the GPU writes the buffer (`glCopyBufferSubData`, transform
  feedback, `glReadPixels` into a buffer).
* Drawing from, or changing, a mapped buffer is `GL_INVALID_OPERATION`, raised by the library.

## 7. Surfaces

A *surface* is one plane of an IOSurface. `n42SurfaceCreate` walks the caller's page tables and records the
physical page of every page of the plane. Registering a plane that is already known (same IOSurfaceID, plane,
geometry and pages), from the same or another process, returns the same surface id with one more mapping, so an
application's rendering is sampled by the compositor without a copy. Every successful create needs one
`n42SurfaceDestroy`. Without flag bit 0 every page is walked for writing, so a mapping that really is read-only
would crash the caller: check it with `vm_region` first. The plane is at most 64 MiB, and `bytes per row * (height - 1) + width * bytes per element` must
fit in `plane bytes`, `width * bytes per element` must not exceed `bytes per row`; heights and widths count blocks for compressed formats.

Rules for the guest library:

* Keep the IOSurface retained and mapped from `n42SurfaceCreate` until `n42SurfaceDestroy` returned DONE.
* Compare `IOSurfaceGetSeed` when a surface texture is bound or drawn from; if it changed, send
  `n42SurfaceInvalidate` with the new seed. The host ignores a repeated seed,
  so send one call per seed that covers all changed rows.
* After rendering, `n42SurfaceFlush` mode 0 or `n42Present` is enough if the next reader is GL or the display. Use mode
  1 or `n42SurfaceSync` if the CPU, the scaler or the JPEG unit reads the surface next.

**Row order.** Row 0 of the memory is the top row. Row *r* of the host texture is always row *r* of the memory,
so t = 0 samples the top row. With `invert` nonzero, GL window y = 0 of a framebuffer that uses the surface is
memory row `height - 1`. CAEAGLLayer renderbuffers are always inverted.

**Pixel formats** as `attachImage:toCoreSurface:invertedRender:` maps them (internal format for textures / renderbuffers):

| IOSurface format | internal format | format | type |
|---|---|---|---|
| `BGRA`, `S3bb` | RGBA / RGBA8 | BGRA 0x80e1 | 0x8367 |
| `RGBA` | RGBA / RGBA8 | RGBA | 0x8367 |
| `L565` | RGB / RGB565 | RGB | 0x8363 |
| `L555`, `S555`, `5551`, `s551` | RGBA / RGB5_A1 | RGBA | 0x8034 |
| `4444` | RGBA / RGBA4 | BGRA | 0x8033 |
| `A008` | ALPHA | ALPHA | UNSIGNED_BYTE |
| `L008` | LUMINANCE | LUMINANCE | UNSIGNED_BYTE |

The pixel format word is the four-character code as IOSurface returns it: `BGRA` is 0x42475241.

**Dirty tracking.** Each surface has a range of rows that are newer in guest memory (set by creation,
`n42SurfaceInvalidate` and writes by emulated DMA devices) and a flag that rendering is newer on the GPU. The GPU
worker uploads the rows before it samples or draws on the surface. DMA devices ask for a write-back before they
read. The display does not need one: `SurfaceTable::find` maps a scan-out address to the surface, and the GPU worker
shows its texture directly.

**Write-back.** The host writes a row range only through a mapping for which, at that moment, every page of the
range still translates to the recorded physical page in the page tables of its owner with user write permission,
and the owner's cookie is intact. The page about to be written is checked again immediately before it is
written. Otherwise nothing more is written and the caller is told the surface is stale. When a different
IOSurface is registered on any of the same bytes, the older surface is stale for good. Sharing only a page is
harmless: SpringBoard packs its icons one after the other, and two neighbours own half of a page each. A live process cannot
free pages under a write because it holds the IOSurface until `n42SurfaceDestroy` completes; if a process is killed
during a write-back, the remaining exposure is the copy of a single page.

## 8. Shared memory between vCPUs and the GPU worker

One allocation, the arena, with base address `B`. Every offset below, and every offset in a record, is a byte
offset from `B`; `B` is 4096-byte aligned.

| offset | word |
|---|---|
| 0x00 | magic 0x4732344e |
| 0x04 | version = 1 |
| 0x08 | ring capacity in words, a power of two |
| 0x0c | ring offset |
| 0x10 | number of reply slots |
| 0x14 | offset of the first reply slot |
| 0x18 | reply slot stride in bytes |
| 0x1c | GPU state, written by the GPU worker: 0 starting, 1 running, 2 failed |
| 0x40 | HEAD: words ever produced, modulo 2^32 (written by the vCPUs) |
| 0x80 | TAIL: words ever consumed, modulo 2^32 (written by the GPU worker) |

The ring is empty when HEAD == TAIL. The index of a record is `TAIL & (capacity - 1)`. The GPU worker waits on HEAD with
`Atomics.wait`, reads records up to HEAD, and stores TAIL with `Atomics.store` followed by `Atomics.notify` when it no
longer needs the record and its payload (at least every few records, and always before it sleeps).

Record:

| word | contents |
|---|---|
| 0 | length in words, this header included; always even |
| 1 | operation; 0xffff is padding up to the end of the ring: skip it |
| 2 | context id or 0 |
| 3 | sequence number |
| 4 | offset of the reply slot, or 0 if no answer is expected |
| 5 | number of argument words |
| 6.. | argument words, then the payloads |

A record never wraps. Argument words are the guest's, except that an input pointer's address becomes the offset of
the copied payload (8-byte aligned, valid until TAIL passes the record), and an output pointer's address becomes the
offset of the buffer to fill (8-byte aligned, valid until the answer is given, zeroed). NULL is (0, 0). A buffer offset
keeps both words, length 0xffffffff included.

Records whose arguments differ from the guest's:

| operation | argument words in the ring |
|---|---|
| `n42SharegroupCreate`, `n42SharegroupDestroy` | sharegroup |
| `n42ContextCreate` | API, sharegroup, flags; the new id is in word 2 |
| `n42SurfaceCreate` | surface, IOSurfaceID, plane, width, height, bytes per row, pixel format, bytes per element. Not sent when the surface was already known |
| `n42SurfaceDestroy` | surface, owner. Also sent without reply slot when a process is gone |

`n42Attach`, `n42Batch` and `n42SurfaceInvalidate` never appear; `take_dirty` below reports the invalidated rows.

Reply slot:

| offset | word |
|---|---|
| +0 | state: 1 = waiting. The GPU worker stores 2 (success) or 3 (failed, outputs are not copied) last, then notifies |
| +4 | value |
| +8 | unused |

Every record with a reply slot must be answered exactly once. Answers may come out of order and after TAIL has passed
the record. If the WebGL context is lost for good, set the GPU state to 2 and notify the pending slots.

The GPU worker instantiates the same wasm module as the vCPUs. Shader translation (`shader.rs`), pixel decoding
(`formats.rs`) and surface access (`surface.rs`) are Rust functions it calls; the ring carries the guest's original GLSL and
pixels.

### Surface functions for the GPU worker

`SurfaceTable` methods, wrapped by exports in `crates/web`:

| method | use |
|---|---|
| `take_dirty(id)` | rows to upload before the surface is used, as (first, count), or nothing |
| `read_rows(ram, id, first, out)` | copies whole rows, tightly packed as `bytes per row`, into a staging buffer |
| `mark_rendered(id)` | the texture is now newer than guest memory; returns a nonzero version |
| `rendered(id)` | whether the texture is newer than guest memory |
| `write_rows(ram, id, first, data, version)` | write-back of rows in the layout of `read_rows`; pass the version of the image read back with its last part and 0 with earlier parts. Answers `Done`, `Stale` or `Unknown` |
| `detach(id, owner)` | for `n42SurfaceDestroy`. True: that was the last mapping, free the texture. Write back first if rendering is newer |
| `plane(id)` | geometry and pixel format |
| `find(pa)` | the surface at a physical address, and the byte offset in its plane |

### Functions for the machine

`Gl::new(ram, RING_WORDS, park)` creates the arena and the surface table; `park` sleeps on and wakes a shared word
(`Atomics.wait` / `Atomics.notify`). `Gl::call(cpu, ram, r0, r1, r2)` executes one HVC: `Ok(v)` goes to r0; for `Err(fault)`
take a data abort whose return address is the HVC itself. It may sleep for about a millisecond, so call it without
holding locks that devices need. A DMA device calls `Gl::flush_for_device(pa, len)` before it reads memory and waits until it
answers true, and `SurfaceTable::device_wrote(pa, len)` after it wrote; both take physical addresses.
