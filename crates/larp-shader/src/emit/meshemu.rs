//! Mesh pipelines on a host without mesh shaders (`LARP_MESH_COMPUTE=1`).
//!
//! The title draws nearly all of its world with mesh programs; Intel's Xe-LP (the integrated
//! graphics of Tiger Lake to Raptor Lake) has no mesh pipeline, so there a mesh draw drew
//! nothing. With the switch a mesh program translates as a compute program
//! ([`Shader::mesh_compute`], `bitcode::meshemu`): one thread group per mesh group, as before,
//! storing its vertices and primitives into its record of a scratch buffer that every view heap
//! shows at [`mesh_scratch_slot`]. A mesh draw of `n` groups becomes that dispatch, a barrier,
//! and a draw of `max_primitives * 3` vertices and `n` instances with a vertex shader of ours
//! ([`mesh_vs`]) and the title's pixel shader: instance `g` draws group `g`'s record, its vertex
//! `3p + k` corner `k` of primitive slot `p`, read from the vertex the slot names. A slot the
//! group does not use names vertex 0 three times, a triangle of no area, which the host culls.
//! (Instances, so that an indirect draw takes its count from the title's record as it is.)
//!
//! The record's layout and the program's output signatures ride in the compute program's
//! container, as parts of ours ([`MESH_RECORD`], [`MESH_OUTPUTS`], [`MESH_PRIMS`]): the
//! host reads the layout from there ([`mesh_layout`]) and makes the vertex shader from them
//! when it makes the pipeline.
//!
//! Per-primitive outputs reach the pixel shader as flat values of all three corners. A
//! console group runs its threads as one thread group of the host's choosing (no wave size is
//! required, as for mesh shaders).

use super::bitcode::{Attr, Bin, Cast, MeshRecord, Term, V, pred};
use super::container::SigElement;
use super::shader::{Shader, flags, heap_view_slot};
use crate::ShaderError;
use crate::dxbc::{Container, FourCC};

/// The container part with the record layout (`bitcode::MeshRecord::words`).
pub const MESH_RECORD: [u8; 4] = *b"XMSH";
/// The container part with the mesh program's vertex output signature.
pub const MESH_OUTPUTS: [u8; 4] = *b"XSG1";
/// The container part with the mesh program's primitive output signature.
pub const MESH_PRIMS: [u8; 4] = *b"XPG1";

/// Bytes of the scratch buffer: the host runs a mesh draw in parts of at most this many bytes
/// of records.
pub const MESH_SCRATCH_BYTES: u64 = 256 << 20;

/// Whether mesh programs translate as compute programs (`LARP_MESH_COMPUTE`, part of what a
/// translation is made with: [`crate::SWITCHES`]).
pub fn mesh_compute_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_MESH_COMPUTE").is_some_and(|v| v != "0" && !v.is_empty()))
}

/// The view-heap slot of the scratch buffer's raw view (writable): the third of a view heap's
/// fixed dynamic slots, after the heap view's and the loop report's.
pub fn mesh_scratch_slot() -> u32 {
    heap_view_slot() + 2
}

/// What the host needs of a mesh program translated as compute ([`mesh_layout`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshLayout {
    /// Bytes of a group's record.
    pub group_bytes: u32,
    /// Primitive slots of a group: the draw draws three vertices for each.
    pub max_primitives: u32,
}

/// The layout of a mesh program translated as compute, from its container (`None`: not one).
pub fn mesh_layout(dxil: &[u8]) -> Option<MeshLayout> {
    let c = Container::parse(dxil).ok()?;
    let rec = MeshRecord::from_words(&words(c.part(FourCC(MESH_RECORD))?.data))?;
    Some(MeshLayout {
        group_bytes: rec.group_bytes(),
        max_primitives: rec.max_primitives,
    })
}

/// The wave size a translated program requires (its `PSV0` lane counts, when they agree), if any.
pub fn required_wave_size(dxil: &[u8]) -> Option<u32> {
    let c = Container::parse(dxil).ok()?;
    let d = c.part(FourCC::PSV0)?.data;
    let at = |o: usize| d.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    // (the runtime info's size, then its lane counts 16 bytes in)
    let (min, max) = (at(20)?, at(24)?);
    (min == max && min != 0).then_some(min)
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect()
}

impl Shader {
    /// This mesh program as a compute program that stores its outputs in its group's record of
    /// the scratch buffer (see the module notes). `base`: the user-data dword of the host's
    /// group base (`USER_GROUP_BASE`), added to the group id the program reads, for a draw the
    /// host runs in parts. On `Err` the program is as it was.
    pub fn mesh_compute(&mut self, base: Option<u32>) -> Result<MeshLayout, &'static str> {
        let mesh = self.mesh.ok_or("mesh as compute: not a mesh program")?;
        if self.threads.is_none() {
            return Err("mesh as compute: no thread group");
        }
        let cols = |els: &[SigElement]| els.iter().map(|e| e.cols).collect::<Vec<u8>>();
        let rec = MeshRecord::new(mesh.max_vertices, mesh.max_primitives, &cols(&self.outputs), &cols(&self.prims));
        if u64::from(rec.group_bytes()) > MESH_SCRATCH_BYTES {
            return Err("mesh as compute: a group's record larger than the scratch buffer");
        }
        let kept = self.m.clone();
        // The prologue, made at the end of the entry block and moved to its top: the scratch
        // buffer, the group's record, and the title's group number.
        let e = self.entry;
        let from = self.m.body_len(e);
        let slot = self.m.i32(mesh_scratch_slot());
        let (sampler, nonuniform) = (self.m.bool(false), self.m.bool(false));
        let h = self.op(e, "createHandleFromHeap", Attr::ReadNone, self.t.handle, 218, &[slot, sampler, nonuniform]);
        // (a raw buffer, writable)
        let h = self.annotate(e, h, 11 | 0x1000, 0);
        let zero = self.m.i32(0);
        let gid = self.op(e, "groupId.i32", Attr::ReadNone, self.t.i32, 94, &[zero]);
        let bytes = self.m.i32(rec.group_bytes());
        let record = self.m.bin(e, Bin::Mul, gid, bytes);
        let group = match base {
            Some(index) => {
                let ud = self.user_data_handle();
                let row = self.m.i32(index / 4);
                let r = self.op(e, "cbufferLoadLegacy.i32", Attr::ReadOnly, self.t.cbuf_ret, 59, &[ud, row]);
                let b = self.m.extract(e, r, index % 4);
                Some(self.m.bin(e, Bin::Add, gid, b))
            }
            None => None,
        };
        self.m.hoist_tail(e, from);
        let V::Inst(own) = gid else {
            return Err("mesh as compute: the group id is not an instruction");
        };
        if let Err(why) = self.m.mesh_compute(&rec, h, record, group.map(|g| (g, own))) {
            self.m = kept;
            return Err(why);
        }
        let record_bytes: Vec<u8> = rec.words().iter().flat_map(|w| w.to_le_bytes()).collect();
        self.extra_parts = vec![
            (MESH_RECORD, record_bytes),
            (MESH_OUTPUTS, super::container::signature(&self.outputs, false)),
            (MESH_PRIMS, super::container::signature(&self.prims, false)),
        ];
        self.mesh = None;
        self.outputs.clear();
        self.prims.clear();
        self.flags |= flags::RESOURCE_HEAP | flags::RAW_BUFFERS;
        Ok(MeshLayout {
            group_bytes: rec.group_bytes(),
            max_primitives: rec.max_primitives,
        })
    }
}

/// The vertex shader (a DXIL container) that draws the records of the mesh program translated
/// as compute `cs` ([`Shader::mesh_compute`]) for the pixel shader `ps`, if the pipeline has
/// one: instance `g` is group `g`, its vertex `3p + k` corner `k` of primitive slot `p` (see
/// the module notes). Its outputs are the mesh program's vertex outputs, then its primitive outputs (the
/// same value at all three corners), each in the register the pixel shader reads it from (one
/// the pixel shader does not read: in a register past those).
pub fn mesh_vs(cs: &[u8], ps: Option<&[u8]>) -> Result<Vec<u8>, ShaderError> {
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    let c = Container::parse(cs)?;
    let part = |fourcc: [u8; 4]| c.part(FourCC(fourcc)).map(|p| p.data);
    let rec = part(MESH_RECORD)
        .and_then(|d| MeshRecord::from_words(&words(d)))
        .ok_or_else(|| unsupported("mesh vertex shader: not a mesh program translated as compute"))?;
    let vertex_outputs = match part(MESH_OUTPUTS) {
        Some(d) => super::signature(d)?,
        None => Vec::new(),
    };
    let prim_outputs = match part(MESH_PRIMS) {
        Some(d) => super::signature(d)?,
        None => Vec::new(),
    };
    if vertex_outputs.len() != rec.vertex_offsets.len() || prim_outputs.len() != rec.prim_offsets.len() {
        return Err(unsupported("mesh vertex shader: the record does not match the signatures"));
    }
    let wanted = match ps {
        Some(ps) => {
            let c = Container::parse(ps)?;
            match c.part(FourCC::ISG1) {
                Some(p) => super::signature(p.data)?,
                None => Vec::new(),
            }
        }
        None => Vec::new(),
    };
    let same = |a: &SigElement, b: &SigElement| a.index == b.index && a.name.eq_ignore_ascii_case(&b.name);

    // The outputs: (element, primitive output, byte offset in its vertex or primitive). Not a
    // shading rate: a vertex shader's needs variable-rate shading per primitive, which a host
    // without mesh shaders lacks too.
    let mut outs: Vec<(SigElement, bool, u32)> = Vec::new();
    for (e, &o) in vertex_outputs.iter().zip(&rec.vertex_offsets) {
        outs.push((e.clone(), false, o));
    }
    for (e, &o) in prim_outputs.iter().zip(&rec.prim_offsets) {
        outs.push((e.clone(), true, o));
    }
    outs.retain(|(e, _, _)| e.kind != 29);
    // Registers: the pixel shader's for what it reads, then fresh rows past every one used.
    let mut next = wanted.iter().filter_map(|w| w.row.map(|r| r + 1)).max().unwrap_or(0);
    let mut placed = vec![false; outs.len()];
    for (k, (e, _, _)) in outs.iter_mut().enumerate() {
        if let Some(w) = wanted.iter().find(|w| same(w, e)).filter(|w| w.row.is_some()) {
            // In the pixel shader's columns: the ones it declares, of what the program wrote.
            e.row = w.row;
            e.col = w.col;
            e.cols = e.cols.min(w.cols);
            placed[k] = true;
        }
    }
    for (k, (e, _, _)) in outs.iter_mut().enumerate() {
        if !placed[k] {
            e.row = Some(next);
            e.col = 0;
            next += 1;
        }
    }
    let mut s = Shader::new(false);
    let system = |name: &str, kind: u8, row: u32| SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 5,
        interp: 0,
        row: Some(row),
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    };
    s.inputs = vec![system("SV_VertexID", 1, 0), system("SV_InstanceID", 2, 1)];
    s.outputs = outs
        .iter()
        .map(|(e, prim, _)| SigElement {
            // As `emit_program` declares a vertex shader's outputs (and `rect_list_gs` its own);
            // a primitive's values are the same at its three corners.
            interp: match (e.kind, e.comp, prim) {
                (0, _, true) => 1,
                (3, _, _) => 4,
                (0 | 6 | 7, 9, _) => 2,
                (0, _, _) => 1,
                _ => 0,
            },
            usage: (1 << e.cols) - 1,
            half: false,
            ..e.clone()
        })
        .collect();
    let b = s.entry;
    let i32t = s.t.i32;
    let input = |s: &mut Shader, id: u32| {
        let args = [s.m.i32(id), s.m.i32(0), s.m.i8(0), s.m.undef(i32t)];
        s.op(b, "loadInput.i32", Attr::ReadNone, i32t, 4, &args)
    };
    let in_group = input(&mut s, 0);
    let group = input(&mut s, 1);
    let three = s.m.i32(3);
    let slot = s.m.bin(b, Bin::UDiv, in_group, three);
    let corner = s.m.bin(b, Bin::URem, in_group, three);
    let bytes = s.m.i32(rec.group_bytes());
    let record = s.m.bin(b, Bin::Mul, group, bytes);
    let scratch = {
        let at = s.m.i32(mesh_scratch_slot());
        let (sampler, nonuniform) = (s.m.bool(false), s.m.bool(false));
        let h = s.op(b, "createHandleFromHeap", Attr::ReadNone, s.t.handle, 218, &[at, sampler, nonuniform]);
        // (a raw buffer, writable: the view the compute program stores through)
        s.annotate(b, h, 11 | 0x1000, 0)
    };
    s.flags |= flags::RESOURCE_HEAP | flags::RAW_BUFFERS;
    // `cols` dwords from byte `at` of the scratch buffer, as floats.
    let load = |s: &mut Shader, at: V, cols: u8| -> Vec<V> {
        let (u, mask, align) = (s.m.undef(s.t.i32), s.m.i8((1u8 << cols) - 1), s.m.i32(4));
        let r = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[scratch, at, u, mask, align]);
        (0..u32::from(cols)).map(|k| s.m.extract(b, r, k)).collect()
    };
    let add = |s: &mut Shader, a: V, n: u32| {
        let n = s.m.i32(n);
        s.m.bin(b, Bin::Add, a, n)
    };
    // The slot's primitive: its three vertex indices, a byte each.
    let prim_stride = s.m.i32(rec.prim_stride);
    let prim = s.m.bin(b, Bin::Mul, slot, prim_stride);
    let prim = s.m.bin(b, Bin::Add, record, prim);
    let prim = add(&mut s, prim, rec.prims_at());
    let packed = load(&mut s, prim, 1)[0];
    let packed = s.m.cast(b, Cast::Bitcast, packed, i32t);
    let byte = |s: &mut Shader, k: u32| {
        let shift = s.m.i32(8 * k);
        let x = s.m.bin(b, Bin::LShr, packed, shift);
        let ff = s.m.i32(0xff);
        s.m.bin(b, Bin::And, x, ff)
    };
    let (i0, i1, i2) = (byte(&mut s, 0), byte(&mut s, 1), byte(&mut s, 2));
    let (k0, k1) = (s.m.i32(0), s.m.i32(1));
    let first = s.m.cmp(b, pred::EQ, corner, k0);
    let second = s.m.cmp(b, pred::EQ, corner, k1);
    let later = s.m.select(b, second, i1, i2);
    let named = s.m.select(b, first, i0, later);
    let vertex_stride = s.m.i32(rec.vertex_stride);
    let vert = s.m.bin(b, Bin::Mul, named, vertex_stride);
    let vert = s.m.bin(b, Bin::Add, record, vert);
    for (id, (e, primitive, offset)) in outs.iter().enumerate() {
        let from = if *primitive { prim } else { vert };
        let at = add(&mut s, from, *offset);
        let values = load(&mut s, at, e.cols);
        let float = s.outputs[id].comp == 9;
        for (col, v) in values.into_iter().enumerate() {
            let (name, v) = if float {
                ("storeOutput.f32", v)
            } else {
                ("storeOutput.i32", s.m.cast(b, Cast::Bitcast, v, i32t))
            };
            let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col as u8), v];
            s.op(b, name, Attr::NoUnwind, s.t.void, 5, &args);
        }
    }
    s.m.terminate(b, Term::Ret);
    Ok(s.finish())
}
