//! Mesh programs as compute programs, for a host without mesh shaders.
//!
//! Intel's Xe-LP (the integrated graphics of Tiger Lake to Raptor Lake) has no mesh pipeline;
//! Mesa ANV offers mesh shaders from Xe-HPG on. The title draws nearly all of its world with
//! mesh programs. On such a host a mesh program runs as a compute program, one thread group
//! per mesh group as before, that stores what it would output into a scratch buffer, each group
//! its own record ([`MeshRecord`]); a vertex shader of ours then draws the record's triangles,
//! three vertices per primitive slot, each reading the slot's indices and the vertex they name
//! (`emit::meshemu`).
//!
//! `setMeshOutputCounts` is dropped: the draw draws every slot. The translated mesh programs
//! always declare their maxima and start every primitive culled (indices 0, 0, 0, a triangle of
//! no area, which the host culls), so a slot the group does not use draws nothing.

use std::collections::HashMap;

use super::{Attr, Bin, Module, Op, Term, V, map_operands};

type Why = &'static str;

// `dx.op` codes.
const GROUP_ID: i64 = 94;
const SET_MESH_OUTPUT_COUNTS: i64 = 168;
const EMIT_INDICES: i64 = 169;
const GET_MESH_PAYLOAD: i64 = 170;
const STORE_VERTEX_OUTPUT: i64 = 171;
const STORE_PRIMITIVE_OUTPUT: i64 = 172;
const RAW_BUFFER_STORE: u32 = 140;

const PAYLOAD: Why = "mesh as compute: a mesh program reading an amplification payload";
const NOT_CONSTANT: Why = "mesh as compute: an output store with a computed element or column";
const UNKNOWN_ELEMENT: Why = "mesh as compute: an output store to an element the signature lacks";
const OVERLOAD: Why = "mesh as compute: an output store of a type other than f32 or i32";

/// Where a mesh group's outputs lie in its record of the scratch buffer: its vertices (each
/// its vertex outputs, one dword a column), then its primitives (each a dword of its three
/// vertex indices, a byte each from the lowest, then its primitive outputs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MeshRecord {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// Byte offset of each vertex output element in a vertex.
    pub vertex_offsets: Vec<u32>,
    pub vertex_stride: u32,
    /// Byte offset of each primitive output element in a primitive (from 4, past the indices).
    pub prim_offsets: Vec<u32>,
    pub prim_stride: u32,
}

impl MeshRecord {
    /// From the columns of each vertex output and each primitive output element.
    pub(crate) fn new(max_vertices: u32, max_primitives: u32, vertex_cols: &[u8], prim_cols: &[u8]) -> Self {
        let place = |cols: &[u8], first: u32| {
            let mut at = first;
            let offsets: Vec<u32> = cols
                .iter()
                .map(|&c| {
                    let o = at;
                    at += 4 * u32::from(c.max(1));
                    o
                })
                .collect();
            (offsets, at)
        };
        let (vertex_offsets, vertex_stride) = place(vertex_cols, 0);
        let (prim_offsets, prim_stride) = place(prim_cols, 4);
        Self {
            max_vertices,
            max_primitives,
            vertex_offsets,
            vertex_stride: vertex_stride.max(4),
            prim_offsets,
            prim_stride,
        }
    }

    /// Where the primitives begin in a record.
    pub(crate) fn prims_at(&self) -> u32 {
        self.max_vertices * self.vertex_stride
    }

    /// The bytes of a group's record (records lie this far apart).
    pub(crate) fn group_bytes(&self) -> u32 {
        (self.prims_at() + self.max_primitives * self.prim_stride).next_multiple_of(16)
    }

    /// As dwords, for the container part that carries it to the vertex shader and the host.
    pub(crate) fn words(&self) -> Vec<u32> {
        let mut w = vec![self.max_vertices, self.max_primitives, self.vertex_stride, self.prim_stride];
        w.push(self.vertex_offsets.len() as u32);
        w.extend(&self.vertex_offsets);
        w.push(self.prim_offsets.len() as u32);
        w.extend(&self.prim_offsets);
        w
    }

    pub(crate) fn from_words(w: &[u32]) -> Option<Self> {
        let (&[max_vertices, max_primitives, vertex_stride, prim_stride, nv], rest) = w.split_first_chunk::<5>()?;
        let (vertex_offsets, rest) = rest.split_at_checked(nv as usize)?;
        let (&np, rest) = rest.split_first()?;
        let prim_offsets = rest.get(..np as usize)?;
        Some(Self {
            max_vertices,
            max_primitives,
            vertex_offsets: vertex_offsets.to_vec(),
            vertex_stride,
            prim_offsets: prim_offsets.to_vec(),
            prim_stride,
        })
    }
}

impl Module {
    /// The instructions of `block`'s body.
    pub(crate) fn body_len(&self, block: usize) -> usize {
        self.blocks[block].body.len()
    }

    /// Moves the instructions of `block` from position `from` on to its top. For a prologue the
    /// caller made at the end of the entry block, reading nothing made after it.
    pub(crate) fn hoist_tail(&mut self, block: usize, from: usize) {
        let body = &mut self.blocks[block].body;
        let mut moved: Vec<u32> = body.drain(from..).collect();
        moved.append(body);
        *body = moved;
    }

    /// The `dx.op.rawBufferStore` of floats or of integers.
    fn raw_store(&mut self, float: bool) -> u32 {
        let (i32t, i8t, void) = (self.int(32), self.int(8), self.void());
        let value = if float { self.float() } else { i32t };
        let i8p = self.ptr(i8t);
        let handle = self.named_struct("dx.types.Handle", vec![i8p]);
        let name = if float { "rawBufferStore.f32" } else { "rawBufferStore.i32" };
        self.dx_func(name, Attr::NoUnwind, void, &[handle, i32t, i32t, value, value, value, value, i8t, i32t])
    }

    /// `record + index * stride + extra`, made at the end of `body`.
    fn slot_at(&mut self, body: &mut Vec<u32>, record: V, index: V, stride: u32, extra: u32) -> V {
        let i32t = self.int(32);
        let s = self.i32(stride);
        let o = self.make(body, i32t, Op::Bin(Bin::Mul, index, s));
        let o = self.make(body, i32t, Op::Bin(Bin::Add, o, record));
        if extra == 0 {
            return o;
        }
        let e = self.i32(extra);
        self.make(body, i32t, Op::Bin(Bin::Add, o, e))
    }

    /// Rewrites a mesh program's outputs as stores to the raw buffer `scratch` in its group's
    /// record, which begins `record` bytes into the buffer (both made at the top of the entry
    /// block). `group`: the title's group number and the group id read the caller made it from;
    /// it takes the place of every other group id read in x (the host runs a large dispatch in
    /// parts, each from its own record 0). On `Err` the module is part rewritten: the caller
    /// keeps a copy.
    pub(crate) fn mesh_compute(&mut self, rec: &MeshRecord, scratch: V, record: V, group: Option<(V, u32)>) -> Result<(), Why> {
        let i32t = self.int(32);
        let void = self.void();
        let f32t = self.float();
        let code = self.i32(RAW_BUFFER_STORE);
        let (mask, align) = (self.i8(1), self.i32(4));
        let (undef_i, undef_f) = (self.undef(i32t), self.undef(f32t));
        let (k8, k16) = (self.i32(8), self.i32(16));
        for b in 0..self.blocks.len() {
            let old = std::mem::take(&mut self.blocks[b].body);
            let mut body = Vec::with_capacity(old.len());
            for i in old {
                match self.dx_code(i) {
                    Some(SET_MESH_OUTPUT_COUNTS) => {}
                    Some(GET_MESH_PAYLOAD) => return Err(PAYLOAD),
                    Some(EMIT_INDICES) => {
                        // (code, primitive, three vertex indices)
                        let Op::Call(_, args) = self.insts[i as usize].op.clone() else { unreachable!() };
                        let second = self.make(&mut body, i32t, Op::Bin(Bin::Shl, args[3], k8));
                        let third = self.make(&mut body, i32t, Op::Bin(Bin::Shl, args[4], k16));
                        let two = self.make(&mut body, i32t, Op::Bin(Bin::Or, args[2], second));
                        let packed = self.make(&mut body, i32t, Op::Bin(Bin::Or, two, third));
                        let at = self.slot_at(&mut body, record, args[1], rec.prim_stride, rec.prims_at());
                        let f = self.raw_store(false);
                        let args = vec![code, scratch, at, undef_i, packed, undef_i, undef_i, undef_i, mask, align];
                        self.make(&mut body, void, Op::Call(f, args));
                    }
                    Some(c @ (STORE_VERTEX_OUTPUT | STORE_PRIMITIVE_OUTPUT)) => {
                        // (code, element, row, column, value, vertex or primitive)
                        let Op::Call(f, args) = self.insts[i as usize].op.clone() else { unreachable!() };
                        let name = &self.funcs[f as usize].name;
                        let float = if name.ends_with(".f32") {
                            true
                        } else if name.ends_with(".i32") {
                            false
                        } else {
                            return Err(OVERLOAD);
                        };
                        let id = self.int_value(args[1]).ok_or(NOT_CONSTANT)?;
                        let row = self.int_value(args[2]).ok_or(NOT_CONSTANT)?;
                        let col = self.int_value(args[3]).ok_or(NOT_CONSTANT)?;
                        if row != 0 || !(0..4).contains(&col) {
                            return Err(UNKNOWN_ELEMENT);
                        }
                        let vertex = c == STORE_VERTEX_OUTPUT;
                        let (offsets, stride, first) = if vertex {
                            (&rec.vertex_offsets, rec.vertex_stride, 0)
                        } else {
                            (&rec.prim_offsets, rec.prim_stride, rec.prims_at())
                        };
                        let offset = *usize::try_from(id).ok().and_then(|id| offsets.get(id)).ok_or(UNKNOWN_ELEMENT)?;
                        let at = self.slot_at(&mut body, record, args[5], stride, first + offset + 4 * col as u32);
                        let store = self.raw_store(float);
                        let u = if float { undef_f } else { undef_i };
                        // (the element offset is an i32 whatever the stored type)
                        let args = vec![code, scratch, at, undef_i, args[4], u, u, u, mask, align];
                        self.make(&mut body, void, Op::Call(store, args));
                    }
                    _ => body.push(i),
                }
            }
            self.blocks[b].body = body;
        }

        // The title's group number for every other group id read in x.
        if let Some((value, own)) = group {
            let zero = |m: &Module, v: V| m.int_value(v) == Some(0);
            let mut to: HashMap<u32, V> = HashMap::new();
            for i in 0..self.insts.len() as u32 {
                if i != own
                    && self.dx_code(i) == Some(GROUP_ID)
                    && matches!(&self.insts[i as usize].op, Op::Call(_, a) if a.get(1).is_some_and(|&c| zero(self, c)))
                {
                    to.insert(i, value);
                }
            }
            let resolve = |v: &mut V| {
                if let V::Inst(x) = *v
                    && let Some(&new) = to.get(&x)
                {
                    *v = new;
                }
            };
            for i in 0..self.insts.len() {
                map_operands(&mut self.insts[i].op, resolve);
            }
            for b in 0..self.blocks.len() {
                if let Some(Term::CondBr(mut c, t, f)) = self.blocks[b].term {
                    resolve(&mut c);
                    self.blocks[b].term = Some(Term::CondBr(c, t, f));
                }
            }
        }
        self.well_formed()
    }
}

#[cfg(test)]
mod tests {
    use super::MeshRecord;

    #[test]
    fn record_layout_and_words() {
        // Position (4 columns) and two attributes (2 and 3 columns); one primitive output of 1.
        let r = MeshRecord::new(64, 126, &[4, 2, 3], &[1]);
        assert_eq!(r.vertex_offsets, vec![0, 16, 24]);
        assert_eq!(r.vertex_stride, 36);
        assert_eq!(r.prim_offsets, vec![4]);
        assert_eq!(r.prim_stride, 8);
        assert_eq!(r.prims_at(), 64 * 36);
        assert_eq!(r.group_bytes(), (64 * 36 + 126 * 8_u32).next_multiple_of(16));
        assert_eq!(MeshRecord::from_words(&r.words()), Some(r));
    }
}
