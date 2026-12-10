//! Mesh draws on a host without mesh shaders (`LARP_MESH_COMPUTE=1`,
//! `larp_shader::emit::mesh_vs`): a mesh pipeline is the mesh program translated as a compute
//! pipeline (`crate::pipeline::host::MeshEmu`) and a graphics pipeline of our vertex shader and
//! the title's pixel shader. A mesh draw runs the compute pipeline over the draw's groups, each
//! storing its vertices and primitives into its record of the scratch buffer here, and then
//! draws three vertices for every primitive slot of those records (`crate::draw`).
//!
//! The buffer lies on the card and every view heap shows it, writable, at
//! `larp_shader::emit::mesh_scratch_slot` ([`show`]). A draw whose records do not fit in it runs
//! in parts, each from record 0 (the compute program adds the part's first group to the group
//! numbers it reads, `USER_GROUP_BASE`). Draws follow one another through it: a barrier before
//! each part's dispatch (the last part's vertex reads are done) and one after it (its stores
//! are seen).

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::host;
use crate::hostmem::Pool;

struct Made {
    buffer: ID3D12Resource,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Made {}
// SAFETY: as above.
unsafe impl Sync for Made {}

static MADE: OnceLock<Option<Made>> = OnceLock::new();

/// The scratch buffer, made at its first use.
pub(crate) fn scratch() -> Option<&'static ID3D12Resource> {
    MADE.get_or_init(|| {
        let bytes = larp_shader::emit::MESH_SCRATCH_BYTES;
        let Some(buffer) = host()?.uav_buffer(Pool::Geometry, bytes) else {
            tracing::warn!(bytes, "mesh draws: no scratch buffer made, mesh draws are dropped");
            return None;
        };
        crate::host::name(&buffer, || "mesh scratch".into());
        tracing::info!(
            mib = bytes >> 20,
            slot = larp_shader::emit::mesh_scratch_slot(),
            "mesh draws: a host without mesh shaders runs each as a compute dispatch and a draw of what it stored \
             (LARP_MESH_COMPUTE)"
        );
        Some(Made { buffer })
    })
    .as_ref()
    .map(|m| &m.buffer)
}

/// Shows the scratch buffer in view heap `heap` at the slot shaders reach it by, if mesh
/// programs translate as compute and `first_dynamic`, the heap's first dynamic slot, puts that
/// slot where shaders know it.
pub(crate) fn show(heap: &crate::descriptor::host::HostHeap, first_dynamic: u32) {
    if !larp_shader::emit::mesh_compute_enabled() {
        return;
    }
    let slot = larp_shader::emit::mesh_scratch_slot();
    if first_dynamic + 2 != slot {
        tracing::warn!(first_dynamic, slot, "mesh draws: the scratch buffer is not shown in a view heap whose slots lie elsewhere");
        return;
    }
    if let Some(buffer) = scratch() {
        heap.raw_uav_at(slot, buffer, 0, larp_shader::emit::MESH_SCRATCH_BYTES);
    }
}

/// A barrier between the accesses of the scratch buffer before it and those after.
pub(crate) fn barrier(list: &ID3D12GraphicsCommandList, buffer: &ID3D12Resource) {
    let b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: a borrowed pointer the barrier does not release (as `crate::rt`).
                pResource: unsafe { std::mem::transmute_copy(buffer) },
            }),
        },
    };
    // SAFETY: an open list and a live buffer.
    unsafe { list.ResourceBarrier(&[b]) };
}

/// The groups of a part of a draw whose records are `group_bytes` each.
pub(crate) fn groups_per_part(group_bytes: u32) -> u32 {
    let n = larp_shader::emit::MESH_SCRATCH_BYTES / u64::from(group_bytes.max(16));
    n.clamp(1, 65_535) as u32
}

/// Bytes of a draw's arguments (`D3D12_DRAW_ARGUMENTS`).
const ARGS: u64 = 16;
/// Rows of [`Args::rows`]: up to 256 primitive slots a group.
const ROWS: u32 = 257;
/// Slots of [`Args::ring`].
const RING: u32 = 4096;

/// The draw arguments of indirect mesh draws ([`draw_args`]).
struct Args {
    /// Row `k`: the arguments of a draw of `k` primitive slots an instance and no instance,
    /// `[3k, 0, 0, 0]` (an upload buffer, filled once).
    rows: ID3D12Resource,
    /// The slots draws fill, in turn.
    ring: ID3D12Resource,
    next: std::sync::atomic::AtomicU32,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Args {}
// SAFETY: as above.
unsafe impl Sync for Args {}

static ARGS_MADE: OnceLock<Option<Args>> = OnceLock::new();

fn args() -> Option<&'static Args> {
    ARGS_MADE
        .get_or_init(|| {
            let h = host()?;
            let (rows, at) = h.upload_buffer(Pool::Geometry, u64::from(ROWS) * ARGS)?;
            // SAFETY: a mapped upload buffer of `ROWS` rows of four dwords.
            unsafe {
                let w = at.cast::<u32>();
                for k in 0..ROWS {
                    let row = w.add(k as usize * 4);
                    row.write_unaligned(3 * k);
                    for d in 1..4 {
                        row.add(d).write_unaligned(0);
                    }
                }
            }
            let ring = h.uav_buffer(Pool::Geometry, u64::from(RING) * ARGS)?;
            crate::host::name(&ring, || "mesh draw arguments".into());
            Some(Args {
                rows,
                ring,
                next: std::sync::atomic::AtomicU32::new(0),
            })
        })
        .as_ref()
}

fn global(
    list: &crate::host::HostList,
    (sync_before, access_before): (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS),
    (sync_after, access_after): (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS),
) {
    let global = D3D12_GLOBAL_BARRIER {
        SyncBefore: sync_before,
        SyncAfter: sync_after,
        AccessBefore: access_before,
        AccessAfter: access_after,
    };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &global },
    };
    // SAFETY: an open list; the barrier lives through the call.
    unsafe { list.list7.Barrier(&[group]) };
}

/// The arguments of the draw that follows an indirect mesh dispatch of the title's record at
/// `record` (x, y and z groups; the console's are one-dimensional): `max_primitives * 3`
/// vertices, an instance for each of the x groups (`larp_shader::emit::mesh_vs`). They are a
/// slot of a ring filled on `list` with that row and the record's x, by two copies between
/// barriers: after what wrote the record (the title's culling programs) and the last execution
/// that read the slot, and before the execution that reads it.
pub(crate) fn draw_args(
    list: &crate::host::HostList,
    max_primitives: u32,
    (record, at): (&ID3D12Resource, u64),
) -> Option<(&'static ID3D12Resource, u64)> {
    let a = args()?;
    let row = u64::from(max_primitives.min(ROWS - 1)) * ARGS;
    let slot = u64::from(a.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % RING) * ARGS;
    global(
        list,
        (
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0),
        ),
        (
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_COPY_SOURCE.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0),
        ),
    );
    // SAFETY: an open list; the ring and rows live as long as the process, the list holds the
    // title's record.
    unsafe {
        list.list.CopyBufferRegion(&a.ring, slot, &a.rows, row, ARGS);
        list.list.CopyBufferRegion(&a.ring, slot + 4, record, at, 4);
    }
    global(
        list,
        (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST),
        (D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT),
    );
    Some((&a.ring, slot))
}
