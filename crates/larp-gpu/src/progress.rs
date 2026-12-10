//! Diagnostics, with device-removed data on (`LARP_D3D12_DRED`): where the
//! card stands in each list, for a wait that does not end. Before every
//! noted command ([`crate::host::HostList`] `note`) the list writes the
//! command's number twice into a slot of its own in a read-back buffer
//! (`WriteBufferImmediate`): once when the card reaches the place
//! (`MARKER_IN`), once when the work recorded before it has finished
//! (`MARKER_OUT`). A list whose card work stalls shows the command it
//! stands in: begun, and the one after it not. This is what vkd3d-proton's
//! breadcrumbs give where they work; they do not on Mesa's Intel driver.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// Slots in the buffer: lists past this many share them, round robin.
const SLOTS: u32 = 1 << 16;
/// No list has written the word yet.
pub(crate) const NONE: u32 = u32::MAX;

struct Buffer {
    _resource: ID3D12Resource,
    at: u64,
    words: *mut u32,
}
// SAFETY: the mapping stays for the process; words are read and written
// volatile, each slot by its one list's recording thread or a reader.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

fn buffer() -> Option<&'static Buffer> {
    static BUFFER: OnceLock<Option<Buffer>> = OnceLock::new();
    BUFFER
        .get_or_init(|| {
            let device = &crate::host::host()?.device;
            let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: u64::from(SLOTS) * 8,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut resource: Option<ID3D12Resource> = None;
            let mut words = std::ptr::null_mut();
            // SAFETY: plain object creation and a whole-buffer map.
            unsafe {
                device
                    .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut resource)
                    .ok()?;
                let resource = resource.as_ref()?;
                resource.Map(0, None, Some(&mut words)).ok()?;
                std::ptr::write_bytes(words.cast::<u8>(), 0xff, SLOTS as usize * 8);
            }
            let resource = resource?;
            // SAFETY: a live buffer.
            let at = unsafe { resource.GetGPUVirtualAddress() };
            tracing::info!("progress markers on (LARP_D3D12_DRED): {SLOTS} slots of the card's place in each list");
            Some(Buffer { _resource: resource, at, words: words.cast() })
        })
        .as_ref()
}

/// A slot for a list, cleared: [`NONE`] in both words. Called as the list
/// begins a recording, when no earlier recording of it is on the card.
pub(crate) fn take(slot: &AtomicU32) -> Option<u32> {
    let b = buffer()?;
    let mut s = slot.load(Ordering::Relaxed);
    if s == NONE {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        s = NEXT.fetch_add(1, Ordering::Relaxed) % SLOTS;
        slot.store(s, Ordering::Relaxed);
    }
    // SAFETY: inside the mapping.
    unsafe {
        b.words.add(2 * s as usize).write_volatile(NONE);
        b.words.add(2 * s as usize + 1).write_volatile(NONE);
    }
    Some(s)
}

/// Records, in `list`, the writes of command number `index` into `slot`.
pub(crate) fn mark(list: &ID3D12GraphicsCommandList, slot: u32, index: u32) {
    let Some(b) = buffer() else { return };
    let Ok(list2) = list.cast::<ID3D12GraphicsCommandList2>() else { return };
    let at = b.at + u64::from(slot) * 8;
    let params = [
        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: at, Value: index },
        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: at + 4, Value: index },
    ];
    let modes = [D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT];
    // SAFETY: an open list; the buffer is a read-back one, always a copy
    // destination.
    unsafe { list2.WriteBufferImmediate(2, params.as_ptr(), Some(modes.as_ptr())) };
}

/// The numbers the card wrote into `slot` last: the command it reached,
/// and the one before which all work had finished.
pub(crate) fn read(slot: u32) -> Option<(u32, u32)> {
    let b = buffer()?;
    if slot == NONE {
        return None;
    }
    // SAFETY: inside the mapping.
    unsafe { Some((b.words.add(2 * slot as usize).read_volatile(), b.words.add(2 * slot as usize + 1).read_volatile())) }
}
