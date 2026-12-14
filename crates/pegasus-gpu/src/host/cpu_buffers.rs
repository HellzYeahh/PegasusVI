//! Buffers the processor reads or writes: read-backs the card copies into,
//! and upload buffers we fill for the card. Each is a piece of one of our
//! heaps (`crate::heaps`) when that works, otherwise a committed buffer
//! made for it alone.

use std::sync::atomic::Ordering;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::{Host, MADE, note_buffer};

/// The two kinds, with what differs between them.
#[derive(Clone, Copy)]
enum CpuSide {
    /// The card writes it, we read it.
    CardWrites,
    /// We write it (mapped), the card reads it.
    CardReads,
}

impl CpuSide {
    /// The name in the notes of host objects (`note_buffer`).
    fn noted_as(self) -> &'static str {
        match self {
            CpuSide::CardWrites => "read-back",
            CpuSide::CardReads => "upload",
        }
    }

    /// The name in the count of objects made (`crate::made`).
    fn made_as(self) -> &'static str {
        match self {
            CpuSide::CardWrites => "read-back buffer",
            CpuSide::CardReads => "upload buffer",
        }
    }

    fn heap_type(self) -> D3D12_HEAP_TYPE {
        match self {
            CpuSide::CardWrites => D3D12_HEAP_TYPE_READBACK,
            CpuSide::CardReads => D3D12_HEAP_TYPE_UPLOAD,
        }
    }

    fn heap_kind(self) -> crate::heaps::HeapKind {
        match self {
            CpuSide::CardWrites => crate::heaps::HeapKind::ReadBackMemory,
            CpuSide::CardReads => crate::heaps::HeapKind::UploadMemory,
        }
    }

    /// The state it is made in: what copies into it need, or what the card
    /// reads it in.
    fn state(self) -> D3D12_RESOURCE_STATES {
        match self {
            CpuSide::CardWrites => D3D12_RESOURCE_STATE_COPY_DEST,
            CpuSide::CardReads => D3D12_RESOURCE_STATE_GENERIC_READ,
        }
    }

    /// Whether it is handed out mapped.
    fn mapped(self) -> bool {
        matches!(self, CpuSide::CardReads)
    }
}

/// A plain buffer of `size` bytes (at least one).
fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Width: size.max(1),
        Height: 1,
        MipLevels: 1,
        DepthOrArraySize: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Quality: 0,
            Count: 1,
        },
        ..Default::default()
    }
}

/// A buffer and its mapping (null if it is not mapped), or nothing.
type CpuBuffer = Option<(ID3D12Resource, *mut u8)>;

impl Host {
    /// A read-back buffer of `bytes`: the card copies into it, we read it.
    /// Its memory is counted against `counted_in`.
    #[track_caller]
    pub(crate) fn read_back_buffer(
        &self,
        counted_in: crate::hostmem::HostPool,
        bytes: u64,
    ) -> Option<ID3D12Resource> {
        self.cpu_buffer(CpuSide::CardWrites, counted_in, bytes)
            .map(|(buffer, _)| buffer)
    }

    /// An upload buffer of `bytes`, handed out mapped for us to fill. Its
    /// memory is counted against `counted_in`.
    #[track_caller]
    pub(crate) fn upload_buffer(
        &self,
        counted_in: crate::hostmem::HostPool,
        bytes: u64,
    ) -> CpuBuffer {
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(bytes, Ordering::Relaxed);
        self.cpu_buffer(CpuSide::CardReads, counted_in, bytes)
    }

    /// A buffer of `side`, with its mapping when it has one (null
    /// otherwise). A piece of one of our heaps first: the card fills a
    /// read-back, the processor an upload, so what the piece held before
    /// does not matter. If the piece will not map it is dropped and a
    /// committed buffer made instead.
    #[track_caller]
    fn cpu_buffer(
        &self,
        side: CpuSide,
        counted_in: crate::hostmem::HostPool,
        size: u64,
    ) -> CpuBuffer {
        let device = &self.device;
        let heap_piece = crate::heaps::placed_buffer(
            device,
            side.heap_kind(),
            counted_in,
            size,
            side.state(),
            D3D12_RESOURCE_FLAG_NONE,
        );
        if let Some(piece) = heap_piece {
            let mut mapping = std::ptr::null_mut();
            // SAFETY: maps the whole of a live upload piece.
            if !side.mapped() || unsafe { piece.Map(0, None, Some(&mut mapping)) }.is_ok() {
                note_buffer(side.noted_as(), &piece, size);
                return Some((piece, mapping.cast()));
            }
        }
        crate::made::at(side.made_as(), size);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: side.heap_type(),
            ..Default::default()
        };
        let desc = buffer_desc(size);
        let mut made: Option<ID3D12Resource> = None;
        let mut mapping = std::ptr::null_mut();
        // Upload and readback buffers are fully overwritten before any read, so
        // `CREATE_NOT_ZEROED` safely avoids kernel zero-fill page faults.
        let heap_flags = crate::agility12::heap_flags_not_zeroed(D3D12_HEAP_FLAG_NONE, false);
        // SAFETY: a plain committed buffer, and for an upload its mapping.
        let outcome = unsafe {
            let create_result = self.device.CreateCommittedResource(
                &heap,
                heap_flags,
                &desc,
                side.state(),
                None,
                &mut made,
            );
            match create_result {
                Ok(()) if side.mapped() => {
                    let Some(buffer) = made.as_ref() else {
                        return self.no_cpu_buffer(side, size, windows::core::Error::empty());
                    };
                    buffer.Map(0, None, Some(&mut mapping))
                }
                other => other,
            }
        };
        if let Err(e) = outcome {
            return self.no_cpu_buffer(side, size, e);
        }
        let buffer = made?;
        crate::hostmem::committed(counted_in, &heap, &buffer);
        crate::residency::set_resource(&self.device, &buffer, crate::residency::Rank::Low);
        note_buffer(side.noted_as(), &buffer, size);
        Some((buffer, mapping.cast()))
    }

    fn no_cpu_buffer(&self, side: CpuSide, size: u64, e: windows::core::Error) -> CpuBuffer {
        match side {
            CpuSide::CardWrites => {
                tracing::warn!(error = %e, size, "host buffers: no read-back buffer")
            }
            CpuSide::CardReads => {
                tracing::warn!(error = %e, size, "host buffers: no upload buffer")
            }
        }
        None
    }
}
