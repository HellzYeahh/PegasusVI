//! Upload memory for the bytes going up into pieces. Small requests share
//! one mapped upload buffer, cut front to back on 16 bytes; a large one gets
//! a buffer of its own. Creating a buffer is a driver call, so it is never
//! done under the table's lock: a request that finds no room says what it
//! lacks, the memory is made unlocked, and the request is tried again with it.

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{Ledger, ledger};

/// Bytes of each shared upload buffer.
const SHARED: u64 = 32 << 20;
/// A request over this many bytes gets a buffer of its own.
const ALONE: u64 = 8 << 20;

/// The shared upload buffer being cut: its mapping and how far it is used.
pub(super) struct Shared {
    buffer: ID3D12Resource,
    mapped: *mut u8,
    next_free: u64,
}

/// What a request found missing.
enum Missing {
    /// A buffer of its own of this many bytes.
    Alone(u64),
    /// A fresh shared buffer.
    Shared,
}

/// Memory made, unlocked, for a [`Missing`].
enum Fresh {
    Alone(ID3D12Resource, *mut u8),
    Shared(Shared),
}

/// Where the bytes of one request go: the upload buffer, the offset in it,
/// and the CPU address of that offset.
pub(super) type Slice = (ID3D12Resource, u64, *mut u8);

impl Ledger {
    /// Cuts `len` bytes, using `fresh` if the request was made before and
    /// came back with memory. A fresh shared buffer replaces the current one
    /// only if that one still lacks room; whatever ends up unused comes back
    /// to be dropped after the lock.
    fn slice(&mut self, len: u64, fresh: Option<Fresh>) -> Result<(Slice, Option<Fresh>), Missing> {
        if len > ALONE {
            return match fresh {
                Some(Fresh::Alone(buffer, mapped)) => Ok(((buffer, 0, mapped), None)),
                _ => Err(Missing::Alone(len)),
            };
        }
        let step = len.next_multiple_of(16);
        let full = match &self.staging {
            Some(shared) => shared.next_free + step > SHARED,
            None => true,
        };
        let unused = if full {
            match fresh {
                Some(Fresh::Shared(shared)) => self.staging.replace(shared).map(Fresh::Shared),
                _ => return Err(Missing::Shared),
            }
        } else {
            fresh
        };
        let shared = self.staging.as_mut().ok_or(Missing::Shared)?;
        let offset = shared.next_free;
        shared.next_free += step;
        // SAFETY: `offset + step` is within the buffer's `SHARED` mapped bytes.
        let at = unsafe { shared.mapped.add(offset as usize) };
        Ok(((shared.buffer.clone(), offset, at), unused))
    }
}

/// Makes the memory a request lacks. Called with no lock held.
fn make(missing: Missing) -> Option<Fresh> {
    let host = crate::host::host()?;
    match missing {
        Missing::Alone(bytes) => {
            let (buffer, mapped) = host.upload_buffer(crate::hostmem::HostPool::Upload, bytes)?;
            Some(Fresh::Alone(buffer, mapped))
        }
        Missing::Shared => {
            let (buffer, mapped) = host.upload_buffer(crate::hostmem::HostPool::Upload, SHARED)?;
            crate::host::name(&buffer, || "upload memory for streamed pieces".into());
            Some(Fresh::Shared(Shared {
                buffer,
                mapped,
                next_free: 0,
            }))
        }
    }
}

/// `len` bytes of upload memory. The table's lock is held only to cut; if
/// memory must be made first, it is made with the lock released and the cut
/// is tried once more (another thread may have made room meanwhile, and the
/// spare is dropped after the lock).
pub(super) fn slice(len: u64) -> Option<Slice> {
    let missing = {
        let mut held = ledger();
        match held.get_or_insert_with(Ledger::default).slice(len, None) {
            Ok((slice, _)) => return Some(slice),
            Err(missing) => missing,
        }
    };
    let fresh = make(missing)?;
    let mut held = ledger();
    let (slice, spare) = held
        .get_or_insert_with(Ledger::default)
        .slice(len, Some(fresh))
        .ok()?;
    // The lock goes first, then the spare buffer.
    drop((held, spare));
    Some(slice)
}
