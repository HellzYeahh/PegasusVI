//! The D3D12 debug layer's messages (`PEGASUS_D3D12_DEBUG`), moved into
//! our log.

use std::borrow::Cow;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_MESSAGE, D3D12_MESSAGE_SEVERITY_ERROR, ID3D12InfoQueue,
};

use super::Host;

/// The debug layer's id for an enhanced barrier with `SYNC_NONE` as its
/// `SyncAfter` in the same `ExecuteCommandLists` scope as a later use of
/// the resource.
const SYNC_NONE_THEN_USED: i32 = 1417;

/// One message as the queue hands it out: the `D3D12_MESSAGE` header
/// followed by its text, in storage aligned for the header.
struct StoredMessage {
    storage: Vec<u64>,
}

impl StoredMessage {
    /// Message `index` of `queue`, or `None` if it cannot be read or is
    /// empty.
    fn take(queue: &ID3D12InfoQueue, index: u64) -> Option<Self> {
        let mut bytes = 0;
        // SAFETY: asks only for the message's size.
        let sized = unsafe { queue.GetMessage(index, None, &mut bytes) };
        if sized.is_err() || bytes == 0 {
            return None;
        }
        let mut storage = vec![0u64; bytes.div_ceil(size_of::<u64>())];
        // SAFETY: `storage` holds the `bytes` the queue asked for.
        let read =
            unsafe { queue.GetMessage(index, Some(storage.as_mut_ptr().cast()), &mut bytes) };
        read.is_ok().then_some(Self { storage })
    }

    fn header(&self) -> &D3D12_MESSAGE {
        // SAFETY: the queue wrote a whole message at the start of the
        // storage, which is aligned for it.
        unsafe { &*self.storage.as_ptr().cast::<D3D12_MESSAGE>() }
    }

    /// The message's text, without its terminating zeros.
    fn text(&self) -> Cow<'_, str> {
        let header = self.header();
        // SAFETY: the description lies inside the storage the queue filled,
        // `DescriptionByteLength` bytes long.
        let raw = unsafe {
            std::slice::from_raw_parts(header.pDescription, header.DescriptionByteLength)
        };
        match String::from_utf8_lossy(raw) {
            Cow::Borrowed(text) => Cow::Borrowed(text.trim_end_matches('\0')),
            Cow::Owned(text) => Cow::Owned(text.trim_end_matches('\0').to_owned()),
        }
    }
}

/// The resource a [`SYNC_NONE_THEN_USED`] message names ("Resource
/// 0x...:"), so that its barriers are logged from then on.
fn resource_named(id: i32, text: &str) -> Option<usize> {
    if id != SYNC_NONE_THEN_USED {
        return None;
    }
    let (_, rest) = text.split_once("Resource 0x")?;
    let digits = rest.split(':').next()?;
    usize::from_str_radix(digits.trim(), 16).ok()
}

impl Host {
    /// Moves the debug layer's stored messages into our log and empties the
    /// queue; returns the first error among them. `None` without the layer.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let queue = self.messages.as_ref()?;
        let mut first_error: Option<String> = None;
        // SAFETY: a plain count of the stored messages.
        let stored = unsafe { queue.GetNumStoredMessages() };
        for index in 0..stored {
            let Some(message) = StoredMessage::take(queue, index) else {
                continue;
            };
            let header = message.header();
            let (id, severity) = (header.ID.0, header.Severity.0);
            let text = message.text();
            tracing::warn!(id, severity, "D3D12 debug layer: {text}");
            if let Some(resource) = resource_named(id, &text) {
                crate::barriers::named_by_debug_layer(resource);
            }
            // Corruption and error, the most severe.
            let is_error = severity <= D3D12_MESSAGE_SEVERITY_ERROR.0;
            if is_error && first_error.is_none() {
                first_error = Some(text.into_owned());
            }
        }
        // SAFETY: empties the queue we just read.
        unsafe { queue.ClearStoredMessages() };
        first_error
    }
}

#[cfg(test)]
mod tests {
    use super::resource_named;

    #[test]
    fn the_sync_none_message_names_its_resource() {
        let text = "Resource 0x000001F2A3B4C5D0:'tex' is used with SYNC_NONE as SyncAfter";
        assert_eq!(resource_named(1417, text), Some(0x1F2A3B4C5D0));
        assert_eq!(
            resource_named(1417, "prefix: Resource 0x  ab12 :rest"),
            Some(0xab12)
        );
        assert_eq!(resource_named(1417, "Resource 0xff"), Some(0xff));
        // The first "Resource 0x" counts.
        assert_eq!(
            resource_named(1417, "Resource 0x10: and Resource 0x20:"),
            Some(0x10)
        );
    }

    #[test]
    fn other_messages_and_bad_text_name_nothing() {
        assert_eq!(resource_named(1416, "Resource 0x10:"), None);
        assert_eq!(resource_named(1417, "no resource here"), None);
        assert_eq!(resource_named(1417, "Resource 0xzz:"), None);
        assert_eq!(resource_named(1417, "Resource 0x:"), None);
    }
}
