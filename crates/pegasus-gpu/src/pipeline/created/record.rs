//! One creation as the list stores it, written while the title's call is
//! read ([`PsoRecord`]) and read back from the file ([`Body`]).
//!
//! A body is: the shader count (one byte); per shader its stage number
//! (one byte, an index into [`STAGES`]) and the short hash of its
//! container (u64, little endian); then one byte saying whether the
//! creation was a stream (0: no), and for a stream its subobjects, each as
//! its type (u32), the length of its data (u32) and the data. An input
//! layout's data is written out in place of its pointers: the element
//! count, then per element its semantic name behind its length and its six
//! remaining fields as u32.

use std::ffi::{CStr, CString};

use windows::Win32::Graphics::Direct3D12::{D3D12_INPUT_ELEMENT_DESC, D3D12_INPUT_LAYOUT_DESC};

use super::super::Shader;
use super::super::host::TitleGraphics;

/// Stage names by the number a body gives them.
pub(super) const STAGES: [&str; 8] = [
    "vertex",
    "pixel",
    "domain",
    "hull",
    "geometry",
    "compute",
    "amplification",
    "mesh",
];

/// The subobject type of an input layout, the one whose data holds pointers.
pub(super) const INPUT_LAYOUT: u32 = 12;

/// Bytes one shader takes in a body: its stage number and its short hash.
const SHADER_BYTES: usize = 1 + 8;

/// The data of the largest subobject the graphics state reads; a stored
/// subobject is replayed in a buffer this large, so a short one reads zeros.
const LARGEST_SUBOBJECT: usize = 336;

/// What an input element keeps besides its name, as six u32.
const ELEMENT_FIELDS: usize = 6;

/// A creation being taken down: the shaders and the stream are noted in
/// whatever order the creation path reaches them, so they are kept apart
/// until the body is put together.
pub(crate) struct PsoRecord {
    /// [`SHADER_BYTES`] per shader, in the order noted.
    stages: Vec<u8>,
    /// The subobjects as stored; `None` for a creation that is no stream.
    stream: Option<Vec<u8>>,
}

impl PsoRecord {
    pub(crate) fn new(is_stream: bool) -> Self {
        Self {
            stages: Vec::new(),
            stream: is_stream.then(Vec::new),
        }
    }

    /// Notes a shader. One of a stage the list has no number for, or whose
    /// hash is not hex, is left out.
    pub(crate) fn shader(&mut self, shader: &Shader) {
        let Some(number) = STAGES.iter().position(|name| *name == shader.stage) else {
            return;
        };
        let Ok(short) = u64::from_str_radix(&shader.hash, 16) else {
            return;
        };
        // The count is one byte: a 256th shader overflows it, which debug
        // builds stop at (release builds store the count wrapped).
        debug_assert!(
            self.stages.len() / SHADER_BYTES < 255,
            "more than 255 shaders"
        );
        self.stages.push(number as u8);
        self.stages.extend(short.to_le_bytes());
    }

    /// Notes a subobject the graphics state read; ignored for a record that
    /// is no stream.
    ///
    /// # Safety
    /// `start` points at a whole subobject of type `type_id`, `length`
    /// bytes long, and an input layout's elements and names are alive for
    /// the call.
    pub(crate) unsafe fn subobject(&mut self, type_id: u32, start: *const u8, length: usize) {
        let Some(out) = self.stream.as_mut() else {
            return;
        };
        if type_id != INPUT_LAYOUT {
            // SAFETY: the caller's subobject; its data follows the 4-byte type.
            let data =
                unsafe { std::slice::from_raw_parts(start.add(4), length.saturating_sub(4)) };
            put_u32(out, type_id);
            put_u32(out, data.len() as u32);
            out.extend_from_slice(data);
            return;
        }
        // SAFETY: an input layout subobject holds its description 8 bytes in.
        let desc = unsafe {
            start
                .add(8)
                .cast::<D3D12_INPUT_LAYOUT_DESC>()
                .read_unaligned()
        };
        if desc.pInputElementDescs.is_null() {
            return;
        }
        // SAFETY: the title's element array, `NumElements` long, alive for the call.
        let elements: &[D3D12_INPUT_ELEMENT_DESC] = unsafe {
            std::slice::from_raw_parts(desc.pInputElementDescs, desc.NumElements as usize)
        };
        put_u32(out, type_id);
        // The data's length is known once it is written: patched in below.
        let length_at = out.len();
        put_u32(out, 0);
        put_u32(out, desc.NumElements);
        for element in elements {
            // SAFETY: each element names its semantic with a C string of the title's.
            let semantic = unsafe { CStr::from_ptr(element.SemanticName.0.cast()) }.to_bytes();
            put_u32(out, semantic.len() as u32);
            out.extend_from_slice(semantic);
            let fields: [u32; ELEMENT_FIELDS] = [
                element.SemanticIndex,
                element.Format.0 as u32,
                element.InputSlot,
                element.AlignedByteOffset,
                element.InputSlotClass.0 as u32,
                element.InstanceDataStepRate,
            ];
            fields.into_iter().for_each(|field| put_u32(out, field));
        }
        let written = (out.len() - length_at - 4) as u32;
        out[length_at..length_at + 4].copy_from_slice(&written.to_le_bytes());
    }

    /// The body the list stores for this creation.
    pub(super) fn encode(&self) -> Vec<u8> {
        let stream = self.stream.as_deref();
        let mut encoded = Vec::with_capacity(2 + self.stages.len() + stream.map_or(0, <[u8]>::len));
        encoded.push((self.stages.len() / SHADER_BYTES) as u8);
        encoded.extend_from_slice(&self.stages);
        encoded.push(u8::from(stream.is_some()));
        encoded.extend_from_slice(stream.unwrap_or_default());
        encoded
    }
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend(value.to_le_bytes());
}

/// Takes fixed-size fields off the front of a byte slice.
pub(super) struct Cursor<'a>(pub(super) &'a [u8]);

impl<'a> Cursor<'a> {
    pub(super) fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        if self.0.len() < count {
            return None;
        }
        let (front, rest) = self.0.split_at(count);
        self.0 = rest;
        Some(front)
    }

    pub(super) fn byte(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }

    pub(super) fn le_u32(&mut self) -> Option<u32> {
        let raw: [u8; 4] = self.take(4)?.try_into().ok()?;
        Some(u32::from_le_bytes(raw))
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// A stored body that reads whole, borrowed from the file's bytes: nothing
/// is copied or decoded until it is asked for.
#[derive(Clone, Copy)]
pub(super) struct Body<'a> {
    /// [`SHADER_BYTES`] per shader, every stage number checked.
    stages: &'a [u8],
    /// The subobjects of a stream, every length checked; `None`: no stream.
    stream: Option<&'a [u8]>,
}

impl<'a> Body<'a> {
    /// The body in `bytes`, or `None` if it does not read: a stage number
    /// past [`STAGES`], or a field or subobject cut short. After a flag of 0
    /// the rest of the body is not looked at.
    pub(super) fn read(bytes: &'a [u8]) -> Option<Body<'a>> {
        let mut cursor = Cursor(bytes);
        let count = usize::from(cursor.byte()?);
        let stages = cursor.take(count * SHADER_BYTES)?;
        if stages
            .chunks_exact(SHADER_BYTES)
            .any(|shader| usize::from(shader[0]) >= STAGES.len())
        {
            return None;
        }
        if cursor.byte()? == 0 {
            return Some(Body {
                stages,
                stream: None,
            });
        }
        let stream = cursor.0;
        while !cursor.is_empty() {
            cursor.le_u32()?;
            let length = cursor.le_u32()? as usize;
            cursor.take(length)?;
        }
        Some(Body {
            stages,
            stream: Some(stream),
        })
    }

    /// The shaders: stage name and short hash (the first 8 bytes of the
    /// container's BLAKE3, read as a big-endian number).
    pub(super) fn stage_refs(
        &self,
    ) -> impl ExactSizeIterator<Item = (&'static str, u64)> + Clone + 'a {
        self.stages.chunks_exact(SHADER_BYTES).map(|shader| {
            let short = u64::from_le_bytes(shader[1..].try_into().expect("8 bytes"));
            (STAGES[usize::from(shader[0])], short)
        })
    }

    /// The raw subobjects of a stream; `None` for a creation that was none.
    pub(super) fn stream(&self) -> Option<&'a [u8]> {
        self.stream
    }
}

/// The graphics state the title's call made of stored subobjects: each is
/// handed to [`TitleGraphics::read`] as the title passed it (its type, then
/// its data), an input layout through [`TitleGraphics::lay_out_inputs`].
pub(super) fn replay_state(stream: &[u8]) -> TitleGraphics {
    let mut state = TitleGraphics::default();
    let mut cursor = Cursor(stream);
    while let (Some(type_id), Some(length)) = (cursor.le_u32(), cursor.le_u32()) {
        let Some(data) = cursor.take(length as usize) else {
            break;
        };
        if type_id == INPUT_LAYOUT {
            if let Some((names, fields)) = layout_elements(data) {
                state.lay_out_inputs(names, fields);
            }
            continue;
        }
        let mut staged = [0u8; 4 + LARGEST_SUBOBJECT];
        let kept = data.len().min(LARGEST_SUBOBJECT);
        staged[..4].copy_from_slice(&type_id.to_le_bytes());
        staged[4..4 + kept].copy_from_slice(&data[..kept]);
        // SAFETY: a buffer as large as any subobject the state reads.
        unsafe { state.read(type_id, staged.as_ptr()) };
    }
    state
}

/// An input layout's semantic names and element fields from its stored
/// data; `None` if it does not read (cut short, or a name holding a NUL).
fn layout_elements(data: &[u8]) -> Option<(Vec<CString>, Vec<[u32; ELEMENT_FIELDS]>)> {
    let mut cursor = Cursor(data);
    let declared = cursor.le_u32()? as usize;
    // The count comes from a file: reserve no more than the data can hold,
    // at least a name length and the fields per element.
    let room = declared.min(cursor.0.len() / (4 + 4 * ELEMENT_FIELDS));
    let (mut semantics, mut elements) = (Vec::with_capacity(room), Vec::with_capacity(room));
    while elements.len() < declared {
        let length = cursor.le_u32()? as usize;
        semantics.push(CString::new(cursor.take(length)?).ok()?);
        let mut element = [0u32; ELEMENT_FIELDS];
        for field in &mut element {
            *field = cursor.le_u32()?;
        }
        elements.push(element);
    }
    Some((semantics, elements))
}
