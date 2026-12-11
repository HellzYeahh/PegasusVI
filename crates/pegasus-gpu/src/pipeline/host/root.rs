//! The root signature of a host pipeline, laid out from what its stages'
//! translated programs bind: per stage, a block of root constants for its
//! user data, then its root constant views, shader resource views and
//! unordered access views in the program's order, then its static
//! samplers. Heaps are indexed directly by the shaders.
//!
//! The layout is decided first as plain entries; the D3D12 description,
//! whose tables point at their ranges, is only built to be serialized.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, PoisonError, RwLock};

use pegasus_shader::emit::{
    ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_FAULTS, SLOT_TABLES, StaticSampler, USER_DATA_SPACE, sites,
};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, Result};

use super::{BindPlan, Lined, Shader, Stage, translation};

/// One root parameter as the layout decides it.
#[derive(Clone, Copy)]
enum Entry {
    /// A stage's user data: this many root constants.
    UserData(u32),
    /// A root descriptor of this type at this register.
    Root(D3D12_ROOT_PARAMETER_TYPE, u8),
    /// A table of one view of this kind at this register.
    OneView(D3D12_DESCRIPTOR_RANGE_TYPE, u8),
}

/// A root signature's parameters, each with the stages that see it, and
/// its static samplers.
pub(super) struct Layout {
    entries: Vec<(Entry, D3D12_SHADER_VISIBILITY)>,
    samplers: Vec<D3D12_STATIC_SAMPLER_DESC>,
}

/// How a program's root view at `register` is bound. A table of one view
/// for the title's UAVs (a view of the buffer's host copy, whose size
/// bounds the shader's writes) and for our table lists (`SLOT_TABLES`,
/// bounded by the view of the scratch chunk). A root descriptor for
/// everything else: the title's root SRVs and constant views, at their
/// bytes in the host copy (`crate::draw`), and ours (the tables of strides
/// and of raw view shifts, the directory of title memory by address and
/// its fault notes, ray tracing's counts and position views).
fn entry_for(kind: D3D12_ROOT_PARAMETER_TYPE, register: u8) -> Entry {
    let ours_at_root = |register: u8| {
        register == SLOT_FAULTS
            || register == sites::SLOT_RT_COUNTS
            || crate::rt::is_positions_slot(register)
    };
    match kind {
        D3D12_ROOT_PARAMETER_TYPE_UAV if !ours_at_root(register) => {
            Entry::OneView(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, register)
        }
        D3D12_ROOT_PARAMETER_TYPE_SRV if register == SLOT_TABLES => {
            Entry::OneView(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, register)
        }
        _ => Entry::Root(kind, register),
    }
}

/// A program's static sampler as the root signature holds it, at
/// register `register` for the stages `seen_by`.
fn static_sampler(
    sampler: &StaticSampler,
    register: u32,
    seen_by: D3D12_SHADER_VISIBILITY,
) -> D3D12_STATIC_SAMPLER_DESC {
    let [u, v, w] = sampler
        .address
        .map(|mode| D3D12_TEXTURE_ADDRESS_MODE(mode as i32));
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(sampler.filter as i32),
        AddressU: u,
        AddressV: v,
        AddressW: w,
        MipLODBias: sampler.mip_lod_bias,
        MaxAnisotropy: sampler.max_anisotropy,
        ComparisonFunc: D3D12_COMPARISON_FUNC(sampler.comparison as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(sampler.border as i32),
        MinLOD: sampler.min_lod,
        MaxLOD: sampler.max_lod,
        ShaderRegister: register,
        RegisterSpace: SAMPLER_SPACE,
        ShaderVisibility: seen_by,
    }
}

impl Layout {
    /// The layout of the stages' bindings, in their order, and each stage
    /// with where its bindings went. `None` if a stage is not translated.
    pub(super) fn of(lineup: &[Lined]) -> Option<(Layout, Vec<Stage>)> {
        let mut layout = Layout {
            entries: Vec::new(),
            samplers: Vec::new(),
        };
        let mut stages = Vec::with_capacity(lineup.len());
        for &(shader, seen_by, quad) in lineup {
            stages.push(layout.bind(shader, seen_by, quad)?);
        }
        Some((layout, stages))
    }

    /// How many root parameters and static samplers it has.
    #[cfg(test)]
    pub(super) fn counts(&self) -> (usize, usize) {
        let Layout { entries, samplers } = self;
        (entries.len(), samplers.len())
    }

    /// Adds a parameter; its index.
    fn add(&mut self, entry: Entry, seen_by: D3D12_SHADER_VISIBILITY) -> u32 {
        self.entries.push((entry, seen_by));
        self.entries.len() as u32 - 1
    }

    fn bind(
        &mut self,
        shader: &Arc<Shader>,
        seen_by: D3D12_SHADER_VISIBILITY,
        quad_variant: bool,
    ) -> Option<Stage> {
        let runs = translation(shader, quad_variant)?;
        let program = &runs.host;
        let hash = shader.hash.as_str();
        let binds_structure = program
            .root_srvs
            .iter()
            .any(|&slot| sites::is_rtas_slot(slot));
        let in_sites_table = u64::from_str_radix(hash, 16).is_ok_and(sites::listed);
        let mut stage = Stage {
            shader: Arc::clone(shader),
            masked: quad_variant,
            walks_by_sites: in_sites_table && !binds_structure,
            heap_holds_structures: crate::shader_replace::heap_structures(hash),
            bind_plan: BindPlan::of(runs),
            user_data: None,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
        };
        let user_dwords = program.user_data_dwords();
        if user_dwords != 0 {
            let at = self.add(Entry::UserData(user_dwords), seen_by);
            stage.user_data = Some((at, user_dwords));
        }
        let views = [
            (
                D3D12_ROOT_PARAMETER_TYPE_CBV,
                &program.root_cbvs,
                &mut stage.root_cbvs,
            ),
            (
                D3D12_ROOT_PARAMETER_TYPE_SRV,
                &program.root_srvs,
                &mut stage.root_srvs,
            ),
            (
                D3D12_ROOT_PARAMETER_TYPE_UAV,
                &program.root_uavs,
                &mut stage.root_uavs,
            ),
        ];
        for (kind, registers, placed) in views {
            for &register in registers {
                placed.push((register, self.add(entry_for(kind, register), seen_by)));
            }
        }
        let samplers = program.static_samplers.iter().enumerate();
        self.samplers
            .extend(samplers.map(|(n, sampler)| static_sampler(sampler, n as u32, seen_by)));
        Some(stage)
    }

    /// The serialized root signature: input assembly allowed unless
    /// `compute`, both heaps indexed directly.
    pub(super) fn serialize(&self, compute: bool) -> Result<Vec<u8>> {
        // Every range first, so that the tables can point into them.
        let ranges: Vec<D3D12_DESCRIPTOR_RANGE1> = self
            .entries
            .iter()
            .filter_map(|&(entry, _)| match entry {
                Entry::OneView(view_kind, register) => Some(D3D12_DESCRIPTOR_RANGE1 {
                    RangeType: view_kind,
                    NumDescriptors: 1,
                    BaseShaderRegister: register.into(),
                    RegisterSpace: ROOT_CBV_SPACE,
                    OffsetInDescriptorsFromTableStart: 0,
                    Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                        | D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE,
                }),
                _ => None,
            })
            .collect();
        let mut tables = ranges.iter();
        let parameters: Vec<D3D12_ROOT_PARAMETER1> = self
            .entries
            .iter()
            .map(|&(entry, seen_by)| {
                let (kind, value) = match entry {
                    Entry::UserData(dwords) => (
                        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                        D3D12_ROOT_PARAMETER1_0 {
                            Constants: D3D12_ROOT_CONSTANTS {
                                Num32BitValues: dwords,
                                RegisterSpace: USER_DATA_SPACE,
                                ShaderRegister: 0,
                            },
                        },
                    ),
                    Entry::Root(kind, register) => (
                        kind,
                        D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                                RegisterSpace: ROOT_CBV_SPACE,
                                ShaderRegister: register.into(),
                            },
                        },
                    ),
                    Entry::OneView(..) => (
                        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                        D3D12_ROOT_PARAMETER1_0 {
                            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                pDescriptorRanges: tables.next().map_or(std::ptr::null(), |r| r),
                                NumDescriptorRanges: 1,
                            },
                        },
                    ),
                };
                D3D12_ROOT_PARAMETER1 {
                    ParameterType: kind,
                    Anonymous: value,
                    ShaderVisibility: seen_by,
                }
            })
            .collect();
        let assembler = match compute {
            true => D3D12_ROOT_SIGNATURE_FLAG_NONE,
            false => D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        };
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    pParameters: parameters.as_ptr(),
                    NumParameters: parameters.len() as u32,
                    pStaticSamplers: self.samplers.as_ptr(),
                    NumStaticSamplers: self.samplers.len() as u32,
                    Flags: assembler
                        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
                        | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
                },
            },
        };
        let mut serialized: Option<ID3DBlob> = None;
        let mut complaint: Option<ID3DBlob> = None;
        // SAFETY: the description points at the parameters, ranges and
        // samplers, all alive for the call.
        let result = unsafe {
            D3D12SerializeVersionedRootSignature(&desc, &mut serialized, Some(&mut complaint))
        };
        if let Err(error) = result {
            if let Some(text) = complaint.as_ref().map(blob_bytes) {
                let text = String::from_utf8_lossy(text);
                tracing::warn!("host root signature: not serialized: {text}");
            }
            return Err(error);
        }
        let serialized = serialized.ok_or_else(windows::core::Error::empty)?;
        Ok(blob_bytes(&serialized).to_vec())
    }

    /// The root signature on `device`, with its serialized bytes.
    pub(super) fn make(
        &self,
        device: &ID3D12Device,
        compute: bool,
    ) -> Result<(ID3D12RootSignature, Vec<u8>)> {
        let bytes = self.serialize(compute)?;
        Ok((shared(device, &bytes)?, bytes))
    }
}

/// The bytes of a blob, borrowed from it.
fn blob_bytes(blob: &ID3DBlob) -> &[u8] {
    // SAFETY: the blob's own buffer, alive as long as the blob.
    unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    }
}

/// Root signatures made so far: by the device's address, then by their
/// serialized bytes.
type Made = HashMap<usize, HashMap<Box<[u8]>, ID3D12RootSignature>>;

/// The root signature `device` makes of `serialized`, made once per device
/// and serialized form and shared from then on: many title pipelines
/// translate to the same few root signatures, which the host would
/// otherwise make again each time. A failure is not kept.
///
/// Root signatures are free-threaded and never change once made (as
/// `make`'s `Pending` relies on); the binding marks the interface
/// `Send + Sync`. Keying by the device's address is sound although nothing
/// here holds the device: each root signature kept under an address is a
/// child of that device, and a device child holds a reference on its
/// device (`ID3D12DeviceChild::GetDevice` hands it back). Nothing is ever
/// removed, so a device with an entry lives as long as the process and its
/// address cannot pass to another device. The host itself makes one device
/// for the run (`crate::host::host`); a second one is a test's.
pub(super) fn shared(device: &ID3D12Device, serialized: &[u8]) -> Result<ID3D12RootSignature> {
    static MADE: LazyLock<RwLock<Made>> = LazyLock::new(|| RwLock::new(HashMap::new()));
    let device_key = device.as_raw() as usize;
    let table = MADE.read().unwrap_or_else(PoisonError::into_inner);
    let known = table
        .get(&device_key)
        .and_then(|by_bytes| by_bytes.get(serialized))
        .cloned();
    drop(table);
    if let Some(root) = known {
        return Ok(root);
    }
    // Made without the lock held: the driver may take its time.
    // SAFETY: `serialized` is a whole serialized root signature.
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, serialized)? };
    let mut made = MADE.write().unwrap_or_else(PoisonError::into_inner);
    // Should another thread have made the same one meanwhile, the one kept
    // first is everyone's.
    let kept = made
        .entry(device_key)
        .or_default()
        .entry(Box::from(serialized))
        .or_insert(root);
    Ok(kept.clone())
}
