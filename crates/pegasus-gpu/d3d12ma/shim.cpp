// The layer's use of D3D12 Memory Allocator (D3D12MemAlloc.h, D3D12MemAlloc.cpp: AMD's, v3.3.0, as
// released; LICENSE.txt, NOTICES.txt), as C functions for `pegasus_gpu::texheap`.
//
// A texture is placed in a piece of a heap of one of three pools of the allocator's: by what the heap
// may hold (textures that are targets, and those that are not: as the lowest heap tier wants them),
// and the textures placed on 4 KiB apart from the others (below).
// The pools have a fixed heap size. That is what keeps the allocator's own budget rule out: in its
// default pools, and in a pool that sizes its heaps itself, an allocation made while the process is
// over the system's budget gets a heap of its own before the heaps there are looked at
// (`CalcAllocationParams`, `AllocateMemory`), so their free space is never taken again and every
// texture is a heap. A pool with a fixed heap size has no such path. Whether a pool may make a heap
// is the caller's word (`grow`).
//
// A small texture is placed on 4 KiB where the host allows it (`on_4k`): at the default alignment
// every texture takes a multiple of 64 KiB, and most streamed textures are smaller than that. The
// allocator asks for it only on its own `CreateResource` path, which would own the texture; here
// the caller's `AllocateMemory` is given the sizes the device answers. These textures have heaps of
// their own: tens of thousands of pieces of a few KiB, taken and given back among pieces of
// megabytes, leave free space in which no large texture fits, and a heap is then made for one with
// hundreds of megabytes free (a drive as a Series S: 12 heaps made so with 600 to 870 MB free).
//
// The piece is the texture's private data, so it goes back to the allocator when the host destroys
// the texture, whoever held it last.
#include "D3D12MemAlloc.h"
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <vector>

// {5C2E8E1B-93F4-4B0C-A6D1-3E7F0B2A9C44}
static const GUID PIECE = { 0x5c2e8e1b, 0x93f4, 0x4b0c, { 0xa6, 0xd1, 0x3e, 0x7f, 0x0b, 0x2a, 0x9c, 0x44 } };

struct HeapOccupancy {
    UINT32 live_count = 0;
    UINT8  pool_index = 0; // 0=non-rt, 1=rt, 2=small-4k, 3=dedicated
    UINT64 live_bytes = 0;
    UINT64 heap_bytes = 0;
};

struct HeapOccupancyEntry {
    UINT64 heap_id;
    UINT64 live_bytes;
    UINT64 capacity_bytes;
    UINT32 live_count;
    UINT32 pool_index;
};

struct Heaps {
    D3D12MA::Allocator* allocator = nullptr;
    // [0] textures that are no targets, [1] targets, [2] textures placed on 4 KiB (no targets).
    D3D12MA::Pool* pools[3] = { nullptr, nullptr, nullptr };
    UINT64 block = 0;
    std::mutex heaps_mutex;
    std::unordered_map<ID3D12Heap*, HeapOccupancy> heap_refs;
    // 0 = leave newly created heaps at WDDM default NORMAL; otherwise apply via SetResidencyPriority.
    std::atomic<UINT32> desired_priority{0};
};

// Ref-counted COM wrapper attached as texture private data so every live D3D12MA heap is
// tracked in `Heaps::heap_refs` for dynamic WDDM SetResidencyPriority updates and
// sparse-heap occupancy telemetry.
class TrackedPiece final : public IUnknown {
    std::atomic<ULONG> refs_{1};
    Heaps* owner_;
    D3D12MA::Allocation* piece_;
    ID3D12Heap* heap_;
    UINT64 bytes_;

public:
    TrackedPiece(Heaps* owner, D3D12MA::Allocation* piece, ID3D12Heap* heap, UINT64 bytes)
        : owner_(owner), piece_(piece), heap_(heap), bytes_(bytes) {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (riid == __uuidof(IUnknown)) {
            AddRef();
            *ppv = static_cast<IUnknown*>(this);
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }

    ULONG STDMETHODCALLTYPE AddRef() override {
        return refs_.fetch_add(1, std::memory_order_relaxed) + 1;
    }

    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG prev = refs_.fetch_sub(1, std::memory_order_acq_rel);
        if (prev == 1) {
            ID3D12Heap* heap_to_release = nullptr;
            if (heap_ && owner_) {
                std::lock_guard<std::mutex> lock(owner_->heaps_mutex);
                auto it = owner_->heap_refs.find(heap_);
                if (it != owner_->heap_refs.end()) {
                    if (it->second.live_count <= 1) {
                        heap_to_release = it->first;
                        owner_->heap_refs.erase(it);
                    } else {
                        --it->second.live_count;
                        it->second.live_bytes =
                            (it->second.live_bytes >= bytes_) ? (it->second.live_bytes - bytes_) : 0;
                    }
                }
            }
            if (heap_to_release) heap_to_release->Release();
            if (piece_) piece_->Release();
            delete this;
            return 0;
        }
        return prev - 1;
    }
};

static D3D12_HEAP_FLAGS holds(int target) {
    return target ? D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES : D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;
}

// The allocator and its pools of heaps of `block` bytes.
extern "C" HRESULT pegasus_d3d12ma_create(ID3D12Device* device, IDXGIAdapter* adapter, UINT64 block,
                                          UINT32 initial_priority, Heaps** heaps) {
    *heaps = nullptr;
    D3D12MA::ALLOCATOR_DESC desc = {};
    desc.pDevice = device;
    desc.pAdapter = adapter;
    // A heap is not zeroed at its making: a piece holds what the texture before it held anyway.
    desc.Flags = D3D12MA::ALLOCATOR_FLAG_DEFAULT_POOLS_NOT_ZEROED;
    Heaps* made = new Heaps();
    made->block = block;
    made->desired_priority.store(initial_priority, std::memory_order_relaxed);
    HRESULT hr = D3D12MA::CreateAllocator(&desc, &made->allocator);
    for (int i = 0; SUCCEEDED(hr) && i < 3; ++i) {
        D3D12MA::POOL_DESC pool = {};
        pool.HeapProperties.Type = D3D12_HEAP_TYPE_DEFAULT;
        pool.HeapFlags = holds(i == 1) | D3D12MA_RECOMMENDED_HEAP_FLAGS;
        pool.BlockSize = block;
        hr = made->allocator->CreatePool(&pool, &made->pools[i]);
    }
    if (FAILED(hr)) {
        for (D3D12MA::Pool* pool : made->pools)
            if (pool) pool->Release();
        if (made->allocator) made->allocator->Release();
        delete made;
        return hr;
    }
    *heaps = made;
    return S_OK;
}

// The most a texture takes at the default alignment for the small alignment to be asked for it.
// The host allows 4 KiB for a texture whose most detailed level is 64 KiB at most, and such a
// texture with all its levels takes under 128 KiB; the device says whether one asked is allowed.
static const UINT64 SMALL_MOST = 128 << 10;

// What `desc` takes placed on 4 KiB, where that is allowed and is less than `whole` (what it takes
// at the default alignment): `desc` then names that alignment, as the placed texture's description
// must. Not for a target (the host allows those only the default) nor a texture of several samples.
// A host that cannot place on 4 KiB answers with the default alignment, with a size made larger so
// that it can align the texture itself (vkd3d-proton, where the driver wants more), or with no
// size: each leaves `desc` as it was.
static bool on_4k(ID3D12Device* device, D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_ALLOCATION_INFO* whole) {
    if (whole->SizeInBytes > SMALL_MOST || desc->Alignment != 0 || desc->SampleDesc.Count != 1 ||
        desc->Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN || desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ||
        (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)))
        return false;
    desc->Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
    const D3D12_RESOURCE_ALLOCATION_INFO on = device->GetResourceAllocationInfo(0, 1, desc);
    if (on.SizeInBytes != UINT64_MAX && on.Alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT &&
        on.SizeInBytes < whole->SizeInBytes) {
        *whole = on;
        return true;
    }
    desc->Alignment = 0;
    return false;
}

// A texture of `desc` in `state`, placed in a piece of `info`'s size and alignment (what the device
// answered for `desc`) of a heap, of the pool of the textures on 4 KiB with `on_small`; `how` as
// `pegasus_d3d12ma_texture`'s, without the 4.
static HRESULT place(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* desc,
                     const D3D12_RESOURCE_ALLOCATION_INFO* info, bool on_small, D3D12_RESOURCE_STATES state, BOOL grow,
                     ID3D12Resource** texture, UINT32* how) {
    *texture = nullptr;
    *how = 0;
    const int target = (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
    D3D12MA::Allocation* piece = nullptr;
    HRESULT hr;
    if (info->SizeInBytes > heaps->block) {
        D3D12MA::ALLOCATION_DESC own = {};
        own.HeapType = D3D12_HEAP_TYPE_DEFAULT;
        own.ExtraHeapFlags = holds(target);
        own.Flags = D3D12MA::ALLOCATION_FLAG_COMMITTED;
        hr = heaps->allocator->AllocateMemory(&own, info, &piece);
        *how = 2;
    } else {
        D3D12MA::ALLOCATION_DESC in = {};
        in.CustomPool = heaps->pools[on_small ? 2 : target];
        in.Flags = grow ? D3D12MA::ALLOCATION_FLAG_NONE : D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE;
        hr = heaps->allocator->AllocateMemory(&in, info, &piece);
        if (FAILED(hr) && !grow) {
            in.Flags = D3D12MA::ALLOCATION_FLAG_NONE;
            hr = heaps->allocator->AllocateMemory(&in, info, &piece);
            *how = 1;
        }
    }
    if (FAILED(hr)) return hr;
    ID3D12Heap* heap = piece->GetHeap();
    const UINT64 piece_bytes = piece->GetSize();
    const UINT8 pool_idx = (info->SizeInBytes > heaps->block) ? 3u : (on_small ? 2u : static_cast<UINT8>(target));
    hr = device->CreatePlacedResource(heap, piece->GetOffset(), desc, state, nullptr, IID_PPV_ARGS(texture));
    if (SUCCEEDED(hr)) {
        bool newly_tracked = false;
        if (heap) {
            std::lock_guard<std::mutex> lock(heaps->heaps_mutex);
            HeapOccupancy& occ = heaps->heap_refs[heap];
            if (occ.live_count == 0) {
                heap->AddRef();
                newly_tracked = true;
                occ.pool_index = pool_idx;
                occ.heap_bytes = (pool_idx == 3u) ? piece_bytes : heaps->block;
            }
            ++occ.live_count;
            occ.live_bytes += piece_bytes;
        }
        TrackedPiece* tracked = new TrackedPiece(heaps, piece, heap, piece_bytes);
        hr = (*texture)->SetPrivateDataInterface(PIECE, tracked);
        // The texture holds `tracked` now; where it does not, this unwinds `heap_refs` and `piece`.
        tracked->Release();
        if (SUCCEEDED(hr) && newly_tracked && heap) {
            const UINT32 desired = heaps->desired_priority.load(std::memory_order_relaxed);
            if (desired != 0) {
                ID3D12Device1* dev1 = nullptr;
                if (SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&dev1))) && dev1) {
                    ID3D12Pageable* one = heap;
                    D3D12_RESIDENCY_PRIORITY prio = static_cast<D3D12_RESIDENCY_PRIORITY>(desired);
                    dev1->SetResidencyPriority(1, &one, &prio);
                    dev1->Release();
                }
            }
        }
    } else {
        piece->Release();
    }
    if (FAILED(hr) && *texture) {
        (*texture)->Release();
        *texture = nullptr;
    }
    return hr;
}

// A texture of `asked` in `state`, placed in a piece of a heap; `bytes` is the piece's size. With
// `grow` its pool may make a heap for it; without, it is placed in the heaps there are, and only
// where none has room is a heap made all the same (`how` 1: the texture is needed). A texture
// larger than a heap gets a heap of its own (`how` 2). `how` has 4 added for a texture placed on
// 4 KiB, and `saved` is what that took less than the default alignment would have. A texture the
// device said it places on 4 KiB and then does not is placed at the default alignment.
extern "C" HRESULT pegasus_d3d12ma_texture(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                                           D3D12_RESOURCE_STATES state, BOOL grow, ID3D12Resource** texture,
                                           UINT64* bytes, UINT32* how, UINT64* saved) {
    *texture = nullptr;
    *how = 0;
    *saved = 0;
    D3D12_RESOURCE_DESC desc = *asked;
    const D3D12_RESOURCE_ALLOCATION_INFO whole = device->GetResourceAllocationInfo(0, 1, &desc);
    if (whole.SizeInBytes == UINT64_MAX) return E_INVALIDARG;
    D3D12_RESOURCE_ALLOCATION_INFO info = whole;
    if (on_4k(device, &desc, &info)) {
        *bytes = info.SizeInBytes;
        if (SUCCEEDED(place(heaps, device, &desc, &info, true, state, grow, texture, how))) {
            *how += 4;
            *saved = whole.SizeInBytes - info.SizeInBytes;
            return S_OK;
        }
        desc.Alignment = 0;
    }
    *bytes = whole.SizeInBytes;
    return place(heaps, device, &desc, &whole, false, state, grow, texture, how);
}

// The bytes of the allocator's heaps of the card's own memory, and those of them in pieces taken (the
// allocator's own counts; no pass over its heaps).
extern "C" void pegasus_d3d12ma_bytes(Heaps* heaps, UINT64* all, UINT64* taken) {
    D3D12MA::Budget own = {};
    heaps->allocator->GetBudget(&own, nullptr);
    *all = own.Stats.BlockBytes;
    *taken = own.Stats.AllocationBytes;
}

// The pools' heaps: their count and bytes (a pass over them, for a line said now and then). What
// `pegasus_d3d12ma_bytes` counts beyond these bytes is in heaps of one texture.
extern "C" void pegasus_d3d12ma_blocks(Heaps* heaps, UINT64* count, UINT64* bytes) {
    *count = 0;
    *bytes = 0;
    for (D3D12MA::Pool* pool : heaps->pools) {
        D3D12MA::Statistics s = {};
        pool->GetStatistics(&s);
        *count += s.BlockCount;
        *bytes += s.BlockBytes;
    }
}

// Updates WDDM residency priority across all currently live D3D12MA texture heaps and sets the
// policy for future heaps (`elevate_priority`: e.g. D3D12_RESIDENCY_PRIORITY_HIGH, or 0 to
// restore WDDM NORMAL). Returns the number of live heaps updated.
extern "C" UINT32 pegasus_d3d12ma_set_priority(Heaps* heaps, ID3D12Device* device, UINT32 priority,
                                               UINT32 new_heap_priority) {
    if (!heaps || !device) return 0;
    heaps->desired_priority.store(new_heap_priority, std::memory_order_relaxed);
    std::vector<ID3D12Pageable*> snapshot;
    {
        std::lock_guard<std::mutex> lock(heaps->heaps_mutex);
        snapshot.reserve(heaps->heap_refs.size());
        for (const auto& kv : heaps->heap_refs) {
            if (kv.first && kv.second.live_count > 0) {
                kv.first->AddRef();
                snapshot.push_back(kv.first);
            }
        }
    }
    if (snapshot.empty()) return 0;
    UINT32 updated = 0;
    ID3D12Device1* dev1 = nullptr;
    if (SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&dev1))) && dev1) {
        std::vector<D3D12_RESIDENCY_PRIORITY> prios(
            snapshot.size(), static_cast<D3D12_RESIDENCY_PRIORITY>(priority));
        if (SUCCEEDED(dev1->SetResidencyPriority(
                static_cast<UINT>(snapshot.size()), snapshot.data(), prios.data()))) {
            updated = static_cast<UINT32>(snapshot.size());
        }
        dev1->Release();
    }
    for (ID3D12Pageable* p : snapshot) {
        p->Release();
    }
    return updated;
}

// Captures per-heap live occupancy across tracked D3D12MA texture heaps into `out_entries`
// (up to `max_entries`) for sparse-heap fragmentation telemetry and relocation planning.
extern "C" UINT32 pegasus_d3d12ma_heap_occupancy(Heaps* heaps, HeapOccupancyEntry* out_entries,
                                                 UINT32 max_entries) {
    if (!heaps || !out_entries || max_entries == 0) return 0;
    std::lock_guard<std::mutex> lock(heaps->heaps_mutex);
    UINT32 written = 0;
    for (const auto& kv : heaps->heap_refs) {
        if (written >= max_entries) break;
        if (!kv.first || kv.second.live_count == 0) continue;
        HeapOccupancyEntry& dst = out_entries[written++];
        dst.heap_id = static_cast<UINT64>(reinterpret_cast<uintptr_t>(kv.first));
        dst.live_bytes = kv.second.live_bytes;
        dst.capacity_bytes = kv.second.heap_bytes;
        dst.live_count = kv.second.live_count;
        dst.pool_index = static_cast<UINT32>(kv.second.pool_index);
    }
    return written;
}
