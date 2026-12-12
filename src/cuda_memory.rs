//! Conservative admission for optional packed MTP target blocks.
//!
//! This is an estimate, not a reservation. The driver or another process may
//! still allocate memory after the check. Never resume eagerly after a target
//! block has started mutating state and then failed.

use candle_core::cuda_backend::cudarc::driver::{sys, CudaContext, CudaStream};

pub(crate) const MIB: u64 = 1024 * 1024;
const RESERVE: u64 = 256 * MIB;
const RECHECK_STEPS: usize = 16;

#[derive(Clone, Copy)]
struct Headroom {
    bytes: u64,
    source: &'static str,
}

/// One extra recurrent checkpoint per linear-attention layer, plus local
/// recurrence temporaries, attention scratch and full-vocab output rows.
/// The reserve covers smaller projections, packed CUDA workspaces, allocator
/// fragmentation and transient contention; it is deliberately not reclaimed
/// from the CUDA pool's reserved-but-unused byte count.
pub(crate) fn packed_mtp_bytes(
    recurrent_bytes: u64,
    linear_layers: usize,
    kv_width: usize,
    query_heads: usize,
    positions: usize,
    rows: usize,
    vocab: usize,
) -> u64 {
    let (positions, rows) = (positions as u64, rows as u64);
    let recurrent = recurrent_bytes.saturating_mul((linear_layers as u64).saturating_add(4));
    let attention = positions.saturating_mul(
        (kv_width as u64)
            .saturating_mul(16)
            .saturating_add(rows.saturating_mul(query_heads as u64).saturating_mul(16)),
    );
    let logits = rows.saturating_mul(vocab as u64).saturating_mul(12);
    RESERVE
        .saturating_add(recurrent)
        .saturating_add(attention)
        .saturating_add(logits)
}

/// Additional headroom beyond ordinary packed verification. Already resident
/// graph pages are reflected in the driver's replay-time budget.
pub(crate) fn target_graph_extra(recurrent_total: u64, calibrated: bool, resident: bool) -> u64 {
    match (calibrated, resident) {
        (true, true) => (64 * MIB).saturating_add(recurrent_total),
        (true, false) => (256 * MIB).saturating_add(recurrent_total.saturating_mul(2)),
        (false, _) => (1024 * MIB).saturating_add(recurrent_total.saturating_mul(2)),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PackedMtpAdmission {
    Eager,
    Verification,
    Graph,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Decision {
    Admit,
    AdmitGraph,
    GraphDeferred,
    Low,
    Unknown,
}

#[derive(Default)]
pub(crate) struct PackedMtpGate {
    retry_at: usize,
    last: Option<Decision>,
    last_graph_budget: Option<u64>,
}

impl PackedMtpGate {
    pub(crate) fn admit(
        &mut self,
        pos: usize,
        needed: u64,
        graph_needed: Option<u64>,
        ctx: &CudaContext,
    ) -> PackedMtpAdmission {
        #[cfg(target_os = "windows")]
        {
            static BYPASS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *BYPASS.get_or_init(|| {
                let enabled = std::env::var_os("EXLLAMA_MTP_WDDM_PROTECTION")
                    .is_some_and(|value| value == "0");
                if enabled {
                    eprintln!("[mtp-memory] WDDM protection disabled: bypassing packed MTP VRAM admission; CUDA allocations may fail or page to system RAM");
                }
                enabled
            }) {
                return if graph_needed.is_some() {
                    PackedMtpAdmission::Graph
                } else {
                    PackedMtpAdmission::Verification
                };
            }
        }
        self.check(pos, needed, graph_needed, || headroom(ctx))
    }

    fn check(
        &mut self,
        pos: usize,
        needed: u64,
        graph_needed: Option<u64>,
        probe: impl FnOnce() -> Option<Headroom>,
    ) -> PackedMtpAdmission {
        use PackedMtpAdmission as A;
        if pos < self.retry_at {
            return A::Eager;
        }
        let room = probe();
        let decision = match room {
            None => Decision::Unknown,
            Some(room) if room.bytes < needed => Decision::Low,
            Some(room) => match graph_needed {
                Some(graph) if room.bytes >= graph => Decision::AdmitGraph,
                Some(_) => Decision::GraphDeferred,
                None => Decision::Admit,
            },
        };
        // Adaptive verification alternates four-row and narrower blocks.
        // Don't relog a normal admission whenever the graph is ineligible.
        let ordinary_after_graph = decision == Decision::Admit
            && matches!(
                self.last,
                Some(Decision::AdmitGraph | Decision::GraphDeferred)
            );
        let graph_budget_changed =
            decision == Decision::AdmitGraph && self.last_graph_budget != graph_needed;
        if !ordinary_after_graph && (self.last != Some(decision) || graph_budget_changed) {
            let needed_mib = needed.div_ceil(MIB);
            match (decision, room) {
                (Decision::Admit | Decision::AdmitGraph, Some(room)) => {
                    let required = if decision == Decision::AdmitGraph { graph_needed.unwrap().div_ceil(MIB) } else { needed_mib };
                    eprintln!("[mtp-memory] packed verification admitted: {} MiB available via {}, {required} MiB required", room.bytes / MIB, room.source);
                }
                (Decision::GraphDeferred, Some(room)) => eprintln!("[mtp-memory] packed verification admitted: {} MiB available via {}, {needed_mib} MiB required; target graph needs {} MiB, using ungraphed verification", room.bytes / MIB, room.source, graph_needed.unwrap().div_ceil(MIB)),
                (Decision::Low, Some(room)) => eprintln!(
                    "[mtp-memory] packed verification deferred: {} MiB available via {}, {needed_mib} MiB required; using eager decode",
                    room.bytes / MIB, room.source
                ),
                _ => eprintln!("[mtp-memory] packed verification deferred: VRAM budget unknown; using eager decode"),
            }
            self.last = Some(decision);
            self.last_graph_budget = graph_needed;
        }
        match decision {
            Decision::AdmitGraph => A::Graph,
            Decision::GraphDeferred | Decision::Admit => A::Verification,
            Decision::Low | Decision::Unknown => {
                self.retry_at = pos.saturating_add(RECHECK_STEPS);
                A::Eager
            }
        }
    }
}

/// Explicit diagnostic only. High-water marks are device/pool-wide, not a
/// reservation or a process-isolated measurement. Reset them only on request.
pub(crate) struct TargetMemoryProbe<'a> {
    stream: &'a CudaStream,
    pool: sys::CUmemoryPool,
    pos: usize,
    extent: usize,
}

impl<'a> TargetMemoryProbe<'a> {
    pub(crate) fn begin(stream: &'a CudaStream, pos: usize, extent: usize) -> Option<Self> {
        static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*PROFILE
            .get_or_init(|| std::env::var("EXLLAMA_MTP_GRAPH_MEMORY_PROFILE").as_deref() == Ok("1"))
        {
            return None;
        }
        stream.synchronize().ok()?;
        let dev = stream.context().cu_device();
        let mut pool = std::ptr::null_mut();
        let mut zero = 0u64;
        let raw = (&mut zero as *mut u64).cast();
        use sys::{CUgraphMem_attribute as G, CUmemPool_attribute as P, CUresult};
        unsafe {
            if sys::cuDeviceGetDefaultMemPool(&mut pool, dev) != CUresult::CUDA_SUCCESS
                || sys::cuDeviceSetGraphMemAttribute(dev, G::CU_GRAPH_MEM_ATTR_USED_MEM_HIGH, raw)
                    != CUresult::CUDA_SUCCESS
                || sys::cuDeviceSetGraphMemAttribute(
                    dev,
                    G::CU_GRAPH_MEM_ATTR_RESERVED_MEM_HIGH,
                    raw,
                ) != CUresult::CUDA_SUCCESS
                || sys::cuMemPoolSetAttribute(pool, P::CU_MEMPOOL_ATTR_USED_MEM_HIGH, raw)
                    != CUresult::CUDA_SUCCESS
                || sys::cuMemPoolSetAttribute(pool, P::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH, raw)
                    != CUresult::CUDA_SUCCESS
            {
                eprintln!("[mtp-graph-memory] CUDA allocator counters unavailable");
                return None;
            }
        }
        let probe = Self {
            stream,
            pool,
            pos,
            extent,
        };
        probe.sample("before");
        Some(probe)
    }

    pub(crate) fn sample(&self, phase: &str) {
        if let Err(e) = self.stream.synchronize() {
            eprintln!("[mtp-graph-memory] {phase} synchronize: {e:?}");
            return;
        }
        use sys::{CUgraphMem_attribute as G, CUmemPool_attribute as P, CUresult};
        let ctx = self.stream.context();
        let read = |f: &dyn Fn(*mut std::ffi::c_void) -> CUresult| {
            let mut value = 0u64;
            if f((&mut value as *mut u64).cast()) == CUresult::CUDA_SUCCESS {
                format!("{:.1}", value as f64 / MIB as f64)
            } else {
                "unknown".into()
            }
        };
        let graph = |attr| {
            read(&|out| unsafe { sys::cuDeviceGetGraphMemAttribute(ctx.cu_device(), attr, out) })
        };
        let pool = |attr| read(&|out| unsafe { sys::cuMemPoolGetAttribute(self.pool, attr, out) });
        let budget = headroom(ctx)
            .map(|h| format!("{} ({})", h.bytes / MIB, h.source))
            .unwrap_or_else(|| "unknown".into());
        eprintln!("[mtp-graph-memory] pos={} extent={} {phase} MiB: graph used={}/{} reserved={}/{} pool used={}/{} reserved={}/{} headroom={budget}", self.pos, self.extent,
            graph(G::CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT), graph(G::CU_GRAPH_MEM_ATTR_USED_MEM_HIGH),
            graph(G::CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT), graph(G::CU_GRAPH_MEM_ATTR_RESERVED_MEM_HIGH),
            pool(P::CU_MEMPOOL_ATTR_USED_MEM_CURRENT), pool(P::CU_MEMPOOL_ATTR_USED_MEM_HIGH),
            pool(P::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT), pool(P::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH));
    }
}

fn cuda_headroom(ctx: &CudaContext) -> Option<Headroom> {
    let (free, total) = ctx.mem_get_info().ok()?;
    (total != 0 && free <= total).then_some(Headroom {
        bytes: free as u64,
        source: "CUDA",
    })
}

#[cfg(not(target_os = "windows"))]
fn headroom(ctx: &CudaContext) -> Option<Headroom> {
    cuda_headroom(ctx)
}

#[cfg(target_os = "windows")]
fn headroom(ctx: &CudaContext) -> Option<Headroom> {
    // CUDA free memory was zero under WDDM with nonzero physical free memory.
    // Require the per-process local-memory grant for the exact adapter. A
    // positive CUDA reading can further cap it, but is not a WDDM substitute.
    let wddm = wddm::headroom(ctx)?;
    // Distinguish the observed valid zero from a failed driver query.
    let cuda = cuda_headroom(ctx)?;
    Some(if cuda.bytes > 0 && cuda.bytes < wddm.bytes {
        cuda
    } else {
        wddm
    })
}

#[cfg(target_os = "windows")]
mod wddm {
    use super::{CudaContext, Headroom};
    use candle_core::cuda_backend::cudarc::driver::sys::{cuDeviceGetLuid, CUresult};
    use std::{cell::RefCell, ffi::c_void, ptr::NonNull};

    #[repr(C)]
    struct Guid(u32, u16, u16, [u8; 8]);
    const FACTORY4: Guid = Guid(
        0x1bc6ea02,
        0xef36,
        0x464f,
        [0xbf, 0x0c, 0x21, 0xca, 0x39, 0xe5, 0x16, 0x8a],
    );
    const ADAPTER3: Guid = Guid(
        0x645967a4,
        0x1392,
        0x4310,
        [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
    );

    #[repr(C)]
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Luid {
        low: u32,
        high: i32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct VideoMemoryInfo {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }

    // Windows SDK dxgi1_4.h COM ABI, including inherited method slots.
    #[repr(C)]
    struct UnknownVtable {
        unused: [*const c_void; 2],
        release: unsafe extern "system" fn(*mut c_void) -> u32,
    }
    #[repr(C)]
    struct Factory4Vtable {
        unused: [*const c_void; 26],
        enum_adapter_by_luid:
            unsafe extern "system" fn(*mut c_void, Luid, *const Guid, *mut *mut c_void) -> i32,
    }
    #[repr(C)]
    struct Adapter3Vtable {
        unused: [*const c_void; 14],
        query_video_memory_info:
            unsafe extern "system" fn(*mut c_void, u32, i32, *mut VideoMemoryInfo) -> i32,
    }

    #[link(name = "dxgi")]
    extern "system" {
        fn CreateDXGIFactory1(iid: *const Guid, object: *mut *mut c_void) -> i32;
    }

    // Owns one COM reference. Pointers stay on this OS thread, never in the
    // Send GPU runner. Release is the common IUnknown method for both IIDs.
    struct ComPtr(NonNull<c_void>);

    impl ComPtr {
        /// The IID used to create `self` must have a vtable with this prefix.
        unsafe fn vtable<T>(&self) -> &T {
            unsafe { &**self.0.as_ptr().cast::<*const T>() }
        }
    }

    impl Drop for ComPtr {
        fn drop(&mut self) {
            // SAFETY: this is a live COM object with an owned reference.
            unsafe { (self.vtable::<UnknownVtable>().release)(self.0.as_ptr()) };
        }
    }

    fn adapter(luid: Luid) -> Option<ComPtr> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: the specified GUIDs select exactly the interfaces whose
        // vtables we use. `raw` is a valid COM out pointer for both calls.
        unsafe {
            (CreateDXGIFactory1(&FACTORY4, &mut raw) >= 0).then_some(())?;
            let factory = ComPtr(NonNull::new(raw)?);
            raw = std::ptr::null_mut();
            let find = factory.vtable::<Factory4Vtable>().enum_adapter_by_luid;
            (find(factory.0.as_ptr(), luid, &ADAPTER3, &mut raw) >= 0).then_some(())?;
            NonNull::new(raw).map(ComPtr)
        }
    }

    thread_local! {
        static ADAPTER: RefCell<Option<(Luid, ComPtr)>> = const { RefCell::new(None) };
    }

    pub(super) fn headroom(ctx: &CudaContext) -> Option<Headroom> {
        let mut luid = Luid { low: 0, high: 0 };
        let mut mask = 0u32;
        // SAFETY: LUID's C representation is the eight writable bytes
        // required by the CUDA driver. Identify CUDA's adapter, not DXGI 0.
        let status =
            unsafe { cuDeviceGetLuid((&mut luid as *mut Luid).cast(), &mut mask, ctx.cu_device()) };
        if status != CUresult::CUDA_SUCCESS || !mask.is_power_of_two() {
            return None;
        }
        ADAPTER
            .try_with(|cached| {
                let mut cached = cached.try_borrow_mut().ok()?;
                if cached.as_ref().is_none_or(|(id, _)| *id != luid) {
                    *cached = adapter(luid).map(|a| (luid, a));
                }
                let (_, adapter) = cached.as_ref()?;
                let mut info = VideoMemoryInfo::default();
                // SAFETY: adapter owns IDXGIAdapter3. The node selection comes
                // from CUDA, 0 selects the local segment, and info is writable.
                let status = unsafe {
                    (adapter.vtable::<Adapter3Vtable>().query_video_memory_info)(
                        adapter.0.as_ptr(),
                        mask.trailing_zeros(),
                        0,
                        &mut info,
                    )
                };
                if status < 0 {
                    *cached = None;
                    return None;
                }
                // We call after loading CUDA weights, so zero reported usage
                // is not evidence that CUDA allocations fit in the WDDM budget.
                (info.budget > 0 && info.current_usage > 0).then_some(Headroom {
                    bytes: info.budget.saturating_sub(info.current_usage),
                    source: "WDDM local budget",
                })
            })
            .ok()
            .flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_mtp_vram_gate_fails_closed_and_rechecks_after_cooldown() {
        let mut gate = PackedMtpGate::default();
        let room = |bytes| {
            Some(Headroom {
                bytes,
                source: "test",
            })
        };
        use PackedMtpAdmission as A;
        assert_eq!(gate.check(20, 32, None, || None), A::Eager);
        assert_eq!(
            gate.check(35, 32, None, || panic!("cooldown must not query")),
            A::Eager
        );
        assert_eq!(gate.check(36, 32, Some(64), || room(31)), A::Eager);
        assert_eq!(gate.check(52, 32, Some(64), || room(32)), A::Verification);
        assert_eq!(gate.check(53, 32, Some(64), || room(64)), A::Graph);
        // Graph budget can disappear during drafting without losing the batch.
        assert_eq!(gate.check(53, 32, Some(64), || room(63)), A::Verification);
        assert_eq!(gate.check(54, 32, None, || room(32)), A::Verification);
        // Never cache permission to allocate.
        assert_eq!(gate.check(55, 32, Some(64), || room(0)), A::Eager);
    }

    #[test]
    fn target_graph_reserve_distinguishes_capture_and_resident_replay() {
        let recurrent = 48 * MIB;
        assert_eq!(target_graph_extra(recurrent, true, false), 352 * MIB);
        assert_eq!(target_graph_extra(recurrent, true, true), 112 * MIB);
        assert_eq!(target_graph_extra(recurrent, false, false), 1120 * MIB);
        assert_eq!(target_graph_extra(recurrent, false, true), 1120 * MIB);
        assert_eq!(target_graph_extra(u64::MAX, false, true), u64::MAX);
    }

    #[test]
    fn packed_mtp_estimate_accounts_for_context_rows_and_state() {
        let small = packed_mtp_bytes(MIB, 32, 1024, 24, 512, 2, 248320);
        let long = packed_mtp_bytes(MIB, 32, 1024, 24, 1024, 2, 248320);
        let wide = packed_mtp_bytes(MIB, 32, 1024, 24, 1024, 4, 248320);
        let larger = packed_mtp_bytes(2 * MIB, 48, 1024, 24, 1024, 4, 248320);
        assert!(small > RESERVE && small < long && long < wide && wide < larger);
        assert_eq!(
            packed_mtp_bytes(
                u64::MAX,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                usize::MAX,
                usize::MAX
            ),
            u64::MAX
        );
    }
}
