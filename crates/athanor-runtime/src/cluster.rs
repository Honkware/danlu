use std::collections::{HashMap, VecDeque};
#[cfg(unix)]
use std::ffi::CString;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ClusterError {
    #[error("invalid cluster configuration: {0}")]
    InvalidConfig(String),
    #[error("rank {rank} out of bounds for world_size {world_size}")]
    RankOutOfBounds { rank: usize, world_size: usize },
    #[error("collective shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("collective transport error: {0}")]
    Transport(String),
    #[error("cluster io error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollectiveBackendKind {
    Loopback,
    TcpRing,
    JacclTb5Rdma,
    LibIbverbsRdma,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClusterFabricCapabilities {
    pub jaccl_available: bool,
    pub ibverbs_available: bool,
    pub ibverbs_device_count: usize,
    pub preferred_backend: CollectiveBackendKind,
    pub link_bandwidth_gbps_est: f64,
}

#[cfg(unix)]
unsafe fn probe_dlopen_symbol(lib_candidates: &[&str], symbol: &str) -> bool {
    let Ok(c_sym) = CString::new(symbol) else {
        return false;
    };
    for &path in lib_candidates {
        let Ok(c_path) = CString::new(path) else {
            continue;
        };
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        if !handle.is_null() {
            let sym = unsafe { libc::dlsym(handle, c_sym.as_ptr()) };
            let ok = !sym.is_null();
            let _rc = unsafe { libc::dlclose(handle) };
            if ok {
                return true;
            }
        }
    }
    false
}

#[cfg(not(unix))]
unsafe fn probe_dlopen_symbol(_lib_candidates: &[&str], _symbol: &str) -> bool {
    false
}

#[cfg(target_os = "linux")]
fn count_infiniband_sysfs_devices() -> usize {
    let Ok(entries) = std::fs::read_dir("/sys/class/infiniband") else {
        return 0;
    };
    entries.flatten().count()
}

#[cfg(not(target_os = "linux"))]
fn count_infiniband_sysfs_devices() -> usize {
    0
}

#[cfg(target_os = "macos")]
unsafe fn probe_ibv_device_count_via_dlopen() -> usize {
    0
}

#[cfg(not(target_os = "macos"))]
unsafe fn probe_ibv_device_count_via_dlopen() -> usize {
    #[cfg(unix)]
    {
        use core::ffi::{c_char, c_void};
        type FnIbvGetDeviceList = unsafe extern "C" fn(*mut core::ffi::c_int) -> *mut *mut c_void;
        type FnIbvFreeDeviceList = unsafe extern "C" fn(*mut *mut c_void);
        for path in ["libibverbs.so.1", "libibverbs.so"] {
            let Ok(c_path) = CString::new(path) else {
                continue;
            };
            let handle =
                unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
            if handle.is_null() {
                continue;
            }
            let get_ptr = unsafe {
                libc::dlsym(handle, b"ibv_get_device_list\0".as_ptr().cast::<c_char>())
            };
            let free_ptr = unsafe {
                libc::dlsym(handle, b"ibv_free_device_list\0".as_ptr().cast::<c_char>())
            };
            let mut count = 0usize;
            if !get_ptr.is_null() {
                let get_fn: FnIbvGetDeviceList =
                    unsafe { core::mem::transmute_copy(&get_ptr) };
                let mut n: core::ffi::c_int = 0;
                let list = unsafe { get_fn(&mut n) };
                if !list.is_null() && n > 0 {
                    count = n as usize;
                }
                if !list.is_null() && !free_ptr.is_null() {
                    let free_fn: FnIbvFreeDeviceList =
                        unsafe { core::mem::transmute_copy(&free_ptr) };
                    unsafe { free_fn(list) };
                }
            }
            let _rc = unsafe { libc::dlclose(handle) };
            return count;
        }
        0
    }
    #[cfg(not(unix))]
    {
        0
    }
}

pub fn probe_cluster_fabric() -> ClusterFabricCapabilities {
    #[cfg(target_os = "macos")]
    let jaccl_available = unsafe {
        probe_dlopen_symbol(
            &[
                "libjaccl.dylib",
                "/usr/local/lib/libjaccl.dylib",
                "/opt/homebrew/lib/libjaccl.dylib",
            ],
            "jaccl_init",
        )
    };
    #[cfg(not(target_os = "macos"))]
    let jaccl_available = false;

    let ibverbs_lib = unsafe {
        probe_dlopen_symbol(
            &["libibverbs.so.1", "libibverbs.so"],
            "ibv_get_device_list",
        )
    };
    let ibverbs_sysfs = count_infiniband_sysfs_devices();
    let ibverbs_dlopen_count = if ibverbs_lib {
        unsafe { probe_ibv_device_count_via_dlopen() }
    } else {
        0
    };
    let ibverbs_device_count = ibverbs_sysfs.max(ibverbs_dlopen_count);
    let ibverbs_available = ibverbs_lib && ibverbs_device_count > 0;

    let (preferred_backend, link_bandwidth_gbps_est) = if jaccl_available {
        (CollectiveBackendKind::JacclTb5Rdma, 120.0)
    } else if ibverbs_available {
        (CollectiveBackendKind::LibIbverbsRdma, 200.0)
    } else {
        (CollectiveBackendKind::TcpRing, 10.0)
    };

    ClusterFabricCapabilities {
        jaccl_available,
        ibverbs_available,
        ibverbs_device_count,
        preferred_backend,
        link_bandwidth_gbps_est,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClusterTopology {
    pub nodes: usize,
    pub gpus_per_node: usize,
    pub link_kind: CollectiveBackendKind,
    pub interconnect_bw_gbps: f64,
    pub interconnect_latency_us: f64,
    pub vram_per_device_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParallelismStrategy {
    TensorParallel { tp_size: usize },
    PipelineParallel { pp_size: usize },
    Hybrid { tp_size: usize, pp_size: usize },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParallelismPlan {
    pub strategy: ParallelismStrategy,
    pub tp_size: usize,
    pub pp_size: usize,
    pub estimated_allreduce_us_per_layer: f64,
    pub fits_single_node: bool,
    pub rationale: String,
}

pub fn plan_tp_vs_pp(
    topo: &ClusterTopology,
    model_bytes: u64,
    hidden_size: u32,
    num_layers: u32,
    num_heads: u32,
) -> Result<ParallelismPlan, ClusterError> {
    if topo.nodes == 0 || topo.gpus_per_node == 0 || topo.vram_per_device_bytes == 0 {
        return Err(ClusterError::InvalidConfig(
            "cluster topology nodes, gpus_per_node, and vram_per_device_bytes must be > 0".into(),
        ));
    }
    if hidden_size == 0 || num_layers == 0 || num_heads == 0 {
        return Err(ClusterError::InvalidConfig(
            "model hidden_size, num_layers, and num_heads must be > 0".into(),
        ));
    }
    let total_devices = topo.nodes * topo.gpus_per_node;
    let total_cluster_vram = total_devices as u64 * topo.vram_per_device_bytes;
    if model_bytes > total_cluster_vram {
        return Err(ClusterError::InvalidConfig(format!(
            "model_bytes ({model_bytes}) exceeds total cluster VRAM ({total_cluster_vram})"
        )));
    }
    let fits_single_node = model_bytes <= topo.gpus_per_node as u64 * topo.vram_per_device_bytes;

    let min_devices = (model_bytes.div_ceil(topo.vram_per_device_bytes) as usize)
        .max(1)
        .min(total_devices);

    if total_devices == 1 || min_devices == 1 && topo.interconnect_bw_gbps < 40.0 {
        return Ok(ParallelismPlan {
            strategy: ParallelismStrategy::TensorParallel { tp_size: 1 },
            tp_size: 1,
            pp_size: 1,
            estimated_allreduce_us_per_layer: 0.0,
            fits_single_node,
            rationale: "single-device fit without cross-link collective overhead".into(),
        });
    }

    let bw_bytes_per_us = (topo.interconnect_bw_gbps * 1e9 / 8.0) / 1e6;
    let est_allreduce_us = |tp: usize| -> f64 {
        if tp <= 1 {
            return 0.0;
        }
        // Two BF16 ring all-reduces per transformer layer (attention + FFN).
        let msg_bytes = (hidden_size as f64) * 2.0;
        let ring_xfer = 2.0 * ((tp - 1) as f64 / tp as f64) * msg_bytes;
        2.0 * (topo.interconnect_latency_us * 2.0 + ring_xfer / bw_bytes_per_us.max(1e-6))
    };

    let high_bw_rdma = matches!(
        topo.link_kind,
        CollectiveBackendKind::JacclTb5Rdma
            | CollectiveBackendKind::LibIbverbsRdma
            | CollectiveBackendKind::Loopback
    ) && topo.interconnect_bw_gbps >= 80.0;

    if !high_bw_rdma && topo.interconnect_bw_gbps < 40.0 {
        let pp_size = min_devices.max(2).min(total_devices);
        return Ok(ParallelismPlan {
            strategy: ParallelismStrategy::PipelineParallel { pp_size },
            tp_size: 1,
            pp_size,
            estimated_allreduce_us_per_layer: 0.0,
            fits_single_node,
            rationale: format!(
                "low link bandwidth ({:.1} Gbps): prefer PP={pp_size} over per-layer TP all-reduce",
                topo.interconnect_bw_gbps
            ),
        });
    }

    // Prefer TP up to gpus_per_node (or all devices on high-BW RDMA) where head_count is divisible.
    let max_tp = if high_bw_rdma {
        total_devices
    } else {
        topo.gpus_per_node
    };
    let mut best_tp = 1usize;
    for tp in (2..=max_tp).rev() {
        if (num_heads as usize).is_multiple_of(tp) && total_devices.is_multiple_of(tp) {
            best_tp = tp;
            break;
        }
    }

    let pp_size = min_devices.div_ceil(best_tp).max(1);
    let strategy = if pp_size == 1 {
        ParallelismStrategy::TensorParallel { tp_size: best_tp }
    } else if best_tp == 1 {
        ParallelismStrategy::PipelineParallel { pp_size }
    } else {
        ParallelismStrategy::Hybrid {
            tp_size: best_tp,
            pp_size,
        }
    };
    let ar_us = est_allreduce_us(best_tp);
    Ok(ParallelismPlan {
        strategy,
        tp_size: best_tp,
        pp_size,
        estimated_allreduce_us_per_layer: ar_us,
        fits_single_node,
        rationale: format!(
            "selected TP={best_tp} PP={pp_size} across {} layers (~{ar_us:.1} us/layer all-reduce)",
            num_layers
        ),
    })
}

pub trait CollectiveFabric: Send + Sync {
    fn world_size(&self) -> usize;
    fn rank(&self) -> usize;
    fn backend_kind(&self) -> CollectiveBackendKind;
    fn all_reduce_sum_f32(&self, buf: &mut [f32]) -> Result<(), ClusterError>;
    fn broadcast_bytes(&self, root_rank: usize, buf: &mut [u8]) -> Result<(), ClusterError>;
    fn send_f32(&self, dst_rank: usize, tag: u32, data: &[f32]) -> Result<(), ClusterError>;
    fn recv_f32(&self, src_rank: usize, tag: u32, dst: &mut [f32]) -> Result<(), ClusterError>;
}

// --- In-process Multi-Rank Loopback Collective ---

struct LoopbackState {
    epoch: u64,
    arrived: usize,
    f32_slots: Vec<Vec<f32>>,
    reduced_f32: Vec<f32>,
    bcast_buf: Vec<u8>,
    bcast_len: Option<usize>,
    p2p_mailboxes: HashMap<(usize, usize, u32), VecDeque<Vec<f32>>>,
}

struct LoopbackBus {
    world_size: usize,
    state: Mutex<LoopbackState>,
    cv: Condvar,
}

#[derive(Clone)]
pub struct LocalLoopbackCollective {
    rank: usize,
    bus: Arc<LoopbackBus>,
}

impl LocalLoopbackCollective {
    pub fn single() -> Result<Self, ClusterError> {
        let mut group = Self::create_group(1)?;
        Ok(group.remove(0))
    }

    pub fn create_group(world_size: usize) -> Result<Vec<Self>, ClusterError> {
        if world_size == 0 {
            return Err(ClusterError::InvalidConfig(
                "LocalLoopbackCollective requires world_size >= 1".into(),
            ));
        }
        let bus = Arc::new(LoopbackBus {
            world_size,
            state: Mutex::new(LoopbackState {
                epoch: 0,
                arrived: 0,
                f32_slots: vec![Vec::new(); world_size],
                reduced_f32: Vec::new(),
                bcast_buf: Vec::new(),
                bcast_len: None,
                p2p_mailboxes: HashMap::new(),
            }),
            cv: Condvar::new(),
        });
        Ok((0..world_size)
            .map(|rank| Self {
                rank,
                bus: Arc::clone(&bus),
            })
            .collect())
    }
}

impl CollectiveFabric for LocalLoopbackCollective {
    fn world_size(&self) -> usize {
        self.bus.world_size
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn backend_kind(&self) -> CollectiveBackendKind {
        CollectiveBackendKind::Loopback
    }

    fn all_reduce_sum_f32(&self, buf: &mut [f32]) -> Result<(), ClusterError> {
        if self.bus.world_size == 1 || buf.is_empty() {
            return Ok(());
        }
        let mut guard = self
            .bus
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let my_epoch = guard.epoch;
        guard.f32_slots[self.rank] = buf.to_vec();
        guard.arrived += 1;

        if guard.arrived == self.bus.world_size {
            let expected_len = guard.f32_slots[0].len();
            for slot in &guard.f32_slots {
                if slot.len() != expected_len {
                    return Err(ClusterError::ShapeMismatch(format!(
                        "all_reduce_sum_f32 length mismatch: {} vs {expected_len}",
                        slot.len()
                    )));
                }
            }
            let mut acc = vec![0.0f32; expected_len];
            for slot in &guard.f32_slots {
                for (dst, &src) in acc.iter_mut().zip(slot.iter()) {
                    *dst += src;
                }
            }
            guard.reduced_f32 = acc;
            guard.arrived = 0;
            guard.epoch += 1;
            self.bus.cv.notify_all();
        } else {
            while guard.epoch == my_epoch {
                guard = self
                    .bus
                    .cv
                    .wait(guard)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }
        if guard.reduced_f32.len() != buf.len() {
            return Err(ClusterError::ShapeMismatch(format!(
                "all_reduce_sum_f32 output length {} != {}",
                guard.reduced_f32.len(),
                buf.len()
            )));
        }
        buf.copy_from_slice(&guard.reduced_f32);
        Ok(())
    }

    fn broadcast_bytes(&self, root_rank: usize, buf: &mut [u8]) -> Result<(), ClusterError> {
        if root_rank >= self.bus.world_size {
            return Err(ClusterError::RankOutOfBounds {
                rank: root_rank,
                world_size: self.bus.world_size,
            });
        }
        if self.bus.world_size == 1 {
            return Ok(());
        }
        let mut guard = self
            .bus
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let my_epoch = guard.epoch;
        if self.rank == root_rank {
            guard.bcast_buf = buf.to_vec();
            guard.bcast_len = Some(buf.len());
        }
        guard.arrived += 1;
        if guard.arrived == self.bus.world_size {
            guard.arrived = 0;
            guard.epoch += 1;
            self.bus.cv.notify_all();
        } else {
            while guard.epoch == my_epoch {
                guard = self
                    .bus
                    .cv
                    .wait(guard)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }
        let Some(len) = guard.bcast_len else {
            return Err(ClusterError::Transport(
                "broadcast missing root payload".into(),
            ));
        };
        if len != buf.len() {
            return Err(ClusterError::ShapeMismatch(format!(
                "broadcast_bytes length mismatch: root={len}, rank {}={}",
                self.rank,
                buf.len()
            )));
        }
        if self.rank != root_rank {
            buf.copy_from_slice(&guard.bcast_buf);
        }
        Ok(())
    }

    fn send_f32(&self, dst_rank: usize, tag: u32, data: &[f32]) -> Result<(), ClusterError> {
        if dst_rank >= self.bus.world_size {
            return Err(ClusterError::RankOutOfBounds {
                rank: dst_rank,
                world_size: self.bus.world_size,
            });
        }
        let mut guard = self
            .bus
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .p2p_mailboxes
            .entry((self.rank, dst_rank, tag))
            .or_default()
            .push_back(data.to_vec());
        self.bus.cv.notify_all();
        Ok(())
    }

    fn recv_f32(&self, src_rank: usize, tag: u32, dst: &mut [f32]) -> Result<(), ClusterError> {
        if src_rank >= self.bus.world_size {
            return Err(ClusterError::RankOutOfBounds {
                rank: src_rank,
                world_size: self.bus.world_size,
            });
        }
        let mut guard = self
            .bus
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if let Some(q) = guard.p2p_mailboxes.get_mut(&(src_rank, self.rank, tag))
                && let Some(msg) = q.pop_front()
            {
                if msg.len() != dst.len() {
                    return Err(ClusterError::ShapeMismatch(format!(
                        "recv_f32 length mismatch: got {}, expected {}",
                        msg.len(),
                        dst.len()
                    )));
                }
                dst.copy_from_slice(&msg);
                return Ok(());
            }
            guard = self
                .bus
                .cv
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }
}

// --- Pure-Rust std::net Ring Collective ---

pub struct TcpRingCollective {
    rank: usize,
    world_size: usize,
    next_stream: Mutex<Option<TcpStream>>,
    prev_stream: Mutex<Option<TcpStream>>,
}

impl TcpRingCollective {
    pub fn connect(rank: usize, addrs: &[SocketAddr]) -> Result<Self, ClusterError> {
        Self::connect_with_timeout(rank, addrs, Duration::from_secs(10))
    }

    pub fn connect_with_timeout(
        rank: usize,
        addrs: &[SocketAddr],
        timeout: Duration,
    ) -> Result<Self, ClusterError> {
        let world_size = addrs.len();
        if world_size == 0 || rank >= world_size {
            return Err(ClusterError::RankOutOfBounds { rank, world_size });
        }
        if world_size == 1 {
            return Ok(Self {
                rank,
                world_size,
                next_stream: Mutex::new(None),
                prev_stream: Mutex::new(None),
            });
        }
        let listener = TcpListener::bind(addrs[rank])?;
        Self::connect_with_listener(rank, listener, addrs, timeout)
    }

    pub fn connect_with_listener(
        rank: usize,
        listener: TcpListener,
        addrs: &[SocketAddr],
        timeout: Duration,
    ) -> Result<Self, ClusterError> {
        let world_size = addrs.len();
        if world_size == 0 || rank >= world_size {
            return Err(ClusterError::RankOutOfBounds { rank, world_size });
        }
        if world_size == 1 {
            return Ok(Self {
                rank,
                world_size,
                next_stream: Mutex::new(None),
                prev_stream: Mutex::new(None),
            });
        }
        let next_addr = addrs[(rank + 1) % world_size];
        let deadline = Instant::now() + timeout;
        let (send_res, recv_res) = std::thread::scope(|s| {
            let h_conn = s.spawn(move || -> Result<TcpStream, ClusterError> {
                loop {
                    match TcpStream::connect_timeout(&next_addr, Duration::from_millis(250)) {
                        Ok(stream) => {
                            stream.set_nodelay(true)?;
                            return Ok(stream);
                        }
                        Err(e) => {
                            if Instant::now() >= deadline {
                                return Err(ClusterError::Io(e));
                            }
                            std::thread::sleep(Duration::from_millis(10));
                        }
                    }
                }
            });
            let h_acc = s.spawn(move || -> Result<TcpStream, ClusterError> {
                let (stream, _) = listener.accept()?;
                stream.set_nodelay(true)?;
                Ok(stream)
            });
            let sr = h_conn
                .join()
                .map_err(|_| ClusterError::Transport("TCP ring connect thread panicked".into()))?;
            let rr = h_acc
                .join()
                .map_err(|_| ClusterError::Transport("TCP ring accept thread panicked".into()))?;
            Ok::<_, ClusterError>((sr, rr))
        })?;

        Ok(Self {
            rank,
            world_size,
            next_stream: Mutex::new(Some(send_res?)),
            prev_stream: Mutex::new(Some(recv_res?)),
        })
    }

    fn write_frame(stream: &mut TcpStream, tag: u32, payload: &[u8]) -> Result<(), ClusterError> {
        let mut hdr = [0u8; 12];
        hdr[..4].copy_from_slice(&tag.to_le_bytes());
        hdr[4..12].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        stream.write_all(&hdr)?;
        if !payload.is_empty() {
            stream.write_all(payload)?;
        }
        Ok(())
    }

    fn read_frame(stream: &mut TcpStream, expected_tag: u32) -> Result<Vec<u8>, ClusterError> {
        let mut hdr = [0u8; 12];
        stream.read_exact(&mut hdr)?;
        let tag = u32::from_le_bytes(hdr[..4].try_into().unwrap());
        if tag != expected_tag {
            return Err(ClusterError::Transport(format!(
                "TCP ring tag mismatch: expected {expected_tag}, got {tag}"
            )));
        }
        let len = u64::from_le_bytes(hdr[4..12].try_into().unwrap()) as usize;
        let mut buf = vec![0u8; len];
        if len > 0 {
            stream.read_exact(&mut buf)?;
        }
        Ok(buf)
    }

    fn exchange_bytes(
        &self,
        tag: u32,
        send_bytes: &[u8],
    ) -> Result<Vec<u8>, ClusterError> {
        let mut next_guard = self
            .next_stream
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut prev_guard = self
            .prev_stream
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let next = next_guard
            .as_mut()
            .ok_or_else(|| ClusterError::Transport("missing next TCP ring stream".into()))?;
        let prev = prev_guard
            .as_mut()
            .ok_or_else(|| ClusterError::Transport("missing prev TCP ring stream".into()))?;

        std::thread::scope(|s| {
            let h_send = s.spawn(move || Self::write_frame(next, tag, send_bytes));
            let h_recv = s.spawn(move || Self::read_frame(prev, tag));
            h_send
                .join()
                .map_err(|_| ClusterError::Transport("ring send panicked".into()))??;
            let recv_buf = h_recv
                .join()
                .map_err(|_| ClusterError::Transport("ring recv panicked".into()))??;
            Ok(recv_buf)
        })
    }
}

impl CollectiveFabric for TcpRingCollective {
    fn world_size(&self) -> usize {
        self.world_size
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn backend_kind(&self) -> CollectiveBackendKind {
        CollectiveBackendKind::TcpRing
    }

    fn all_reduce_sum_f32(&self, buf: &mut [f32]) -> Result<(), ClusterError> {
        if self.world_size == 1 || buf.is_empty() {
            return Ok(());
        }
        let w = self.world_size;
        let n = buf.len();

        if n < w {
            // Tiny buffer fallback: pass full vector around the ring for W - 1 steps.
            let mut acc = buf.to_vec();
            let mut cur_send: Vec<u8> = buf.iter().flat_map(|v| v.to_le_bytes()).collect();
            for step in 0..(w - 1) {
                let recvd = self.exchange_bytes(0x4152_0000 + step as u32, &cur_send)?;
                if recvd.len() != n * 4 {
                    return Err(ClusterError::ShapeMismatch(format!(
                        "ring allreduce tiny recv len {} != {}",
                        recvd.len(),
                        n * 4
                    )));
                }
                for (dst, chunk) in acc.iter_mut().zip(recvd.chunks_exact(4)) {
                    *dst += f32::from_le_bytes(chunk.try_into().unwrap());
                }
                cur_send = recvd;
            }
            buf.copy_from_slice(&acc);
            return Ok(());
        }

        // Two-phase Ring AllReduce: Scatter-Reduce followed by AllGather.
        let chunk_sizes: Vec<usize> = (0..w)
            .map(|c| {
                let base = n / w;
                let rem = n % w;
                base + usize::from(c < rem)
            })
            .collect();
        let mut chunk_offsets = Vec::with_capacity(w);
        let mut off = 0usize;
        for &sz in &chunk_sizes {
            chunk_offsets.push(off);
            off += sz;
        }

        // Phase 1: Scatter-Reduce (W - 1 steps).
        for step in 0..(w - 1) {
            let send_chunk = (self.rank + w - step) % w;
            let recv_chunk = (self.rank + w - step - 1) % w;
            let s_off = chunk_offsets[send_chunk];
            let s_len = chunk_sizes[send_chunk];
            let mut send_bytes = Vec::with_capacity(s_len * 4);
            for &v in &buf[s_off..s_off + s_len] {
                send_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let recvd = self.exchange_bytes(0x5352_0000 + step as u32, &send_bytes)?;
            let r_off = chunk_offsets[recv_chunk];
            let r_len = chunk_sizes[recv_chunk];
            if recvd.len() != r_len * 4 {
                return Err(ClusterError::ShapeMismatch(format!(
                    "ring scatter-reduce recv len {} != {}",
                    recvd.len(),
                    r_len * 4
                )));
            }
            for (dst, bytes4) in buf[r_off..r_off + r_len]
                .iter_mut()
                .zip(recvd.chunks_exact(4))
            {
                *dst += f32::from_le_bytes(bytes4.try_into().unwrap());
            }
        }

        // Phase 2: AllGather (W - 1 steps).
        for step in 0..(w - 1) {
            let send_chunk = (self.rank + w + 1 - step) % w;
            let recv_chunk = (self.rank + w - step) % w;
            let s_off = chunk_offsets[send_chunk];
            let s_len = chunk_sizes[send_chunk];
            let mut send_bytes = Vec::with_capacity(s_len * 4);
            for &v in &buf[s_off..s_off + s_len] {
                send_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let recvd = self.exchange_bytes(0x4147_0000 + step as u32, &send_bytes)?;
            let r_off = chunk_offsets[recv_chunk];
            let r_len = chunk_sizes[recv_chunk];
            if recvd.len() != r_len * 4 {
                return Err(ClusterError::ShapeMismatch(format!(
                    "ring allgather recv len {} != {}",
                    recvd.len(),
                    r_len * 4
                )));
            }
            for (dst, bytes4) in buf[r_off..r_off + r_len]
                .iter_mut()
                .zip(recvd.chunks_exact(4))
            {
                *dst = f32::from_le_bytes(bytes4.try_into().unwrap());
            }
        }
        Ok(())
    }

    fn broadcast_bytes(&self, root_rank: usize, buf: &mut [u8]) -> Result<(), ClusterError> {
        if root_rank >= self.world_size {
            return Err(ClusterError::RankOutOfBounds {
                rank: root_rank,
                world_size: self.world_size,
            });
        }
        if self.world_size == 1 {
            return Ok(());
        }
        let bcast_tag = 0x4243_5354u32;
        if self.rank == root_rank {
            let mut next_guard = self
                .next_stream
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let next = next_guard
                .as_mut()
                .ok_or_else(|| ClusterError::Transport("missing next stream".into()))?;
            Self::write_frame(next, bcast_tag, buf)?;
            return Ok(());
        }

        let recvd = {
            let mut prev_guard = self
                .prev_stream
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let prev = prev_guard
                .as_mut()
                .ok_or_else(|| ClusterError::Transport("missing prev stream".into()))?;
            Self::read_frame(prev, bcast_tag)?
        };
        if recvd.len() != buf.len() {
            return Err(ClusterError::ShapeMismatch(format!(
                "broadcast_bytes len mismatch: got {}, expected {}",
                recvd.len(),
                buf.len()
            )));
        }
        buf.copy_from_slice(&recvd);

        let is_last = (self.rank + 1) % self.world_size == root_rank;
        if !is_last {
            let mut next_guard = self
                .next_stream
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let next = next_guard
                .as_mut()
                .ok_or_else(|| ClusterError::Transport("missing next stream".into()))?;
            Self::write_frame(next, bcast_tag, buf)?;
        }
        Ok(())
    }

    fn send_f32(&self, dst_rank: usize, tag: u32, data: &[f32]) -> Result<(), ClusterError> {
        if dst_rank >= self.world_size {
            return Err(ClusterError::RankOutOfBounds {
                rank: dst_rank,
                world_size: self.world_size,
            });
        }
        let expected_next = (self.rank + 1) % self.world_size;
        if dst_rank != expected_next {
            return Err(ClusterError::InvalidConfig(format!(
                "TcpRingCollective::send_f32 only sends to ring successor {expected_next}, got {dst_rank}"
            )));
        }
        let mut payload = Vec::with_capacity(data.len() * 4);
        for &v in data {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let mut next_guard = self
            .next_stream
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let next = next_guard
            .as_mut()
            .ok_or_else(|| ClusterError::Transport("missing next stream".into()))?;
        Self::write_frame(next, tag, &payload)
    }

    fn recv_f32(&self, src_rank: usize, tag: u32, dst: &mut [f32]) -> Result<(), ClusterError> {
        if src_rank >= self.world_size {
            return Err(ClusterError::RankOutOfBounds {
                rank: src_rank,
                world_size: self.world_size,
            });
        }
        let expected_prev = (self.rank + self.world_size - 1) % self.world_size;
        if src_rank != expected_prev {
            return Err(ClusterError::InvalidConfig(format!(
                "TcpRingCollective::recv_f32 only receives from ring predecessor {expected_prev}, got {src_rank}"
            )));
        }
        let payload = {
            let mut prev_guard = self
                .prev_stream
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let prev = prev_guard
                .as_mut()
                .ok_or_else(|| ClusterError::Transport("missing prev stream".into()))?;
            Self::read_frame(prev, tag)?
        };
        if payload.len() != dst.len() * 4 {
            return Err(ClusterError::ShapeMismatch(format!(
                "recv_f32 len mismatch: got {} bytes, expected {}",
                payload.len(),
                dst.len() * 4
            )));
        }
        for (slot, chunk) in dst.iter_mut().zip(payload.chunks_exact(4)) {
            *slot = f32::from_le_bytes(chunk.try_into().unwrap());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cluster_probe_and_tp_vs_pp_planner_heuristics() {
        let caps = probe_cluster_fabric();
        assert!(caps.link_bandwidth_gbps_est > 0.0);

        let tb5_topo = ClusterTopology {
            nodes: 2,
            gpus_per_node: 2,
            link_kind: CollectiveBackendKind::JacclTb5Rdma,
            interconnect_bw_gbps: 120.0,
            interconnect_latency_us: 3.0,
            vram_per_device_bytes: 32 * 1024 * 1024 * 1024,
        };
        let tp_plan = plan_tp_vs_pp(
            &tb5_topo,
            90 * 1024 * 1024 * 1024,
            4096,
            40,
            32,
        )
        .unwrap();
        assert_eq!(tp_plan.tp_size, 4);
        assert_eq!(tp_plan.pp_size, 1);
        assert!(matches!(
            tp_plan.strategy,
            ParallelismStrategy::TensorParallel { tp_size: 4 }
        ));

        let slow_eth_topo = ClusterTopology {
            nodes: 4,
            gpus_per_node: 1,
            link_kind: CollectiveBackendKind::TcpRing,
            interconnect_bw_gbps: 10.0,
            interconnect_latency_us: 45.0,
            vram_per_device_bytes: 24 * 1024 * 1024 * 1024,
        };
        let pp_plan = plan_tp_vs_pp(
            &slow_eth_topo,
            60 * 1024 * 1024 * 1024,
            4096,
            64,
            32,
        )
        .unwrap();
        assert_eq!(pp_plan.tp_size, 1);
        assert_eq!(pp_plan.pp_size, 3);
        assert!(matches!(
            pp_plan.strategy,
            ParallelismStrategy::PipelineParallel { pp_size: 3 }
        ));
    }

    #[test]
    fn local_loopback_collective_allreduce_broadcast_and_pp_handoff() {
        let group = LocalLoopbackCollective::create_group(4).unwrap();
        std::thread::scope(|s| {
            for col in group {
                s.spawn(move || {
                    let r = col.rank();
                    let mut vec = vec![(r + 1) as f32, ((r + 1) * 10) as f32];
                    col.all_reduce_sum_f32(&mut vec).unwrap();
                    assert_eq!(vec, vec![10.0, 100.0]);

                    let mut msg = if r == 2 {
                        b"qwen4-kv-sync".to_vec()
                    } else {
                        vec![0u8; 13]
                    };
                    col.broadcast_bytes(2, &mut msg).unwrap();
                    assert_eq!(&msg, b"qwen4-kv-sync");

                    if r == 0 {
                        col.send_f32(1, 7, &[1.5, 2.5, 3.5]).unwrap();
                    } else if r == 1 {
                        let mut act = [0.0f32; 3];
                        col.recv_f32(0, 7, &mut act).unwrap();
                        for v in &mut act {
                            *v *= 2.0;
                        }
                        col.send_f32(2, 8, &act).unwrap();
                    } else if r == 2 {
                        let mut act = [0.0f32; 3];
                        col.recv_f32(1, 8, &mut act).unwrap();
                        assert_eq!(act, [3.0, 5.0, 7.0]);
                    }
                });
            }
        });
    }

    #[test]
    fn tcp_ring_collective_multi_rank_tp_allreduce_broadcast_and_pp_handoff() {
        let w = 3usize;
        let mut listeners = Vec::with_capacity(w);
        let mut addrs = Vec::with_capacity(w);
        for _ in 0..w {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            addrs.push(l.local_addr().unwrap());
            listeners.push(l);
        }

        let handles: Vec<_> = listeners
            .into_iter()
            .enumerate()
            .map(|(rank, listener)| {
                let addrs_c = addrs.clone();
                std::thread::spawn(move || {
                    let col = TcpRingCollective::connect_with_listener(
                        rank,
                        listener,
                        &addrs_c,
                        Duration::from_secs(5),
                    )
                    .unwrap();

                    // 1. Large Ring AllReduce (not divisible by world_size=3: 1025 elems).
                    let n = 1025usize;
                    let mut buf: Vec<f32> = (0..n).map(|i| ((rank + 1) * (i % 17 + 1)) as f32).collect();
                    col.all_reduce_sum_f32(&mut buf).unwrap();
                    for (i, &got) in buf.iter().enumerate() {
                        let exp = (6 * (i % 17 + 1)) as f32;
                        assert!((got - exp).abs() < 1e-4, "rank {rank} idx {i}: {got} vs {exp}");
                    }

                    // 2. Tiny buffer AllReduce (< world_size).
                    let mut tiny = vec![(rank + 2) as f32, (rank * 3) as f32];
                    col.all_reduce_sum_f32(&mut tiny).unwrap();
                    assert_eq!(tiny, vec![9.0, 9.0]);

                    // 3. Broadcast from root_rank = 1.
                    let mut bcast = if rank == 1 {
                        b"ring-bcast-ok".to_vec()
                    } else {
                        vec![0u8; 13]
                    };
                    col.broadcast_bytes(1, &mut bcast).unwrap();
                    assert_eq!(&bcast, b"ring-bcast-ok");

                    // 4. PP ring stage handoff: rank 0 -> rank 1 -> rank 2.
                    if rank == 0 {
                        col.send_f32(1, 99, &[0.25, 0.5, 0.75, 1.0]).unwrap();
                    } else if rank == 1 {
                        let mut act = [0.0f32; 4];
                        col.recv_f32(0, 99, &mut act).unwrap();
                        for v in &mut act {
                            *v += 1.0;
                        }
                        col.send_f32(2, 100, &act).unwrap();
                    } else if rank == 2 {
                        let mut act = [0.0f32; 4];
                        col.recv_f32(1, 100, &mut act).unwrap();
                        assert_eq!(act, [1.25, 1.5, 1.75, 2.0]);
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }
    }
}
