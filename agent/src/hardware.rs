//! Enrollment and session handshakes report the available CPU, memory, storage,
//! operating system and accelerators. Configuration can override the inventory
//! reported by the driver utility.

use publicompute_proto::{
    common::EngineKind,
    node::{CpuInfo, EngineInfo, GpuInfo, GpuVendor, HardwareProfile, HostPolicy, OsFamily, OsInfo, StorageInfo},
};

/// One accelerator from the driver inventory or an explicit configuration override.
pub struct ManualGpu {
    pub name: String,
    pub vram_bytes: u64,
    /// Driver version from configuration or the driver query. An empty value means it is unknown.
    pub driver_version: String,
}

/// Record measured PCIe H2D bandwidth on the primary GPU when non-zero; preserved across matching refreshes.
pub fn set_pcie_h2d_bandwidth(hw: &mut HardwareProfile, bytes_per_sec: u64) {
    if bytes_per_sec > 0 {
        if let Some(gpu) = hw.gpus.first_mut() {
            gpu.pcie_h2d_bytes_per_sec = bytes_per_sec;
        }
    }
}

pub fn set_detected_gpu(hw: &mut HardwareProfile, card: &crate::gpu::Lettura, build: Option<String>) {
    let prev_pcie = hw
        .gpus
        .first()
        .filter(|g| g.name == card.name && g.vram_bytes == card.vram_totale)
        .map_or(0, |g| g.pcie_h2d_bytes_per_sec);
    hw.gpus = vec![GpuInfo {
        vendor: GpuVendor::Nvidia as i32,
        name: card.name.clone(),
        vram_bytes: card.vram_totale,
        driver_version: card.driver.clone(),
        pcie_h2d_bytes_per_sec: prev_pcie,
        ..Default::default()
    }];
    if let Some(engine) = hw.engines.first_mut() {
        engine.backends = vec!["cuda".into()];
        engine.build = build.unwrap_or_default();
    }
}

/// Memory reserved for the operating system when advertising usable RAM.
pub const OS_RAM_RESERVE_BYTES: u64 = 2 << 30;
/// Additional memory reserved when running inside WSL2.
pub const WSL2_EXTRA_RAM_RESERVE_BYTES: u64 = 512 << 20;

const RAM_BW_MIN_AVAILABLE_BYTES: u64 = 512 << 20;
const RAM_BW_BUF_ELEMS: usize = 16_777_216; // 128 MiB of u64 elements
const RAM_BW_PAGE_STRIDE_ELEMS: usize = 512; // 4 KiB stride
const RAM_BW_MIN_BYTES_PER_SEC: u64 = 5_000_000_000;
const RAM_BW_MAX_BYTES_PER_SEC: u64 = 1_000_000_000_000;
// Cached once per process; `refresh_dynamic_resources` updates live free RAM/disk instead.
static RAM_BW_CACHE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

const STORAGE_PROBE_EXISTING_MIN_BYTES: u64 = 64 << 20;
const STORAGE_PROBE_SCRATCH_BYTES: u64 = 16 << 20;
const STORAGE_PROBE_MIN_FREE_BYTES: u64 = 512 << 20;
const STORAGE_PROBE_CHUNK_BYTES: usize = 2 << 20;
const STORAGE_PROBE_CHUNKS: usize = STORAGE_PROBE_SCRATCH_BYTES as usize / STORAGE_PROBE_CHUNK_BYTES;
const STORAGE_PROBE_ALIGN: usize = 4096;
const STORAGE_PROBE_MAX_THREADS: usize = 4;
const STORAGE_PROBE_MIN_BYTES_PER_SEC: u64 = 50_000_000;
const STORAGE_PROBE_MAX_BYTES_PER_SEC: u64 = 100_000_000_000;
const STORAGE_PROBE_TIME_BUDGET: std::time::Duration = std::time::Duration::from_millis(40);
const STORAGE_PROBE_PREFIX: &str = ".pc-directio-probe-";
// Cached once `models_dir` exists so repeated probes avoid re-running disk I/O.
static STORAGE_PROBE_CACHE: std::sync::OnceLock<StorageInfo> = std::sync::OnceLock::new();

/// Decode octal escape sequences (`\040`, `\011`, `\012`, `\134`) used in `/proc/mounts`.
fn unescape_mount_field(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 3 < bytes.len() {
            let d0 = bytes[i + 1];
            let d1 = bytes[i + 2];
            let d2 = bytes[i + 3];
            if (b'0'..=b'7').contains(&d0)
                && (b'0'..=b'7').contains(&d1)
                && (b'0'..=b'7').contains(&d2)
            {
                let val = ((d0 - b'0') << 6) | ((d1 - b'0') << 3) | (d2 - b'0');
                out.push(val);
                i += 4;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Find the mount source and lowercase filesystem type for `target` from `/proc/mounts` text.
/// Picks the longest matching mount point prefix, preferring the later entry on ties so
/// shadowed mounts (for example `rootfs /` followed by the real root device) resolve properly.
pub fn parse_mounts_fs_type(mounts_text: &str, target: &std::path::Path) -> (String, String) {
    let mut best_len = 0usize;
    let mut best = (String::new(), String::new());
    for line in mounts_text.lines() {
        let mut fields = line.split_ascii_whitespace();
        let (Some(source), Some(mount), Some(fstype)) = (fields.next(), fields.next(), fields.next()) else {
            continue;
        };
        let mount_path = std::path::PathBuf::from(unescape_mount_field(mount));
        if target.starts_with(&mount_path) {
            let len = mount_path.as_os_str().len();
            if len >= best_len {
                best_len = len;
                best = (unescape_mount_field(source), fstype.to_ascii_lowercase());
            }
        }
    }
    best
}

/// Return true when a mount source path names an NVMe block device.
pub fn is_nvme_device_name(source: &str) -> bool {
    let name = source.rsplit('/').next().unwrap_or(source);
    name.starts_with("nvme")
}

/// Parse a sysfs `queue/rotational` value: `"0"` means non-rotational (SSD/NVMe).
pub fn parse_non_rotational(text: &str) -> Option<bool> {
    match text.trim() {
        "0" => Some(true),
        "1" => Some(false),
        _ => None,
    }
}

/// Clamp a measured direct read bandwidth to sane bounds, returning `0` when out of range.
pub fn clamp_direct_read_bw(bytes_per_sec: u64) -> u64 {
    if (STORAGE_PROBE_MIN_BYTES_PER_SEC..=STORAGE_PROBE_MAX_BYTES_PER_SEC).contains(&bytes_per_sec) {
        bytes_per_sec
    } else {
        0
    }
}

#[cfg(target_os = "linux")]
fn existing_ancestor(path: &std::path::Path) -> std::path::PathBuf {
    let mut cur = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    while !cur.exists() {
        if !cur.pop() {
            return std::path::PathBuf::from("/");
        }
    }
    std::fs::canonicalize(&cur).unwrap_or(cur)
}

#[cfg(target_os = "linux")]
fn detect_fs_type_and_source(path: &std::path::Path) -> (String, String) {
    let resolved = existing_ancestor(path);
    std::fs::read_to_string("/proc/mounts")
        .map(|text| parse_mounts_fs_type(&text, &resolved))
        .unwrap_or_default()
}

#[cfg(target_os = "linux")]
fn detect_is_nvme(source: &str, path: &std::path::Path) -> bool {
    if is_nvme_device_name(source) {
        return true;
    }
    let resolved = existing_ancestor(path);
    let dev = {
        use std::os::unix::fs::MetadataExt;
        match std::fs::metadata(&resolved) {
            Ok(meta) => meta.dev(),
            Err(_) => return false,
        }
    };
    let maj = libc::major(dev);
    let min = libc::minor(dev);
    // Virtual filesystems (tmpfs, 9p, overlay, proc) use major 0 and have no block queue.
    if maj == 0 {
        return false;
    }
    let dev_dir = std::path::PathBuf::from(format!("/sys/dev/block/{maj}:{min}"));
    for rel in ["queue/rotational", "../queue/rotational"] {
        if let Ok(text) = std::fs::read_to_string(dev_dir.join(rel)) {
            if let Some(non_rot) = parse_non_rotational(&text) {
                return non_rot;
            }
        }
    }
    false
}

#[cfg(target_os = "linux")]
struct AlignedBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

#[cfg(target_os = "linux")]
impl AlignedBuf {
    fn new(size: usize, align: usize) -> Option<Self> {
        if size == 0 {
            return None;
        }
        let layout = std::alloc::Layout::from_size_align(size, align).ok()?;
        // SAFETY: layout has non-zero size and valid power-of-two alignment.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Some(Self { ptr, layout })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is valid for layout.size() bytes and initialized by alloc_zeroed.
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: ptr is uniquely owned, valid for layout.size() bytes, and initialized.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

#[cfg(target_os = "linux")]
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: ptr was allocated with self.layout via alloc_zeroed.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

// Removes the temporary `O_DIRECT` scratch file on any exit path.
#[cfg(target_os = "linux")]
struct ProbeFileGuard(std::path::PathBuf);

#[cfg(target_os = "linux")]
impl Drop for ProbeFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(target_os = "linux")]
fn find_existing_probe_file_depth(dir: &std::path::Path, remaining_depth: usize) -> Option<(std::path::PathBuf, u64)> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        if name.to_string_lossy().starts_with(STORAGE_PROBE_PREFIX) {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else { continue };
        if meta.is_file() && meta.len() >= STORAGE_PROBE_EXISTING_MIN_BYTES {
            return Some((path, meta.len()));
        }
        if remaining_depth > 0 && meta.is_dir() {
            subdirs.push(path);
        }
    }
    for subdir in subdirs {
        if let Some(found) = find_existing_probe_file_depth(&subdir, remaining_depth - 1) {
            return Some(found);
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn find_existing_probe_file(models_dir: &std::path::Path) -> Option<(std::path::PathBuf, u64)> {
    // Depth 2 covers models_dir/custom/<fingerprint>/*.gguf cached stage weights.
    find_existing_probe_file_depth(models_dir, 2)
}

#[cfg(target_os = "linux")]
fn compute_probe_offsets(file_len: u64, chunk_len: usize, chunks: usize) -> Vec<u64> {
    let chunk_u64 = chunk_len as u64;
    if file_len < chunk_u64 || chunks == 0 {
        return Vec::new();
    }
    let align = STORAGE_PROBE_ALIGN as u64;
    let max_off = ((file_len - chunk_u64) / align) * align;
    let mut offsets = Vec::with_capacity(chunks);
    for i in 0..chunks {
        let raw = if chunks > 1 && max_off > 0 {
            (max_off / (chunks as u64 - 1)) * i as u64
        } else {
            0
        };
        offsets.push((raw / align) * align);
    }
    offsets
}

/// Measure sustained `O_DIRECT` read bandwidth on `path`.
/// Returns `None` when `O_DIRECT` open or read fails, or `Some(bytes_per_sec)` (clamped to `0`
/// if out of range) when `O_DIRECT` reads succeed.
#[cfg(target_os = "linux")]
fn measure_direct_read_file(path: &std::path::Path, file_len: u64) -> Option<u64> {
    use std::os::unix::fs::{FileExt, OpenOptionsExt};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .ok()?;

    let offsets = compute_probe_offsets(file_len, STORAGE_PROBE_CHUNK_BYTES, STORAGE_PROBE_CHUNKS);
    if offsets.is_empty() {
        return None;
    }

    let n_threads = STORAGE_PROBE_MAX_THREADS.min(offsets.len());
    let per_thread = offsets.len().div_ceil(n_threads);
    let bytes_read = AtomicU64::new(0);
    let failed = AtomicBool::new(false);
    let start = std::time::Instant::now();

    std::thread::scope(|s| {
        for chunk_offsets in offsets.chunks(per_thread) {
            let file_ref = &file;
            let bytes_ref = &bytes_read;
            let failed_ref = &failed;
            s.spawn(move || {
                let Some(mut buf) = AlignedBuf::new(STORAGE_PROBE_CHUNK_BYTES, STORAGE_PROBE_ALIGN) else {
                    failed_ref.store(true, Ordering::Relaxed);
                    return;
                };
                let slice = buf.as_mut_slice();
                for &off in chunk_offsets {
                    if failed_ref.load(Ordering::Relaxed) || start.elapsed() >= STORAGE_PROBE_TIME_BUDGET {
                        break;
                    }
                    match file_ref.read_exact_at(slice, off) {
                        Ok(()) => {
                            bytes_ref.fetch_add(slice.len() as u64, Ordering::Relaxed);
                        }
                        Err(_) => {
                            failed_ref.store(true, Ordering::Relaxed);
                            return;
                        }
                    }
                }
            });
        }
    });

    let elapsed = start.elapsed().as_secs_f64();
    let total = bytes_read.load(Ordering::Relaxed);
    if failed.load(Ordering::Relaxed) || total == 0 || elapsed <= 0.0 {
        return None;
    }
    let bw = (total as f64 / elapsed) as u64;
    Some(clamp_direct_read_bw(bw))
}

#[cfg(target_os = "linux")]
fn probe_direct_io_scratch(models_dir: &std::path::Path) -> Option<u64> {
    use std::os::unix::fs::{FileExt, OpenOptionsExt};

    if !models_dir.is_dir() || disco_libero(models_dir) < STORAGE_PROBE_MIN_FREE_BYTES {
        return None;
    }
    let probe_path = models_dir.join(format!("{STORAGE_PROBE_PREFIX}{}", std::process::id()));
    let _guard = ProbeFileGuard(probe_path.clone());

    // Try opening with O_DIRECT before writing so unsupported filesystems (e.g. tmpfs) fail immediately.
    let writer = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_DIRECT)
        .open(&probe_path)
        .ok()?;

    let buf = AlignedBuf::new(STORAGE_PROBE_CHUNK_BYTES, STORAGE_PROBE_ALIGN)?;
    let slice = buf.as_slice();
    for i in 0..STORAGE_PROBE_CHUNKS {
        let off = (i * STORAGE_PROBE_CHUNK_BYTES) as u64;
        writer.write_all_at(slice, off).ok()?;
    }
    drop(writer);

    measure_direct_read_file(&probe_path, STORAGE_PROBE_SCRATCH_BYTES)
}

/// Probe filesystem metadata and `O_DIRECT` read throughput without consulting the global cache.
pub fn probe_storage_uncached(models_dir: &std::path::Path) -> StorageInfo {
    #[cfg(target_os = "linux")]
    {
        let (source, fs_type) = detect_fs_type_and_source(models_dir);
        let is_nvme = detect_is_nvme(&source, models_dir);
        // Zero-write fast path: reuse an existing cached file >= 64 MiB before touching scratch storage.
        let direct_bw = if let Some((existing, len)) = find_existing_probe_file(models_dir) {
            measure_direct_read_file(&existing, len)
        } else {
            probe_direct_io_scratch(models_dir)
        };
        match direct_bw {
            Some(bw) => StorageInfo {
                direct_io_supported: true,
                direct_read_bytes_per_sec: bw,
                is_nvme,
                fs_type,
            },
            None => StorageInfo {
                direct_io_supported: false,
                direct_read_bytes_per_sec: 0,
                is_nvme,
                fs_type,
            },
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = models_dir;
        StorageInfo::default()
    }
}

/// Probe storage at `models_dir`, caching the result once the directory exists so repeated
/// calls never re-run the disk benchmark.
pub fn probe_storage(models_dir: &std::path::Path) -> StorageInfo {
    if let Some(cached) = STORAGE_PROBE_CACHE.get() {
        return cached.clone();
    }
    let info = probe_storage_uncached(models_dir);
    if models_dir.is_dir() {
        return STORAGE_PROBE_CACHE.get_or_init(|| info).clone();
    }
    info
}

/// Return true when a kernel osrelease string indicates a WSL2 environment.
pub fn is_wsl2_osrelease(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("microsoft") || lower.contains("wsl")
}

/// Detect whether the current Linux kernel is running under WSL2.
pub fn detect_wsl2() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/sys/kernel/osrelease")
            .map(|text| is_wsl2_osrelease(&text))
            .unwrap_or(false)
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Parse `MemAvailable` in bytes from `/proc/meminfo` contents.
pub fn parse_meminfo_available(text: &str) -> Option<u64> {
    text.lines().find_map(|line| {
        let mut fields = line.strip_prefix("MemAvailable:")?.split_ascii_whitespace();
        let kib = fields.next()?.parse::<u64>().ok()?;
        if fields.next() != Some("kB") || fields.next().is_some() {
            return None;
        }
        kib.checked_mul(1024)
    })
}

/// Extract the unified cgroup v2 relative path from `/proc/self/cgroup`.
pub fn parse_cgroup_v2_path(proc_self_cgroup: &str) -> Option<String> {
    proc_self_cgroup.lines().find_map(|line| {
        let path = line.strip_prefix("0::")?.trim();
        Some(path.trim_start_matches('/').to_string())
    })
}

/// Compute remaining cgroup v2 memory budget, counting `inactive_file` cache as reclaimable.
/// Returns `None` when the cgroup has no numeric limit (`max` or `0`) or cannot be parsed.
pub fn parse_cgroup_v2_available(max_str: &str, current_str: &str, stat_str: &str) -> Option<u64> {
    let max_trimmed = max_str.trim();
    if max_trimmed == "max" {
        return None;
    }
    let max_bytes = max_trimmed.parse::<u64>().ok()?;
    if max_bytes == 0 {
        return None;
    }
    let current_bytes = current_str.trim().parse::<u64>().ok()?;
    let inactive_file = stat_str
        .lines()
        .find_map(|line| {
            let mut fields = line.strip_prefix("inactive_file ")?.split_ascii_whitespace();
            let bytes = fields.next()?.parse::<u64>().ok()?;
            if fields.next().is_some() {
                return None;
            }
            Some(bytes)
        })
        .unwrap_or(0);
    let non_reclaimable = current_bytes.saturating_sub(inactive_file);
    Some(max_bytes.saturating_sub(non_reclaimable))
}

fn cgroup_available_bytes(sys: &sysinfo::System) -> Option<u64> {
    #[cfg(target_os = "linux")]
    if let Some(rel) = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|s| parse_cgroup_v2_path(&s))
    {
        let base = if rel.is_empty() {
            std::path::PathBuf::from("/sys/fs/cgroup")
        } else {
            std::path::PathBuf::from("/sys/fs/cgroup").join(rel)
        };
        if let (Ok(max_str), Ok(current_str)) = (
            std::fs::read_to_string(base.join("memory.max")),
            std::fs::read_to_string(base.join("memory.current")),
        ) {
            let stat_str = std::fs::read_to_string(base.join("memory.stat")).unwrap_or_default();
            return parse_cgroup_v2_available(&max_str, &current_str, &stat_str);
        }
    }
    sys.cgroup_limits()
        .filter(|c| c.total_memory > 0 && c.total_memory < sys.total_memory())
        .map(|c| c.free_memory)
}

/// Probe `(available_bytes, usable_bytes, is_wsl2)` using `/proc/meminfo` and cgroup v2 limits.
pub fn probe_ram_availability(sys: &sysinfo::System) -> (u64, u64, bool) {
    let is_wsl2 = detect_wsl2();
    let fallback_avail = if sys.available_memory() > 0 {
        sys.available_memory()
    } else {
        sys.free_memory()
    };
    #[cfg(target_os = "linux")]
    let host_avail = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| parse_meminfo_available(&text))
        .unwrap_or(fallback_avail);
    #[cfg(not(target_os = "linux"))]
    let host_avail = fallback_avail;

    let avail = cgroup_available_bytes(sys)
        .map_or(host_avail, |cg| host_avail.min(cg))
        .min(sys.total_memory());
    let reserve = OS_RAM_RESERVE_BYTES + if is_wsl2 { WSL2_EXTRA_RAM_RESERVE_BYTES } else { 0 };
    let usable = avail.saturating_sub(reserve);
    (avail, usable, is_wsl2)
}

/// Report the usable host memory after applying cgroup limits and the OS reserve.
#[allow(dead_code)]
pub fn ram_usabile(sys: &sysinfo::System) -> u64 {
    probe_ram_availability(sys).1
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_avx2(slice: &[u64]) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_setzero_si256, _mm256_storeu_si256, _mm256_xor_si256,
    };
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();
    let bytes = slice.as_ptr() as *const u8;
    let total_bytes = std::mem::size_of_val(slice);
    let mut offset = 0usize;
    while offset + 128 <= total_bytes {
        unsafe {
            let v0 = _mm256_loadu_si256(bytes.add(offset) as *const __m256i);
            let v1 = _mm256_loadu_si256(bytes.add(offset + 32) as *const __m256i);
            let v2 = _mm256_loadu_si256(bytes.add(offset + 64) as *const __m256i);
            let v3 = _mm256_loadu_si256(bytes.add(offset + 96) as *const __m256i);
            acc0 = _mm256_xor_si256(acc0, v0);
            acc1 = _mm256_xor_si256(acc1, v1);
            acc2 = _mm256_xor_si256(acc2, v2);
            acc3 = _mm256_xor_si256(acc3, v3);
        }
        offset += 128;
    }
    let acc = _mm256_xor_si256(_mm256_xor_si256(acc0, acc1), _mm256_xor_si256(acc2, acc3));
    let mut out = [0u64; 4];
    unsafe {
        _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, acc);
    }
    let mut sum = out[0] ^ out[1] ^ out[2] ^ out[3];
    for &v in &slice[offset / 8..] {
        sum ^= v;
    }
    sum
}

fn scan_scalar(slice: &[u64]) -> u64 {
    let mut a0 = 0u64;
    let mut a1 = 0u64;
    let mut a2 = 0u64;
    let mut a3 = 0u64;
    let mut chunks = slice.chunks_exact(4);
    for c in &mut chunks {
        a0 = a0.wrapping_add(c[0]);
        a1 = a1.wrapping_add(c[1]);
        a2 = a2.wrapping_add(c[2]);
        a3 = a3.wrapping_add(c[3]);
    }
    let mut sum = a0.wrapping_add(a1).wrapping_add(a2).wrapping_add(a3);
    for &v in chunks.remainder() {
        sum = sum.wrapping_add(v);
    }
    sum
}

fn read_chunk(slice: &[u64]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: runtime check confirms AVX2 support.
            return std::hint::black_box(unsafe { scan_avx2(slice) });
        }
    }
    std::hint::black_box(scan_scalar(slice))
}

fn measure_ram_bandwidth_inner(physical_cores: usize) -> u64 {
    let n_threads = physical_cores.clamp(1, 8);
    let mut buf = vec![0u64; RAM_BW_BUF_ELEMS];
    let chunk_len = RAM_BW_BUF_ELEMS.div_ceil(n_threads);

    // First-touch every 4 KiB page in parallel so real physical pages back the buffer.
    std::thread::scope(|s| {
        for (t, chunk) in buf.chunks_mut(chunk_len).enumerate() {
            let base = t * chunk_len;
            s.spawn(move || {
                for i in (0..chunk.len()).step_by(RAM_BW_PAGE_STRIDE_ELEMS) {
                    chunk[i] = 0x9e37_79b9_7f4a_7c15u64 ^ ((base + i) as u64);
                }
            });
        }
    });

    // Warm-up read pass.
    std::thread::scope(|s| {
        for chunk in buf.chunks(chunk_len) {
            s.spawn(move || {
                let _ = read_chunk(chunk);
            });
        }
    });

    let total_start = std::time::Instant::now();
    let time_budget = std::time::Duration::from_millis(18);
    let mut best_secs = f64::INFINITY;
    for _ in 0..3 {
        let pass_start = std::time::Instant::now();
        std::thread::scope(|s| {
            for chunk in buf.chunks(chunk_len) {
                s.spawn(move || {
                    let _ = read_chunk(chunk);
                });
            }
        });
        let elapsed = pass_start.elapsed().as_secs_f64();
        if elapsed > 0.0 && elapsed < best_secs {
            best_secs = elapsed;
        }
        if total_start.elapsed() >= time_budget {
            break;
        }
    }

    if !best_secs.is_finite() || best_secs <= 0.0 {
        return 0;
    }
    let buf_bytes = (RAM_BW_BUF_ELEMS * std::mem::size_of::<u64>()) as f64;
    let bw = (buf_bytes / best_secs) as u64;
    if !(RAM_BW_MIN_BYTES_PER_SEC..=RAM_BW_MAX_BYTES_PER_SEC).contains(&bw) {
        return 0;
    }
    bw
}

/// Measure aggregate host RAM read bandwidth in bytes/sec with a cached 128 MiB streaming scan.
/// Returns `0` immediately when less than 512 MiB of RAM is available or if the measurement is out of range.
pub fn measure_ram_bandwidth_bytes_per_sec(available_ram_bytes: u64, physical_cores: usize) -> u64 {
    if available_ram_bytes < RAM_BW_MIN_AVAILABLE_BYTES {
        return 0;
    }
    *RAM_BW_CACHE.get_or_init(|| measure_ram_bandwidth_inner(physical_cores))
}

/// Refresh dynamic disk and memory availability without re-running the RAM bandwidth benchmark.
pub fn refresh_dynamic_resources(hw: &mut HardwareProfile, disk_dir: &std::path::Path) {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let (available_ram_bytes, usable_ram_bytes, _) = probe_ram_availability(&sys);
    hw.models_free_disk_bytes = disco_libero(disk_dir);
    hw.available_ram_bytes = available_ram_bytes;
    hw.usable_ram_bytes = usable_ram_bytes;
}

/// Return free bytes on the filesystem containing the given path, or zero if unavailable.
pub fn disco_libero(temp_dir: &std::path::Path) -> u64 {
    let percorso = std::fs::canonicalize(temp_dir).unwrap_or_else(|_| temp_dir.to_path_buf());
    let dischi = sysinfo::Disks::new_with_refreshed_list();
    dischi
        .list()
        .iter()
        .filter(|d| percorso.starts_with(d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(|d| d.available_space())
        .unwrap_or(0)
}

pub fn parse_proc_status_rss(text: &str) -> u64 {
    text.lines()
        .find_map(|line| {
            let mut fields = line.strip_prefix("VmRSS:")?.split_ascii_whitespace();
            let kib = fields.next()?.parse::<u64>().ok()?;
            if fields.next() != Some("kB") || fields.next().is_some() {
                return None;
            }
            kib.checked_mul(1024)
        })
        .unwrap_or(0)
}

pub fn process_ram_bytes(pid: u32) -> u64 {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string(format!("/proc/{pid}/status"))
            .map(|status| parse_proc_status_rss(&status))
            .unwrap_or(0)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        0
    }
}

/// Build the advertised inventory and measure storage at the weights directory.
/// An empty accelerator list selects the CPU backend.
pub fn profile(
    gpus: &[ManualGpu],
    engine: EngineKind,
    power_limit_percent: u32,
    cartella_modelli: &std::path::Path,
) -> HardwareProfile {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    sys.refresh_cpu_all();
    let family = match std::env::consts::OS {
        "windows" => OsFamily::Windows,
        "macos" => OsFamily::Macos,
        "linux" => OsFamily::Linux,
        _ => OsFamily::Unspecified,
    };
    let ha_gpu = !gpus.is_empty();
    let gpus: Vec<GpuInfo> = gpus
        .iter()
        .map(|g| GpuInfo {
            vendor: if family == OsFamily::Macos { GpuVendor::Apple } else { GpuVendor::Nvidia } as i32,
            name: g.name.clone(),
            vram_bytes: g.vram_bytes,
            driver_version: g.driver_version.clone(),
            unified_memory: family == OsFamily::Macos,
            ..Default::default()
        })
        .collect();
    let (available_ram_bytes, usable_ram_bytes, is_wsl2) = probe_ram_availability(&sys);
    let physical_cores = sysinfo::System::physical_core_count().unwrap_or(0);
    let ram_bandwidth_bytes_per_sec = measure_ram_bandwidth_bytes_per_sec(available_ram_bytes, physical_cores);
    HardwareProfile {
        os: Some(OsInfo {
            family: family as i32,
            version: sysinfo::System::long_os_version().unwrap_or_default(),
            arch: std::env::consts::ARCH.to_string(),
            is_wsl2,
        }),
        cpu: Some(CpuInfo {
            model: sys.cpus().first().map(|c| c.brand().trim().to_string()).unwrap_or_default(),
            physical_cores: physical_cores as u32,
            logical_cores: sys.cpus().len() as u32,
        }),
        ram_bytes: sys.total_memory(),
        available_ram_bytes,
        usable_ram_bytes,
        ram_bandwidth_bytes_per_sec,
        models_free_disk_bytes: disco_libero(cartella_modelli),
        storage: Some(probe_storage(cartella_modelli)),
        gpus,
        network: None,
        // The backend label comes from the declared inventory, independent of job execution.
        engines: vec![EngineInfo {
            kind: engine as i32,
            version: String::new(),
            backends: vec![if !ha_gpu {
                "cpu"
            } else if family == OsFamily::Macos {
                "metal"
            } else {
                "cuda"
            }
            .to_string()],
            build: String::new(),
            settings: None,
        }],
        policy: Some(HostPolicy {
            power_limit_percent,
            temperature_limit_celsius: 83,
            max_vram_bytes: 0,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_driver_reaches_the_profile() {
        let gpu = ManualGpu { name: "RTX Test".into(), vram_bytes: 8 << 30, driver_version: "555.42".into() };
        let hw = profile(&[gpu], EngineKind::LlamaCpp, 70, std::path::Path::new("."));
        assert_eq!(hw.gpus[0].driver_version, "555.42");
        assert_eq!(hw.engines[0].backends.len(), 1);
    }

    #[test]
    fn set_pcie_h2d_bandwidth_and_preserve_on_refresh() {
        let gpu = ManualGpu { name: "RTX Test".into(), vram_bytes: 8 << 30, driver_version: "555.42".into() };
        let mut hw = profile(&[gpu], EngineKind::LlamaCpp, 70, std::path::Path::new("."));
        set_pcie_h2d_bandwidth(&mut hw, 12_000_000_000);
        assert_eq!(hw.gpus[0].pcie_h2d_bytes_per_sec, 12_000_000_000);
        // Zero does not overwrite an existing measurement.
        set_pcie_h2d_bandwidth(&mut hw, 0);
        assert_eq!(hw.gpus[0].pcie_h2d_bytes_per_sec, 12_000_000_000);
        let same = crate::gpu::Lettura {
            name: "RTX Test".into(),
            vram_totale: 8 << 30,
            vram_usata: 0,
            uso_percento: 0,
            temperature: 40,
            potenza_w: 20,
            driver: "555.43".into(),
            uuid: "GPU-test".into(),
        };
        set_detected_gpu(&mut hw, &same, None);
        assert_eq!(hw.gpus[0].pcie_h2d_bytes_per_sec, 12_000_000_000);
        let different = crate::gpu::Lettura { name: "RTX Other".into(), ..same };
        set_detected_gpu(&mut hw, &different, None);
        assert_eq!(hw.gpus[0].pcie_h2d_bytes_per_sec, 0);
    }

    #[tokio::test]
    async fn hardware_probe_works_without_gpu() {
        // An empty GPU inventory must still produce a complete CPU profile.
        let hw = profile(&[], EngineKind::Unspecified, 70, std::path::Path::new("."));
        assert!(hw.gpus.is_empty());
        assert_eq!(hw.engines[0].backends, vec!["cpu".to_string()]);
        assert!(hw.ram_bytes > 0 && hw.available_ram_bytes <= hw.ram_bytes && hw.usable_ram_bytes <= hw.available_ram_bytes);
        assert!(hw.cpu.as_ref().unwrap().logical_cores > 0);
        assert!(hw.models_free_disk_bytes > 0, "the current directory should report free disk space");
        let _ = crate::gpu::read(None).await;
    }

    #[test]
    fn free_disk_space_works_for_missing_directory() {
        let _ = disco_libero(std::path::Path::new("/path/that/does/not/exist"));
    }

    #[test]
    fn parses_linux_process_resident_memory() {
        assert_eq!(parse_proc_status_rss("VmSize: 900 kB\nVmRSS:\t123 kB\n"), 123 * 1024);
        for text in ["VmSize: 900 kB", "VmRSS: N/A kB", "VmRSS: 512 MB", "VmRSS: 18446744073709551615 kB"] {
            assert_eq!(parse_proc_status_rss(text), 0);
        }
    }

    #[test]
    fn parses_meminfo_available_bytes() {
        let sample = "MemTotal:       32768000 kB\nMemAvailable:   16384000 kB\nMemFree:        1024 kB\n";
        assert_eq!(parse_meminfo_available(sample), Some(16_384_000 * 1024));
        for bad in [
            "MemTotal: 1024 kB\n",
            "MemAvailable: N/A kB\n",
            "MemAvailable: 512 MB\n",
            "MemAvailable: 512 kB extra\n",
            "MemAvailable: 18446744073709551615 kB\n",
        ] {
            assert_eq!(parse_meminfo_available(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn detects_wsl2_from_osrelease() {
        assert!(is_wsl2_osrelease("5.15.153.1-microsoft-standard-WSL2"));
        assert!(is_wsl2_osrelease("6.6.36-Microsoft-standard"));
        assert!(is_wsl2_osrelease("6.1.0-wsl-custom"));
        assert!(!is_wsl2_osrelease("6.8.0-45-generic"));
        assert!(!is_wsl2_osrelease(""));
    }

    #[test]
    fn parses_cgroup_v2_path_and_available_bytes() {
        assert_eq!(parse_cgroup_v2_path("0::/user.slice/app.scope\n"), Some("user.slice/app.scope".into()));
        assert_eq!(parse_cgroup_v2_path("0::/\n"), Some(String::new()));
        assert_eq!(parse_cgroup_v2_path("1:memory:/legacy\n"), None);

        assert_eq!(parse_cgroup_v2_available("max\n", "1000\n", ""), None);
        assert_eq!(parse_cgroup_v2_available("0\n", "0\n", ""), None);
        assert_eq!(parse_cgroup_v2_available("bad\n", "0\n", ""), None);
        assert_eq!(parse_cgroup_v2_available("1000\n", "bad\n", ""), None);
        assert_eq!(
            parse_cgroup_v2_available("10000\n", "6000\n", "anon 2000\ninactive_file 4000\n"),
            Some(8000)
        );
        assert_eq!(parse_cgroup_v2_available("10000\n", "6000\n", "anon 2000\n"), Some(4000));
        assert_eq!(
            parse_cgroup_v2_available("10000\n", "6000\n", "inactive_file 9000\n"),
            Some(10000)
        );
    }

    #[test]
    fn ram_bandwidth_bench_skips_low_memory_and_finishes_quickly() {
        assert_eq!(measure_ram_bandwidth_bytes_per_sec(0, 4), 0);
        assert_eq!(measure_ram_bandwidth_bytes_per_sec((512 << 20) - 1, 4), 0);
        let start = std::time::Instant::now();
        let _bw = measure_ram_bandwidth_bytes_per_sec(1 << 30, 2);
        assert!(start.elapsed() < std::time::Duration::from_secs(2));
    }

    #[test]
    fn parses_mounts_fs_type_and_shadowed_mounts() {
        let sample = "\
rootfs / rootfs rw 0 0
/dev/nvme0n1p2 / ext4 rw,relatime 0 0
tmpfs /tmp tmpfs rw,nosuid,nodev 0 0
//server/share /mnt/my\\040drive drvfs rw 0 0
";
        assert_eq!(
            parse_mounts_fs_type(sample, std::path::Path::new("/var/lib/models")),
            ("/dev/nvme0n1p2".into(), "ext4".into())
        );
        assert_eq!(
            parse_mounts_fs_type(sample, std::path::Path::new("/tmp/test")),
            ("tmpfs".into(), "tmpfs".into())
        );
        // Must respect path component boundaries (/tmp2 must not match /tmp).
        assert_eq!(
            parse_mounts_fs_type(sample, std::path::Path::new("/tmp2/models")),
            ("/dev/nvme0n1p2".into(), "ext4".into())
        );
        assert_eq!(
            parse_mounts_fs_type(sample, std::path::Path::new("/mnt/my drive/models")),
            ("//server/share".into(), "drvfs".into())
        );
        assert_eq!(
            parse_mounts_fs_type("", std::path::Path::new("/")),
            (String::new(), String::new())
        );
    }

    #[test]
    fn detects_nvme_and_rotational_helpers() {
        assert!(is_nvme_device_name("/dev/nvme0n1p2"));
        assert!(is_nvme_device_name("/dev/nvme1n1"));
        assert!(!is_nvme_device_name("/dev/sda1"));
        assert!(!is_nvme_device_name("tmpfs"));
        assert!(!is_nvme_device_name(""));

        assert_eq!(parse_non_rotational("0\n"), Some(true));
        assert_eq!(parse_non_rotational("1\n"), Some(false));
        assert_eq!(parse_non_rotational("invalid"), None);

        assert_eq!(clamp_direct_read_bw(49_999_999), 0);
        assert_eq!(clamp_direct_read_bw(50_000_000), 50_000_000);
        assert_eq!(clamp_direct_read_bw(4_000_000_000), 4_000_000_000);
        assert_eq!(clamp_direct_read_bw(100_000_000_000), 100_000_000_000);
        assert_eq!(clamp_direct_read_bw(100_000_000_001), 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn storage_probe_handles_missing_dir_and_cleans_up_scratch() {
        let missing = probe_storage_uncached(std::path::Path::new("/path/that/does/not/exist"));
        assert!(!missing.direct_io_supported);
        assert_eq!(missing.direct_read_bytes_per_sec, 0);

        let dir = std::env::temp_dir().join(format!(
            "publicompute-storage-probe-{}-{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let info = probe_storage_uncached(&dir);
        assert!(!info.fs_type.is_empty());
        let expected_probe = dir.join(format!("{STORAGE_PROBE_PREFIX}{}", std::process::id()));
        assert!(!expected_probe.exists(), "scratch probe file must be removed");
        let _ = std::fs::remove_dir_all(&dir);

        // Compute offsets stay 4 KiB-aligned and within bounds.
        let offs = compute_probe_offsets(STORAGE_PROBE_SCRATCH_BYTES, STORAGE_PROBE_CHUNK_BYTES, STORAGE_PROBE_CHUNKS);
        assert_eq!(offs.len(), STORAGE_PROBE_CHUNKS);
        for off in offs {
            assert_eq!(off % STORAGE_PROBE_ALIGN as u64, 0);
            assert!(off + STORAGE_PROBE_CHUNK_BYTES as u64 <= STORAGE_PROBE_SCRATCH_BYTES);
        }
    }
}
