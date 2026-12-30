//! Engine-independent probe for sustained host-to-device PCIe bandwidth.
//!
//! On Linux, this dynamically loads `libcuda.so.1` (falling back to `libcuda.so`)
//! and times pinned host-to-device copies via the CUDA Driver API with zero
//! extra crate dependencies. On non-Linux targets or when CUDA is unavailable,
//! [`probe_pcie_h2d_bytes_per_sec`] cleanly returns `0`.

const MIN_BANDWIDTH_BPS: u64 = 500_000_000;
const MAX_BANDWIDTH_BPS: u64 = 256_000_000_000;

/// Compute sustained bandwidth in bytes/sec with sanity clamping to
/// `[500 MB/s, 256 GB/s]`. Returns `0` for zero bytes, non-finite/non-positive
/// durations, or out-of-range measurements.
pub fn compute_pcie_bandwidth_bps(bytes: usize, secs: f64) -> u64 {
    if bytes == 0 || !secs.is_finite() || secs <= 0.0 {
        return 0;
    }
    let bps = bytes as f64 / secs;
    if !bps.is_finite() || bps < MIN_BANDWIDTH_BPS as f64 || bps > MAX_BANDWIDTH_BPS as f64 {
        return 0;
    }
    bps as u64
}

/// Measure sustained host-to-device PCIe bandwidth (bytes/sec) on CUDA device 0
/// (respecting `CUDA_VISIBLE_DEVICES`). Returns `0` if CUDA is unavailable or
/// the measurement fails sanity checks.
pub fn probe_pcie_h2d_bytes_per_sec() -> u64 {
    #[cfg(target_os = "linux")]
    {
        linux::probe()
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::compute_pcie_bandwidth_bps;
    use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
    use std::time::Instant;

    const RTLD_LAZY: c_int = 0x1;
    const RTLD_LOCAL: c_int = 0x0;
    const PROBE_BYTES: usize = 32 * 1024 * 1024;
    const PAGE_BYTES: usize = 4096;
    const TIMED_PASSES: usize = 2;

    type CUresult = c_int;
    type CUdevice = c_int;
    type CUcontext = *mut c_void;
    type CUdeviceptr = u64;

    type CuInitFn = unsafe extern "C" fn(flags: c_uint) -> CUresult;
    type CuDeviceGetFn = unsafe extern "C" fn(device: *mut CUdevice, ordinal: c_int) -> CUresult;
    type CuCtxCreateFn =
        unsafe extern "C" fn(pctx: *mut CUcontext, flags: c_uint, dev: CUdevice) -> CUresult;
    type CuCtxDestroyFn = unsafe extern "C" fn(ctx: CUcontext) -> CUresult;
    type CuMemAllocHostFn = unsafe extern "C" fn(pp: *mut *mut c_void, bytesize: usize) -> CUresult;
    type CuMemFreeHostFn = unsafe extern "C" fn(p: *mut c_void) -> CUresult;
    type CuMemAllocFn = unsafe extern "C" fn(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
    type CuMemFreeFn = unsafe extern "C" fn(dptr: CUdeviceptr) -> CUresult;
    type CuMemcpyHtoDFn =
        unsafe extern "C" fn(dst: CUdeviceptr, src: *const c_void, byte_count: usize) -> CUresult;
    type CuCtxSynchronizeFn = unsafe extern "C" fn() -> CUresult;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    struct LibGuard(*mut c_void);

    impl Drop for LibGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    dlclose(self.0);
                }
            }
        }
    }

    struct CtxGuard {
        ctx: CUcontext,
        destroy: CuCtxDestroyFn,
    }

    impl Drop for CtxGuard {
        fn drop(&mut self) {
            if !self.ctx.is_null() {
                unsafe {
                    (self.destroy)(self.ctx);
                }
            }
        }
    }

    struct HostBufGuard {
        ptr: *mut c_void,
        free: CuMemFreeHostFn,
    }

    impl Drop for HostBufGuard {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    (self.free)(self.ptr);
                }
            }
        }
    }

    struct DevBufGuard {
        ptr: CUdeviceptr,
        free: CuMemFreeFn,
    }

    impl Drop for DevBufGuard {
        fn drop(&mut self) {
            if self.ptr != 0 {
                unsafe {
                    (self.free)(self.ptr);
                }
            }
        }
    }

    unsafe fn load_sym<T: Copy>(
        lib: *mut c_void,
        primary: &CStr,
        fallback: Option<&CStr>,
    ) -> Option<T> {
        let mut sym = dlsym(lib, primary.as_ptr());
        if sym.is_null() {
            if let Some(fb) = fallback {
                sym = dlsym(lib, fb.as_ptr());
            }
        }
        if sym.is_null() {
            None
        } else {
            Some(std::mem::transmute_copy::<*mut c_void, T>(&sym))
        }
    }

    pub fn probe() -> u64 {
        unsafe {
            let mut handle = dlopen(c"libcuda.so.1".as_ptr(), RTLD_LAZY | RTLD_LOCAL);
            if handle.is_null() {
                handle = dlopen(c"libcuda.so".as_ptr(), RTLD_LAZY | RTLD_LOCAL);
            }
            if handle.is_null() {
                return 0;
            }
            let lib = LibGuard(handle);

            let (
                Some(cu_init),
                Some(cu_device_get),
                Some(cu_ctx_create),
                Some(cu_ctx_destroy),
                Some(cu_mem_alloc_host),
                Some(cu_mem_free_host),
                Some(cu_mem_alloc),
                Some(cu_mem_free),
                Some(cu_memcpy_htod),
                Some(cu_ctx_sync),
            ) = (
                load_sym::<CuInitFn>(lib.0, c"cuInit", None),
                load_sym::<CuDeviceGetFn>(lib.0, c"cuDeviceGet", None),
                load_sym::<CuCtxCreateFn>(lib.0, c"cuCtxCreate_v2", Some(c"cuCtxCreate")),
                load_sym::<CuCtxDestroyFn>(lib.0, c"cuCtxDestroy_v2", Some(c"cuCtxDestroy")),
                load_sym::<CuMemAllocHostFn>(lib.0, c"cuMemAllocHost_v2", Some(c"cuMemAllocHost")),
                load_sym::<CuMemFreeHostFn>(lib.0, c"cuMemFreeHost", None),
                load_sym::<CuMemAllocFn>(lib.0, c"cuMemAlloc_v2", Some(c"cuMemAlloc")),
                load_sym::<CuMemFreeFn>(lib.0, c"cuMemFree_v2", Some(c"cuMemFree")),
                load_sym::<CuMemcpyHtoDFn>(lib.0, c"cuMemcpyHtoD_v2", Some(c"cuMemcpyHtoD")),
                load_sym::<CuCtxSynchronizeFn>(lib.0, c"cuCtxSynchronize", None),
            )
            else {
                return 0;
            };

            if cu_init(0) != 0 {
                return 0;
            }
            let mut dev: CUdevice = 0;
            if cu_device_get(&mut dev, 0) != 0 {
                return 0;
            }
            let mut raw_ctx: CUcontext = std::ptr::null_mut();
            if cu_ctx_create(&mut raw_ctx, 0, dev) != 0 || raw_ctx.is_null() {
                return 0;
            }
            let _ctx = CtxGuard {
                ctx: raw_ctx,
                destroy: cu_ctx_destroy,
            };

            let mut raw_host: *mut c_void = std::ptr::null_mut();
            if cu_mem_alloc_host(&mut raw_host, PROBE_BYTES) != 0 || raw_host.is_null() {
                return 0;
            }
            let host = HostBufGuard {
                ptr: raw_host,
                free: cu_mem_free_host,
            };

            let mut raw_dev: CUdeviceptr = 0;
            if cu_mem_alloc(&mut raw_dev, PROBE_BYTES) != 0 || raw_dev == 0 {
                return 0;
            }
            let dev_buf = DevBufGuard {
                ptr: raw_dev,
                free: cu_mem_free,
            };

            // Touch every 4 KiB page so physical host memory is faulted in before timing.
            let host_bytes = host.ptr as *mut u8;
            let mut offset = 0;
            while offset < PROBE_BYTES {
                std::ptr::write_volatile(host_bytes.add(offset), 0xA5);
                offset += PAGE_BYTES;
            }

            // Warm-up pass.
            if cu_memcpy_htod(dev_buf.ptr, host.ptr, PROBE_BYTES) != 0 || cu_ctx_sync() != 0 {
                return 0;
            }

            let mut best_secs: Option<f64> = None;
            for _ in 0..TIMED_PASSES {
                let start = Instant::now();
                if cu_memcpy_htod(dev_buf.ptr, host.ptr, PROBE_BYTES) != 0 || cu_ctx_sync() != 0 {
                    return 0;
                }
                let secs = start.elapsed().as_secs_f64();
                if secs.is_finite() && secs > 0.0 {
                    best_secs = Some(match best_secs {
                        Some(prev) => prev.min(secs),
                        None => secs,
                    });
                }
            }

            match best_secs {
                Some(secs) => compute_pcie_bandwidth_bps(PROBE_BYTES, secs),
                None => 0,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROBE_BYTES: usize = 32 * 1024 * 1024;

    #[test]
    fn rejects_invalid_inputs() {
        assert_eq!(compute_pcie_bandwidth_bps(0, 0.01), 0);
        assert_eq!(compute_pcie_bandwidth_bps(PROBE_BYTES, 0.0), 0);
        assert_eq!(compute_pcie_bandwidth_bps(PROBE_BYTES, -0.001), 0);
        assert_eq!(compute_pcie_bandwidth_bps(PROBE_BYTES, f64::NAN), 0);
        assert_eq!(compute_pcie_bandwidth_bps(PROBE_BYTES, f64::INFINITY), 0);
        assert_eq!(compute_pcie_bandwidth_bps(PROBE_BYTES, f64::NEG_INFINITY), 0);
    }

    #[test]
    fn clamps_out_of_range_measurements() {
        // Below 500 MB/s.
        assert_eq!(compute_pcie_bandwidth_bps(PROBE_BYTES, 0.1), 0);
        // Above 256 GB/s.
        assert_eq!(compute_pcie_bandwidth_bps(PROBE_BYTES, 0.000_05), 0);
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(compute_pcie_bandwidth_bps(499_999_999, 1.0), 0);
            assert_eq!(compute_pcie_bandwidth_bps(500_000_000, 1.0), 500_000_000);
            assert_eq!(compute_pcie_bandwidth_bps(256_000_000_000, 1.0), 256_000_000_000);
            assert_eq!(compute_pcie_bandwidth_bps(256_000_000_001, 1.0), 0);
        }
    }

    #[test]
    fn accepts_realistic_pcie_generations() {
        for target_bps in [
            3_200_000_000u64,  // PCIe Gen3 x4
            12_000_000_000u64, // PCIe Gen3 x16
            25_000_000_000u64, // PCIe Gen4 x16
            55_000_000_000u64, // PCIe Gen5 x16
        ] {
            let secs = PROBE_BYTES as f64 / target_bps as f64;
            let got = compute_pcie_bandwidth_bps(PROBE_BYTES, secs);
            let diff = got.abs_diff(target_bps);
            assert!(
                diff <= 1024,
                "target {target_bps} B/s, got {got} B/s (diff {diff})"
            );
        }
    }
}
