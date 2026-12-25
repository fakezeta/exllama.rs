//! Windows-only, test-only dynamic loader for the optional CUPTI probe.
use std::ffi::{c_char, c_void, CString, OsStr};
use std::os::windows::ffi::OsStrExt;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(path: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
}

type Start = unsafe extern "C" fn(*const c_char) -> i32;
type Stop = unsafe extern "C" fn() -> i32;

pub(super) struct Probe {
    start: Start,
    stop: Stop,
    output: CString,
}

impl Probe {
    pub(super) fn from_env() -> Option<Self> {
        let path = std::env::var_os("MATCHED_CUPTI_DLL")?;
        let output = std::env::var("MATCHED_CUPTI_OUTPUT").expect("MATCHED_CUPTI_OUTPUT");
        assert!(
            !std::path::Path::new(&output).exists(),
            "CUPTI output already exists"
        );
        let wide: Vec<u16> = OsStr::new(&path).encode_wide().chain(Some(0)).collect();
        // SAFETY: path is a NUL-terminated UTF-16 string. The module is kept
        // loaded until process exit because CUPTI retains callback pointers.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        assert!(!module.is_null(), "failed to load CUPTI test DLL");
        let get = |name: &'static [u8]| {
            // SAFETY: each fixed name is NUL terminated; module is live.
            let ptr = unsafe { GetProcAddress(module, name.as_ptr().cast()) };
            assert!(!ptr.is_null(), "missing CUPTI test entry point");
            ptr
        };
        // SAFETY: the DLL exports exactly these C ABI signatures.
        let start =
            unsafe { std::mem::transmute::<*mut c_void, Start>(get(b"cupti_probe_start\0")) };
        let stop = unsafe { std::mem::transmute::<*mut c_void, Stop>(get(b"cupti_probe_stop\0")) };
        Some(Self {
            start,
            stop,
            output: CString::new(output).expect("CUPTI output contains NUL"),
        })
    }
    pub(super) fn start(&self) {
        // SAFETY: the loaded test DLL remains resident; output is NUL-terminated.
        assert_eq!(
            unsafe { (self.start)(self.output.as_ptr()) },
            0,
            "CUPTI start failed"
        );
    }
    pub(super) fn stop(&self) {
        // SAFETY: called once after the matching successful start.
        assert_eq!(
            unsafe { (self.stop)() },
            0,
            "CUPTI stop or record collection failed"
        );
    }
}
