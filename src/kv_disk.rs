//! G3c's dependency-free SSD record and byte-bounded directory index.
//!
//! Inspired by upstream ExLlamaV3's `DiskPageCache` (`896a4f1`), but stores
//! complete committed prefixes instead of separately indexed pages/states.
//! The eventual model adapter supplies a canonical compatibility fingerprint
//! covering weights, numerics and layout; this store compares it byte for byte.
//! Only use a private directory with one writer. FIFO applies to cache-owned
//! records, not arbitrary files under that directory. CRC detects accidental
//! corruption, not malicious tampering.
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"EXLRSKV\0";
const VERSION: u32 = 1;
const MAX_FINGERPRINT: usize = 64 * 1024;
const MAX_TOKENS: usize = 1_000_000;
const MAX_RINGS: usize = 4096;
const MAX_TENSORS: usize = 1_000_000;
const MAX_RANK: usize = 4;
const HEADER_BYTES: u64 = 8 + 5 * 4;
const CRC_BYTES: u64 = 4;

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Key {
    pub(crate) fingerprint: Vec<u8>,
    /// All committed token IDs, including the prompt, in order. The length
    /// is the committed cursor. No sampler/RNG or HTTP session is persisted.
    pub(crate) tokens: Vec<u32>,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
#[repr(u8)]
pub(crate) enum DType {
    F16 = 1,
    F32 = 2,
    U32 = 3,
    Bf16 = 4,
}

impl DType {
    fn decode(tag: u8) -> io::Result<Self> {
        match tag {
            1 => Ok(Self::F16),
            2 => Ok(Self::F32),
            3 => Ok(Self::U32),
            4 => Ok(Self::Bf16),
            _ => Err(invalid("unknown KV disk dtype")),
        }
    }

    fn width(self) -> usize {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::F32 | Self::U32 => 4,
        }
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
#[repr(u8)]
pub(crate) enum Role {
    Kv = 1,
    Conv = 2,
    Recurrent = 3,
    Logits = 4,
    MtpHidden = 5,
}

impl Role {
    fn decode(tag: u8) -> io::Result<Self> {
        match tag {
            1 => Ok(Self::Kv),
            2 => Ok(Self::Conv),
            3 => Ok(Self::Recurrent),
            4 => Ok(Self::Logits),
            5 => Ok(Self::MtpHidden),
            _ => Err(invalid("unknown KV disk tensor role")),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct TensorRecord {
    pub(crate) role: Role,
    pub(crate) dtype: DType,
    pub(crate) shape: Vec<u32>,
    /// Raw little-endian words, in the adapter's canonical tensor order.
    pub(crate) bytes: Vec<u8>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct State {
    pub(crate) conv_cursors: Vec<u32>,
    pub(crate) tensors: Vec<TensorRecord>,
}

pub(crate) struct Store {
    root: PathBuf,
    budget: u64,
    used: u64,
    next_id: u64,
    records: BTreeMap<u64, u64>,
    // OS advisory lock, automatically released on process exit. Never
    // unlink this file: waiters must lock the same inode/Windows file.
    _lock: File,
}

impl Store {
    pub(crate) fn open(root: &Path, budget: u64) -> io::Result<Self> {
        if budget == 0 {
            return Err(invalid("KV disk budget must be positive"));
        }
        fs::create_dir_all(root)?;
        let lock = lock_directory(root)?;
        let mut store = Self {
            root: root.into(),
            budget,
            used: 0,
            next_id: 0,
            records: BTreeMap::new(),
            _lock: lock,
        };
        for entry in fs::read_dir(root)? {
            let entry = entry?;
            if !entry.file_type()?.is_file() {
                continue;
            }
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if file_id(name, ".tmp").is_some() {
                // An unpublished image has no reader after a restart.
                fs::remove_file(entry.path())?;
            } else if let Some(id) = file_id(name, ".kv").filter(|&id| id != u64::MAX) {
                let size = entry.metadata()?.len();
                store.used = checked_add(store.used, size)?;
                store.records.insert(id, size);
                store.next_id = store.next_id.max(id + 1);
            }
        }
        store.make_room(0)?;
        Ok(store)
    }

    fn path(&self, id: u64, extension: &str) -> PathBuf {
        self.root.join(format!("exllama-kv-{id:016x}.{extension}"))
    }

    /// Reject oversized records before evicting anything. Valid inserts
    /// evict oldest records *before* opening the temporary file, so even
    /// in-flight payload bytes fit the budget. A write failure can therefore
    /// leave fewer cached entries; the cache is not authoritative storage.
    pub(crate) fn put(&mut self, key: &Key, state: &State) -> io::Result<bool> {
        let bytes = record_size(key, state)?;
        if bytes > self.budget {
            return Ok(false);
        }
        let id = self.next_id;
        self.next_id = id
            .checked_add(1)
            .ok_or_else(|| invalid("KV disk sequence exhausted"))?;
        self.make_room(bytes)?;
        let tmp = self.path(id, "tmp");
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts.open(&tmp)?;
        let publish = (|| {
            let mut writer = BufWriter::new(file);
            encode(&mut writer, key, state)?;
            writer.flush()?;
            writer.get_ref().sync_all()?;
            // Close before rename on Windows. The destination is a new name
            // in the same directory, not an in-place replacement.
            drop(writer);
            fs::rename(&tmp, self.path(id, "kv"))
        })();
        if let Err(error) = publish {
            let _ = fs::remove_file(tmp);
            return Err(error);
        }
        self.records.insert(id, bytes);
        self.used += bytes;
        // Unix supports syncing the containing directory. On other targets
        // the record is flushed and published atomically for normal restart.
        #[cfg(unix)]
        File::open(&self.root)?.sync_all()?;
        Ok(true)
    }

    /// Search newest first, skipping corrupt, stale and incomplete records.
    /// Mismatched keys read only the header, never the tensor payload.
    pub(crate) fn get(&self, key: &Key) -> io::Result<Option<State>> {
        for (&id, &size) in self.records.iter().rev() {
            let decoded = (|| {
                let file = File::open(self.path(id, "kv"))?;
                if file.metadata()?.len() != size {
                    return Err(invalid("KV disk file size changed"));
                }
                decode(BufReader::new(file), size, key)
            })();
            match decoded {
                Ok(Some(state)) => return Ok(Some(state)),
                Ok(None) => (),
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::InvalidData
                            | io::ErrorKind::UnexpectedEof
                            | io::ErrorKind::NotFound
                    ) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(None)
    }

    fn make_room(&mut self, bytes: u64) -> io::Result<()> {
        let limit = self.budget - bytes;
        while self.used > limit {
            let (&id, &size) = self
                .records
                .first_key_value()
                .expect("all used bytes are indexed");
            match fs::remove_file(self.path(id, "kv")) {
                Ok(()) => (),
                Err(e) if e.kind() == io::ErrorKind::NotFound => (),
                Err(e) => return Err(e),
            }
            self.records.remove(&id);
            self.used -= size;
        }
        Ok(())
    }
}

fn lock_directory(root: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let lock = opts.open(root.join("exllama-kv.lock"))?;
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            fn flock(fd: std::ffi::c_int, op: std::ffi::c_int) -> std::ffi::c_int;
        }
        // Unix LOCK_EX | LOCK_NB; no pointer escapes and the fd is alive.
        if unsafe { flock(lock.as_raw_fd(), 2 | 4) } != 0 {
            return Err(io::Error::other(format!(
                "cannot lock KV SSD directory: {}",
                io::Error::last_os_error()
            )));
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn LockFile(
                file: *mut std::ffi::c_void,
                offset_lo: u32,
                offset_hi: u32,
                count_lo: u32,
                count_hi: u32,
            ) -> i32;
        }
        // Lock byte zero even though the file is empty. Windows releases the
        // lock on handle closure and after process termination.
        if unsafe { LockFile(lock.as_raw_handle(), 0, 0, 1, 0) } == 0 {
            return Err(io::Error::other(format!(
                "cannot lock KV SSD directory: {}",
                io::Error::last_os_error()
            )));
        }
    }
    #[cfg(not(any(unix, windows)))]
    return Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "KV SSD directory locks are unavailable",
    ));
    #[cfg(any(unix, windows))]
    Ok(lock)
}

fn file_id(name: &str, suffix: &str) -> Option<u64> {
    let id = name.strip_prefix("exllama-kv-")?.strip_suffix(suffix)?;
    if id.len() != 16
        || !id
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return None;
    }
    u64::from_str_radix(id, 16).ok()
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
fn checked_add(a: u64, b: u64) -> io::Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| invalid("KV disk record size overflow"))
}

fn tensor_bytes(dtype: DType, shape: &[u32]) -> io::Result<usize> {
    if shape.len() > MAX_RANK || shape.contains(&0) {
        return Err(invalid("invalid KV disk tensor dimensions"));
    }
    shape
        .iter()
        .try_fold(dtype.width(), |size, &n| size.checked_mul(n as usize))
        .ok_or_else(|| invalid("KV disk tensor size overflow"))
}

fn record_size(key: &Key, state: &State) -> io::Result<u64> {
    if key.fingerprint.is_empty()
        || key.fingerprint.len() > MAX_FINGERPRINT
        || key.tokens.is_empty()
        || key.tokens.len() > MAX_TOKENS
        || state.conv_cursors.len() > MAX_RINGS
        || state.tensors.is_empty()
        || state.tensors.len() > MAX_TENSORS
    {
        return Err(invalid("invalid KV disk header counts"));
    }
    let mut size = HEADER_BYTES
        + CRC_BYTES
        + key.fingerprint.len() as u64
        + 4 * (key.tokens.len() + state.conv_cursors.len()) as u64;
    for t in &state.tensors {
        let bytes = tensor_bytes(t.dtype, &t.shape)?;
        if bytes != t.bytes.len() {
            return Err(invalid("KV disk tensor byte count does not match shape"));
        }
        size = checked_add(size, 3 + 4 * t.shape.len() as u64)?;
        size = checked_add(size, bytes as u64)?;
    }
    Ok(size)
}

fn encode(writer: &mut impl Write, key: &Key, state: &State) -> io::Result<()> {
    let mut crc = Crc::new();
    let mut put = |bytes: &[u8]| {
        crc.update(bytes);
        writer.write_all(bytes)
    };
    put(MAGIC)?;
    for n in [
        VERSION,
        key.fingerprint.len() as u32,
        key.tokens.len() as u32,
        state.conv_cursors.len() as u32,
        state.tensors.len() as u32,
    ] {
        put(&n.to_le_bytes())?;
    }
    put(&key.fingerprint)?;
    for &n in key.tokens.iter().chain(&state.conv_cursors) {
        put(&n.to_le_bytes())?;
    }
    for t in &state.tensors {
        put(&[t.role as u8, t.dtype as u8, t.shape.len() as u8])?;
        for dim in &t.shape {
            put(&dim.to_le_bytes())?;
        }
        put(&t.bytes)?;
    }
    writer.write_all(&crc.finish().to_le_bytes())
}

struct Reader<R> {
    inner: R,
    left: u64,
    crc: Crc,
}

impl<R: Read> Reader<R> {
    fn take(&mut self, buf: &mut [u8]) -> io::Result<()> {
        let bytes = buf.len() as u64;
        if bytes > self.left {
            return Err(invalid("truncated KV disk record"));
        }
        self.inner.read_exact(buf)?;
        self.left -= bytes;
        self.crc.update(buf);
        Ok(())
    }
    fn u32(&mut self) -> io::Result<u32> {
        let mut value = [0; 4];
        self.take(&mut value)?;
        Ok(u32::from_le_bytes(value))
    }
    fn vec(&mut self, count: usize) -> io::Result<Vec<u8>> {
        if count as u64 > self.left || count > isize::MAX as usize {
            return Err(invalid("invalid KV disk tensor length"));
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(count).map_err(io::Error::other)?;
        bytes.resize(count, 0);
        self.take(&mut bytes)?;
        Ok(bytes)
    }
}

fn decode<R: Read>(inner: R, size: u64, key: &Key) -> io::Result<Option<State>> {
    if size < HEADER_BYTES + CRC_BYTES {
        return Err(invalid("truncated KV disk header"));
    }
    let mut r = Reader {
        inner,
        left: size - CRC_BYTES,
        crc: Crc::new(),
    };
    let mut magic = [0u8; 8];
    r.take(&mut magic)?;
    if &magic != MAGIC || r.u32()? != VERSION {
        return Ok(None);
    }
    let fingerprint_len = r.u32()? as usize;
    let tokens = r.u32()? as usize;
    let cursors = r.u32()? as usize;
    let count = r.u32()? as usize;
    if !(1..=MAX_FINGERPRINT).contains(&fingerprint_len)
        || !(1..=MAX_TOKENS).contains(&tokens)
        || cursors > MAX_RINGS
        || !(1..=MAX_TENSORS).contains(&count)
        || fingerprint_len as u64 + 4 * (tokens + cursors) as u64 + 3 * count as u64 > r.left
    {
        return Err(invalid("invalid KV disk header counts"));
    }
    if fingerprint_len != key.fingerprint.len()
        || tokens != key.tokens.len()
        || r.vec(fingerprint_len)? != key.fingerprint
    {
        return Ok(None);
    }
    for &token in &key.tokens {
        if r.u32()? != token {
            return Ok(None);
        }
    }
    let conv_cursors = (0..cursors).map(|_| r.u32()).collect::<io::Result<_>>()?;
    let mut tensors = Vec::new();
    for _ in 0..count {
        let mut desc = [0; 3];
        r.take(&mut desc)?;
        let role = Role::decode(desc[0])?;
        let dtype = DType::decode(desc[1])?;
        let rank = usize::from(desc[2]);
        if rank > MAX_RANK {
            return Err(invalid("KV disk tensor rank exceeds limit"));
        }
        let shape = (0..rank).map(|_| r.u32()).collect::<io::Result<Vec<_>>>()?;
        let bytes = r.vec(tensor_bytes(dtype, &shape)?)?;
        tensors.push(TensorRecord {
            role,
            dtype,
            shape,
            bytes,
        });
    }
    let mut checksum = [0; 4];
    r.inner.read_exact(&mut checksum)?;
    if r.left != 0 || r.crc.finish() != u32::from_le_bytes(checksum) {
        return Err(invalid("KV disk record checksum or length mismatch"));
    }
    Ok(Some(State {
        conv_cursors,
        tensors,
    }))
}

const CRC_TABLE: [u32; 256] = {
    let mut out = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut x = i as u32;
        let mut bits = 0;
        while bits < 8 {
            x = (x >> 1) ^ if x & 1 == 0 { 0 } else { 0xedb8_8320 };
            bits += 1;
        }
        out[i] = x;
        i += 1;
    }
    out
};

struct Crc(u32);
impl Crc {
    fn new() -> Self {
        Self(!0)
    }
    fn update(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = CRC_TABLE[((self.0 as u8) ^ byte) as usize] ^ (self.0 >> 8);
        }
    }
    fn finish(self) -> u32 {
        !self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::TempDir;
    use std::io::{Seek, SeekFrom};

    fn key(token: u32) -> Key {
        Key {
            fingerprint: b"checkpoint-a;4:6;layout-1;math-1".to_vec(),
            tokens: vec![7, token],
        }
    }

    fn state(seed: u32) -> State {
        let t = |role, dtype, shape: Vec<u32>, bytes| TensorRecord {
            role,
            dtype,
            shape,
            bytes,
        };
        State {
            conv_cursors: vec![2, 1],
            tensors: vec![
                t(
                    Role::Kv,
                    DType::U32,
                    vec![2],
                    [seed, !seed]
                        .into_iter()
                        .flat_map(u32::to_le_bytes)
                        .collect(),
                ),
                t(
                    Role::Kv,
                    DType::F16,
                    vec![2],
                    [0x8000_u16, 0x3c00]
                        .into_iter()
                        .flat_map(u16::to_le_bytes)
                        .collect(),
                ),
                t(
                    Role::Conv,
                    DType::Bf16,
                    vec![1, 2],
                    [0x8000_u16, 0x3e00]
                        .into_iter()
                        .flat_map(u16::to_le_bytes)
                        .collect(),
                ),
                t(
                    Role::Recurrent,
                    DType::F32,
                    vec![1, 1, 1],
                    0.75_f32.to_le_bytes().to_vec(),
                ),
                t(
                    Role::Logits,
                    DType::F32,
                    vec![1],
                    (-1.25_f32).to_le_bytes().to_vec(),
                ),
                t(
                    Role::MtpHidden,
                    DType::F16,
                    vec![1],
                    0x3bff_u16.to_le_bytes().to_vec(),
                ),
            ],
        }
    }

    #[test]
    fn reopens_lossless_state_and_rejects_stale_identity_or_wrong_prefix() {
        let dir = TempDir::new();
        let k = key(3);
        let image = state(0xdead_beef);
        assert!(Store::open(&dir.0, 4096).unwrap().put(&k, &image).unwrap());
        let store = Store::open(&dir.0, 4096).unwrap();
        assert_eq!(store.get(&k).unwrap(), Some(image));
        assert!(store.get(&key(4)).unwrap().is_none());
        let mut shorter = key(3);
        shorter.tokens.pop();
        assert!(store.get(&shorter).unwrap().is_none());
        for fingerprint in [
            "checkpoint-b;4:6;layout-1;math-1",
            "checkpoint-a;4:8;layout-1;math-1",
            "checkpoint-a;4:6;layout-2;math-1",
            "checkpoint-a;4:6;layout-1;math-2",
        ] {
            let mut other = key(3);
            other.fingerprint = fingerprint.as_bytes().to_vec();
            assert!(store.get(&other).unwrap().is_none(), "{fingerprint}");
        }
    }

    #[test]
    fn bad_versions_checksums_and_truncated_files_are_misses() {
        let dir = TempDir::new();
        let k = key(3);
        let image = state(9);
        let mut store = Store::open(&dir.0, 8192).unwrap();
        // If the newest copy is corrupt, a matching older record still works.
        for _ in 0..4 {
            assert!(store.put(&k, &image).unwrap());
        }
        let crc = store.path(1, "kv");
        let mut file = OpenOptions::new().write(true).open(crc).unwrap();
        file.seek(SeekFrom::End(-1)).unwrap();
        let mut actual = fs::read(store.path(1, "kv")).unwrap();
        file.write_all(&[actual.pop().unwrap() ^ 1]).unwrap();
        let mut version = OpenOptions::new()
            .write(true)
            .open(store.path(2, "kv"))
            .unwrap();
        version.seek(SeekFrom::Start(8)).unwrap();
        version.write_all(&(VERSION + 1).to_le_bytes()).unwrap();
        OpenOptions::new()
            .write(true)
            .open(store.path(3, "kv"))
            .unwrap()
            .set_len(10)
            .unwrap();
        drop(file);
        drop(version);
        assert_eq!(store.get(&k).unwrap(), Some(image));
        fs::remove_file(store.path(0, "kv")).unwrap();
        drop(store);
        assert_eq!(Store::open(&dir.0, 8192).unwrap().get(&k).unwrap(), None);
    }

    #[test]
    fn fifo_budget_survives_restart_and_leaves_unrelated_files_alone() {
        let dir = TempDir::new();
        let image = state(7);
        let bytes = record_size(&key(1), &image).unwrap();
        fs::write(dir.0.join("notes.tmp"), b"not a cache entry").unwrap();
        fs::write(
            dir.0.join("exllama-kv-0000000000000000.tmp"),
            b"interrupted write",
        )
        .unwrap();
        let mut store = Store::open(&dir.0, 2 * bytes).unwrap();
        assert!(!store.path(0, "tmp").exists());
        for token in 1..=3 {
            assert!(store.put(&key(token), &image).unwrap());
        }
        assert_eq!(store.used, 2 * bytes);
        assert_eq!(store.get(&key(1)).unwrap(), None);
        let mut oversized = state(2);
        oversized.tensors[0].shape = vec![1024];
        oversized.tensors[0].bytes.resize(4096, 0);
        assert!(!store.put(&key(4), &oversized).unwrap());
        assert_eq!(store.get(&key(2)).unwrap(), Some(state(7)));
        drop(store);
        let store = Store::open(&dir.0, bytes).unwrap();
        assert_eq!(store.used, bytes);
        assert_eq!(store.get(&key(2)).unwrap(), None);
        assert_eq!(store.get(&key(3)).unwrap(), Some(image));
        assert!(dir.0.join("notes.tmp").exists());
    }

    #[test]
    fn only_one_process_can_own_the_directory() {
        let dir = TempDir::new();
        let first = Store::open(&dir.0, 4096).unwrap();
        assert!(Store::open(&dir.0, 4096).is_err());
        drop(first);
        assert!(Store::open(&dir.0, 4096).is_ok());
    }

    #[test]
    fn rejects_invalid_tensor_size_and_untrusted_counts() {
        let dir = TempDir::new();
        let k = key(1);
        let mut store = Store::open(&dir.0, 4096).unwrap();
        let mut bad = state(0);
        bad.tensors[0].shape[0] = 100;
        assert_eq!(
            store.put(&k, &bad).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(store.used, 0);
        let mut encoded = Vec::new();
        encode(&mut encoded, &k, &state(7)).unwrap();
        encoded[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        let size = encoded.len() as u64;
        assert_eq!(
            decode(&encoded[..], size, &k).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        let mut crc = Crc::new();
        crc.update(b"123456789");
        assert_eq!(crc.finish(), 0xcbf4_3926);
    }
}
