//! Shared helpers for the API and engine test suites.
use crate::engine::Engine;
use crate::json::Json;
use crate::tokenizer::Tokenizer;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub(crate) struct TempDir(pub PathBuf);

impl TempDir {
    pub(crate) fn new() -> Self {
        // Parallel tests can see the same clock tick. Reserve a distinct
        // sequence number per caller and skip stale directories from reused PIDs.
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir();
        let pid = std::process::id();
        loop {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = root.join(format!("exllama-test-{pid}-{id}"));
            match std::fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("could not create test directory {}: {err}", path.display()),
            }
        }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn temp_dirs_are_unique_across_threads() {
    let ready = std::sync::Barrier::new(8);
    let dirs: Vec<_> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..8)
            .map(|_| {
                scope.spawn(|| {
                    ready.wait();
                    (0..16).map(|_| TempDir::new()).collect::<Vec<_>>()
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect()
    });
    let paths: std::collections::HashSet<_> = dirs.iter().map(|dir| &dir.0).collect();
    assert_eq!(paths.len(), dirs.len());
}

pub(crate) fn tiny_engine() -> Engine {
    Engine::new(
        crate::model::tiny(),
        Tokenizer::tiny(),
        "tiny-model".into(),
        64,
        true,
    )
}

pub(crate) fn start_server() -> SocketAddr {
    start_server_with_engine(tiny_engine())
}

pub(crate) fn start_server_with_engine(engine: Engine) -> SocketAddr {
    let engine = Arc::new(engine);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        crate::http::serve(listener, move |s, r| crate::route(s, r, &engine));
    });
    addr
}

pub(crate) fn raw(addr: SocketAddr, request: &str) -> String {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    resp
}

pub(crate) fn post(addr: SocketAddr, path: &str, payload: &str) -> String {
    raw(
            addr,
            &format!(
                "POST {} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                path,
                payload.len(),
                payload
            ),
        )
}

pub(crate) fn get(addr: SocketAddr, path: &str) -> String {
    raw(
        addr,
        &format!(
            "GET {} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            path
        ),
    )
}

pub(crate) fn status(resp: &str) -> u16 {
    resp[9..12].parse().unwrap()
}

pub(crate) fn body(resp: &str) -> &str {
    resp.split_once("\r\n\r\n").unwrap().1
}

/// Extract the JSON payloads from a chunked SSE response body, in order.
pub(crate) fn sse_chunks(b: &str) -> Vec<Json> {
    let mut out = Vec::new();
    let mut rest = b;
    while let Some(pos) = rest.find("data: ") {
        rest = &rest[pos + "data: ".len()..];
        if rest.starts_with("[DONE]") {
            break;
        }
        let Some(end) = rest.find("\n\n") else {
            break;
        };
        if let Ok(j) = crate::json::parse(&rest[..end]) {
            out.push(j);
        }
        rest = &rest[end + 2..];
    }
    out
}
