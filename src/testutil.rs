//! Shared helpers for the API and engine test suites.
use crate::engine::Engine;
use crate::json::Json;
use crate::tokenizer::Tokenizer;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;

pub(crate) struct TempDir(pub PathBuf);

impl TempDir {
    pub(crate) fn new() -> Self {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("exllama-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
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
