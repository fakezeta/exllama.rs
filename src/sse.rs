//! Minimal SSE output plumbing: the chunk-writer trait, the default
//! writer, and `SseOutput` — the failure-latching wrapper used by the chat
//! handler. Kept deliberately tiny so the latch is testable without a socket.

use crate::http::Streamer;
use crate::json::Json;
use std::cell::{Cell, RefCell};

/// Minimal sink used by the SSE handlers. Keeping it behind a trait makes the
/// "client disappeared" path testable without a real socket: a writer that
/// returns false must make `alive()` false, which every `on_token` callback
/// checks so generation stops at the next token instead of holding the model
/// instance until `max_tokens`.
pub(crate) trait ChunkWriter {
    fn write_chunk(&mut self, data: &str) -> bool;
}

impl ChunkWriter for &mut Streamer {
    fn write_chunk(&mut self, data: &str) -> bool {
        Streamer::write_chunk(self, data)
    }
}

pub(crate) struct SseOutput<W: ChunkWriter> {
    writer: RefCell<W>,
    failed: Cell<bool>,
}

impl<W: ChunkWriter> SseOutput<W> {
    pub(crate) fn new(writer: W) -> Self {
        SseOutput {
            writer: RefCell::new(writer),
            failed: Cell::new(false),
        }
    }

    pub(crate) fn emit(&self, json: Json) -> bool {
        self.raw(&format!("data: {}\n\n", json))
    }

    pub(crate) fn raw(&self, data: &str) -> bool {
        if self.failed.get() {
            return false;
        }
        let ok = self.writer.borrow_mut().write_chunk(data);
        if !ok {
            self.failed.set(true);
        }
        ok
    }

    /// False once any chunk write failed; generation callbacks return this so
    /// the engine can abort promptly.
    pub(crate) fn alive(&self) -> bool {
        !self.failed.get()
    }

    pub(crate) fn into_inner(self) -> W {
        self.writer.into_inner()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sink whose writes always fail, standing in for a disconnected SSE
    /// client. `SseOutput` must latch the failure so `on_token` can abort.
    struct BrokenWriter(std::cell::Cell<usize>);

    impl ChunkWriter for BrokenWriter {
        fn write_chunk(&mut self, _data: &str) -> bool {
            self.0.set(self.0.get() + 1);

            false
        }
    }

    #[test]

    fn sse_write_failure_is_latched_for_generation_callbacks() {
        let writer = BrokenWriter(std::cell::Cell::new(0));

        let out = SseOutput::new(writer);

        assert!(out.alive());

        assert!(!out.emit(crate::json::object([("x".into(), Json::from(1.0))])));

        assert!(!out.alive());

        assert!(!out.raw("data: [DONE]\n\n"));

        // Once latched, the writer is never asked again (no pointless work for

        // a client that is gone).

        assert_eq!(out.into_inner().0.get(), 1);
    }
}
