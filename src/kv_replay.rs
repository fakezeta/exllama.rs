//! FIFO ownership of the shared paged CUDA arena during replay eviction.
//! Only one request is resident in this scheduler mode. Parked requests own
//! their token history and request-local state, but no model slot or KV pages.
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};
use std::time::Instant;

#[derive(Default)]
pub(crate) struct Residency {
    ready: Condvar,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    occupied: bool,
    next: u64,
    queue: VecDeque<u64>,
}

impl Residency {
    pub(crate) fn acquire(&self, deadline: Option<Instant>) -> Option<Turn<'_>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let ticket = state.next;
        state.next = state.next.wrapping_add(1);
        state.queue.push_back(ticket);
        loop {
            if deadline.is_some_and(|d| Instant::now() >= d) {
                state.queue.retain(|&t| t != ticket);
                self.ready.notify_all();
                return None;
            }
            if !state.occupied && state.queue.front() == Some(&ticket) {
                state.queue.pop_front();
                state.occupied = true;
                return Some(Turn(self));
            }
            state = match deadline {
                Some(d) => {
                    self.ready
                        .wait_timeout(state, d.saturating_duration_since(Instant::now()))
                        .unwrap_or_else(|e| e.into_inner())
                        .0
                }
                None => self.ready.wait(state).unwrap_or_else(|e| e.into_inner()),
            };
        }
    }

    #[cfg(all(test, feature = "gpu-cuda"))]
    pub(crate) fn waiter_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .queue
            .len()
    }

    pub(crate) fn has_waiters(&self) -> bool {
        !self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .queue
            .is_empty()
    }
}

pub(crate) struct Turn<'a>(&'a Residency);

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        state.occupied = false;
        self.0.ready.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn expired_waiter_cannot_block_next_turn() {
        let gate = Residency::default();
        let turn = gate.acquire(None).unwrap();
        assert!(gate
            .acquire(Some(Instant::now() + Duration::from_millis(5)))
            .is_none());
        assert!(!gate.has_waiters());
        drop(turn);
        assert!(gate
            .acquire(Some(Instant::now() + Duration::from_secs(1)))
            .is_some());
    }
}
