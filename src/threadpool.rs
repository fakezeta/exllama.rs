//! Tiny fixed-size worker pool. Matmuls used to spawn scoped threads on every
//! call (hundreds of times per token); workers here live for the process
//! lifetime and receive jobs through std channels.
//!
//! No external crates. Jobs finish before `run` returns, so borrowed data can
//! be shared safely via `SendSlice` (the pointee outlives every job).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

type Job = Box<dyn FnOnce() + Send + 'static>;

pub struct Pool {
    senders: Vec<Sender<Job>>,
    next: AtomicUsize,
}

static POOL: OnceLock<Pool> = OnceLock::new();

/// Initialise the pool at startup. Called once from `main` with the configured
/// thread count; later calls are no-ops.
pub fn init(threads: usize) {
    let n = threads.max(1);
    POOL.get_or_init(|| {
        let mut senders = Vec::with_capacity(n);
        for i in 0..n {
            let (tx, rx) = channel::<Job>();
            std::thread::Builder::new()
                .name(format!("exllama-worker-{}", i))
                .spawn(move || worker(rx))
                .expect("failed to spawn worker thread");
            senders.push(tx);
        }
        Pool {
            senders,
            next: AtomicUsize::new(0),
        }
    });
}

fn worker(rx: Receiver<Job>) {
    for job in rx {
        // A panicking job must not kill the worker; the completion guard
        // inside the job still releases the caller.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
    }
}

/// An immutable slice pointer that may cross thread boundaries.
#[derive(Clone, Copy)]
pub struct SendSlice<T>(*const T);
unsafe impl<T> Send for SendSlice<T> {}

impl<T> SendSlice<T> {
    pub fn new(slice: &[T]) -> Self {
        SendSlice(slice.as_ptr())
    }

    /// # Safety
    /// The original slice must still be alive when this is called. All jobs
    /// are joined by `run` before it returns, so this holds for jobs sent here.
    pub unsafe fn get(&self, len: usize) -> &'static [T] {
        std::slice::from_raw_parts(self.0, len)
    }
}

/// Tracks a batch of in-flight jobs for one `run()` call. Workers call
/// `arrive()` when each job finishes (or panics, via the guard below); the
/// caller waits on `wait()` until the batch is drained. This lets concurrent
/// `run()` calls interleave jobs on the shared workers with no global lock:
/// workers never block at job end, so a worker can always pick up the next
/// job from any caller.
struct Completion {
    pending: AtomicUsize,
    mu: Mutex<()>,
    cv: Condvar,
}

impl Completion {
    fn new(n: usize) -> Arc<Self> {
        Arc::new(Completion {
            pending: AtomicUsize::new(n),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        })
    }

    /// Signal one job completion; wakes the caller on the last one.
    fn arrive(&self) {
        if self.pending.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
            self.cv.notify_all();
        }
    }

    /// Block until every job in this batch has completed.
    fn wait(&self) {
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        while self.pending.load(Ordering::Acquire) != 0 {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Releases the caller's completion signal even if the job panics.
struct CompletionGuard(Arc<Completion>);
impl Drop for CompletionGuard {
    fn drop(&mut self) {
        self.0.arrive();
    }
}

/// Run at most one job per worker, wait for all of them, then return.
/// Without `init`, jobs run sequentially (useful in unit tests).
pub fn run(jobs: Vec<Job>) {
    if jobs.is_empty() {
        return;
    }
    let Some(pool) = POOL.get() else {
        for job in jobs {
            job();
        }
        return;
    };
    let width = pool.senders.len();
    let mut jobs = jobs.into_iter();
    // Run every job; if there are more than workers, process them in batches.
    loop {
        let batch: Vec<Job> = jobs.by_ref().take(width).collect();
        if batch.is_empty() {
            break;
        }
        if batch.len() == 1 {
            batch.into_iter().next().unwrap()();
            continue;
        }
        let n = batch.len();
        let completion = Completion::new(n);
        let start = pool.next.fetch_add(n, Ordering::Relaxed) % width;
        for (i, job) in batch.into_iter().enumerate() {
            let tx = &pool.senders[(start + i) % width];
            let completion = completion.clone();
            tx.send(Box::new(move || {
                let _guard = CompletionGuard(completion.clone());
                job();
            }))
            .expect("worker thread gone");
        }
        completion.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_executes_all_jobs() {
        init(4);
        let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut jobs: Vec<Job> = Vec::new();
        for _ in 0..10 {
            let c = counter.clone();
            jobs.push(Box::new(move || {
                c.fetch_add(1, Ordering::Relaxed);
            }));
        }
        run(jobs);
        assert_eq!(counter.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn run_without_init_executes_all_jobs() {
        let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut jobs: Vec<Job> = Vec::new();
        for _ in 0..4 {
            let c = counter.clone();
            jobs.push(Box::new(move || {
                c.fetch_add(1, Ordering::Relaxed);
            }));
        }
        run(jobs);
        assert_eq!(counter.load(Ordering::Relaxed), 4);
    }

    /// Concurrent callers must never interleave jobs around each other's
    /// barriers. Without dispatch serialization this can hang; with it, every
    /// job from every caller completes exactly once.
    #[test]
    fn concurrent_runs_complete_without_deadlock() {
        init(4);
        let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let counter = counter.clone();
            handles.push(std::thread::spawn(move || {
                for _ in 0..50 {
                    let mut jobs: Vec<Job> = Vec::new();
                    for _ in 0..4 {
                        let c = counter.clone();
                        jobs.push(Box::new(move || {
                            c.fetch_add(1, Ordering::Relaxed);
                        }));
                    }
                    run(jobs);
                }
            }));
        }
        for h in handles {
            h.join().expect("worker caller panicked");
        }
        assert_eq!(counter.load(Ordering::Relaxed), 8 * 50 * 4);
    }
}
