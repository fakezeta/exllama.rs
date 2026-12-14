//! Request-scoped budget for the G3c pinned RAM tier.
#[cfg(any(test, feature = "gpu-cuda"))]
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

pub(crate) struct Budget {
    #[cfg(any(test, feature = "gpu-cuda"))]
    limit: usize,
    #[cfg(any(test, feature = "gpu-cuda"))]
    used: AtomicUsize,
}

impl Budget {
    pub(crate) fn new(_limit: usize) -> Self {
        Self {
            #[cfg(any(test, feature = "gpu-cuda"))]
            limit: _limit,
            #[cfg(any(test, feature = "gpu-cuda"))]
            used: AtomicUsize::new(0),
        }
    }

    #[cfg(any(test, feature = "gpu-cuda"))]
    pub(crate) fn reserve(self: &Arc<Self>, bytes: usize) -> Option<Reservation> {
        let mut used = self.used.load(Ordering::Acquire);
        loop {
            let next = used.checked_add(bytes).filter(|&next| next <= self.limit)?;
            match self
                .used
                .compare_exchange_weak(used, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    return Some(Reservation {
                        budget: self.clone(),
                        bytes,
                    })
                }
                Err(actual) => used = actual,
            }
        }
    }
}

#[cfg(any(test, feature = "gpu-cuda"))]
pub(crate) struct Reservation {
    budget: Arc<Budget>,
    bytes: usize,
}

#[cfg(any(test, feature = "gpu-cuda"))]
impl Drop for Reservation {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_bounds_parallel_images_and_returns_reservations() {
        let budget = Arc::new(Budget::new(100));
        let a = budget.reserve(40).unwrap();
        let b = budget.reserve(60).unwrap();
        assert!(budget.reserve(1).is_none());
        assert!(budget.reserve(usize::MAX).is_none());
        drop(a);
        assert!(budget.reserve(41).is_none());
        drop(b);
        assert!(budget.reserve(100).is_some());
    }
}
