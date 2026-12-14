//! G3b host-side KV page ownership and logical row addressing.
//!
//! Uses upstream ExLlamaV3's 256-token pages and per-sequence block tables
//! (`constants.py` and `generator/pagetable.py`, revision `896a4f1`). This
//! slice owns only metadata: no sharing of writable pages, prefix hashing,
//! or backing-storage eviction. The same physical rows identify K and V in
//! every layer, regardless of the component's dtype or packing.

use std::ops::Range;
use std::sync::{Arc, Mutex};

pub(crate) const PAGE_ROWS: usize = 256;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PageError {
    InvalidCapacity,
    ContextExceeded,
    Exhausted { needed: usize, available: usize },
    UnreservedRows,
}

/// One free list per set of layer arenas. The allocator doesn't synchronize
/// device work: recycled rows may only be used on the same ordered stream,
/// or after the integration has fenced the preceding owner's accesses.
#[derive(Clone)]
pub(crate) struct PagePool(Arc<Mutex<Vec<usize>>>);

impl PagePool {
    pub(crate) fn new(pages: usize) -> Result<Self, PageError> {
        if pages == 0 || pages.checked_mul(PAGE_ROWS).is_none() {
            return Err(PageError::InvalidCapacity);
        }
        Ok(Self(Arc::new(Mutex::new((0..pages).rev().collect()))))
    }

    pub(crate) fn table(&self, context: usize) -> Result<PageTable, PageError> {
        if context == 0 {
            return Err(PageError::InvalidCapacity);
        }
        Ok(PageTable {
            pool: self.clone(),
            pages: Vec::new(),
            context,
            reserved: 0,
        })
    }
}

/// Exclusive lease on a sequence's pages. The runner owns the committed
/// token cursor separately: the reservation may include tentative MTP rows.
/// Deliberately not `Clone`; a snapshot must copy its data or acquire new
/// pages before it can have an independent writable continuation.
pub(crate) struct PageTable {
    pool: PagePool,
    pages: Vec<usize>,
    context: usize,
    reserved: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct RowSpan {
    pub(crate) logical: usize,
    pub(crate) physical: usize,
    pub(crate) rows: usize,
}

impl PageTable {
    /// Grow to cover `[0, end)`. Exhaustion is atomic: a failed append
    /// preserves both this table and the other requests' ability to reserve.
    pub(crate) fn reserve(&mut self, end: usize) -> Result<(), PageError> {
        if end > self.context {
            return Err(PageError::ContextExceeded);
        }
        if end <= self.reserved {
            return Ok(());
        }
        let needed = end.div_ceil(PAGE_ROWS) - self.pages.len();
        if needed != 0 {
            let mut free = self.pool.0.lock().unwrap_or_else(|e| e.into_inner());
            if free.len() < needed {
                return Err(PageError::Exhausted {
                    needed,
                    available: free.len(),
                });
            }
            self.pages.reserve(needed);
            let cut = free.len() - needed;
            self.pages.extend(free.drain(cut..).rev());
        }
        self.reserved = end;
        Ok(())
    }

    /// Release whole suffix pages after rewinding (e.g. MTP rejection).
    /// Rows past `end` in the last retained page become inaccessible until
    /// reserved again, and must be overwritten before being attended to.
    pub(crate) fn truncate(&mut self, end: usize) {
        if end >= self.reserved {
            return;
        }
        let keep = end.div_ceil(PAGE_ROWS);
        if keep < self.pages.len() {
            let mut free = self.pool.0.lock().unwrap_or_else(|e| e.into_inner());
            free.extend(self.pages.drain(keep..).rev());
        }
        self.reserved = end;
    }

    /// Map a logical row range to one contiguous span per touched page, in
    /// logical order. Staged attention can gather with these same spans;
    /// G5c can consume the block table directly instead.
    pub(crate) fn spans(
        &self,
        mut range: Range<usize>,
    ) -> Result<impl Iterator<Item = RowSpan> + '_, PageError> {
        if range.start > range.end || range.end > self.reserved {
            return Err(PageError::UnreservedRows);
        }
        Ok(std::iter::from_fn(move || {
            let logical = range.start;
            if logical == range.end {
                return None;
            }
            let offset = logical % PAGE_ROWS;
            let physical = self.pages[logical / PAGE_ROWS] * PAGE_ROWS + offset;
            let rows = (PAGE_ROWS - offset).min(range.end - logical);
            range.start += rows;
            Some(RowSpan {
                logical,
                physical,
                rows,
            })
        }))
    }
}

impl Drop for PageTable {
    fn drop(&mut self) {
        self.truncate(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_interleaved_pages_and_partial_spans_in_logical_order() {
        let pool = PagePool::new(4).unwrap();
        let mut a = pool.table(3 * PAGE_ROWS).unwrap();
        let mut b = pool.table(3 * PAGE_ROWS).unwrap();
        a.reserve(PAGE_ROWS).unwrap();
        b.reserve(PAGE_ROWS).unwrap();
        a.reserve(PAGE_ROWS + 3).unwrap();
        assert_eq!(
            a.spans(PAGE_ROWS - 2..PAGE_ROWS + 3)
                .unwrap()
                .collect::<Vec<_>>(),
            [
                RowSpan {
                    logical: PAGE_ROWS - 2,
                    physical: PAGE_ROWS - 2,
                    rows: 2
                },
                RowSpan {
                    logical: PAGE_ROWS,
                    physical: 2 * PAGE_ROWS,
                    rows: 3
                },
            ]
        );
        assert_eq!(b.spans(0..1).unwrap().next().unwrap().physical, PAGE_ROWS);
        assert_eq!(a.spans(PAGE_ROWS + 3..PAGE_ROWS + 3).unwrap().count(), 0);
        assert!(matches!(
            a.spans(0..PAGE_ROWS + 4),
            Err(PageError::UnreservedRows)
        ));
    }

    #[test]
    fn exhaustion_and_limit_errors_leave_reservations_unchanged() {
        let pool = PagePool::new(3).unwrap();
        let mut a = pool.table(4 * PAGE_ROWS).unwrap();
        let mut b = pool.table(4 * PAGE_ROWS).unwrap();
        a.reserve(7).unwrap();
        b.reserve(3).unwrap();
        assert_eq!(
            a.reserve(2 * PAGE_ROWS + 1),
            Err(PageError::Exhausted {
                needed: 2,
                available: 1
            })
        );
        assert_eq!(
            a.reserve(4 * PAGE_ROWS + 1),
            Err(PageError::ContextExceeded)
        );
        assert!(matches!(a.spans(7..8), Err(PageError::UnreservedRows)));
        b.reserve(PAGE_ROWS + 1).unwrap();
        assert_eq!(
            b.spans(PAGE_ROWS..PAGE_ROWS + 1)
                .unwrap()
                .next()
                .unwrap()
                .physical,
            2 * PAGE_ROWS
        );
        assert!(PagePool::new(0).is_err());
        assert!(PagePool::new(usize::MAX).is_err());
        assert!(pool.table(0).is_err());
    }

    #[test]
    fn rollback_keeps_the_partial_page_and_recycles_only_the_suffix() {
        let pool = PagePool::new(2).unwrap();
        let mut a = pool.table(2 * PAGE_ROWS).unwrap();
        let mut b = pool.table(2 * PAGE_ROWS).unwrap();
        a.reserve(PAGE_ROWS + 2).unwrap();
        a.truncate(PAGE_ROWS - 1);
        assert!(matches!(
            a.spans(PAGE_ROWS - 1..PAGE_ROWS),
            Err(PageError::UnreservedRows)
        ));
        b.reserve(1).unwrap();
        assert_eq!(b.spans(0..1).unwrap().next().unwrap().physical, PAGE_ROWS);
        a.reserve(PAGE_ROWS).unwrap();
        assert_eq!(
            a.spans(PAGE_ROWS - 1..PAGE_ROWS)
                .unwrap()
                .next()
                .unwrap()
                .physical,
            PAGE_ROWS - 1
        );
        assert!(matches!(
            a.reserve(PAGE_ROWS + 1),
            Err(PageError::Exhausted { .. })
        ));
        drop(b);
        a.reserve(PAGE_ROWS + 1).unwrap();
        assert_eq!(
            a.spans(PAGE_ROWS..PAGE_ROWS + 1)
                .unwrap()
                .next()
                .unwrap()
                .physical,
            PAGE_ROWS
        );
    }

    #[test]
    fn concurrent_owners_do_not_alias_and_drop_returns_every_slot() {
        const OWNERS: usize = 20;
        let pool = PagePool::new(OWNERS).unwrap();
        let ready = std::sync::Barrier::new(OWNERS);
        std::thread::scope(|scope| {
            let mut results = Vec::new();
            for _ in 0..OWNERS {
                results.push(scope.spawn(|| {
                    let mut table = pool.table(PAGE_ROWS).unwrap();
                    let result = table.reserve(1);
                    // Wait even on a failed reservation so the test cannot
                    // strand another worker at the barrier on regression.
                    ready.wait();
                    result.unwrap();
                    let physical = table.spans(0..1).unwrap().next().unwrap().physical;
                    physical
                }));
            }
            let mut offsets: Vec<_> = results.drain(..).map(|t| t.join().unwrap()).collect();
            offsets.sort_unstable();
            assert_eq!(
                offsets,
                (0..OWNERS).map(|i| i * PAGE_ROWS).collect::<Vec<_>>()
            );
        });
        pool.table(OWNERS * PAGE_ROWS)
            .unwrap()
            .reserve(OWNERS * PAGE_ROWS)
            .unwrap();
    }
}
