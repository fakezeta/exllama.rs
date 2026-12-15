//! Request-local history for a separate autoregressive draft decoder.
use crate::model::Decoder;
use std::collections::VecDeque;
use std::time::Instant;

pub(crate) struct Draft<'a> {
    model: &'a mut dyn Decoder,
    processed: Vec<u32>,
}

impl<'a> Draft<'a> {
    pub(crate) fn new(model: &'a mut dyn Decoder) -> Self {
        model.reset();
        Self {
            model,
            processed: Vec::new(),
        }
    }

    pub(crate) fn propose(
        &mut self,
        prefix: &[u32],
        budget: usize,
        chunk_size: usize,
        deadline: Instant,
    ) -> Result<VecDeque<u32>, String> {
        let mut proposals = VecDeque::new();
        let context = self.model.context_size();
        if prefix.is_empty() || prefix.len() > context || budget == 0 {
            return Ok(proposals);
        }
        // A rejected suffix can change recurrent state as well as KV. Reset
        // and replay rather than assuming an arbitrary decoder can truncate.
        if !prefix.starts_with(&self.processed) {
            self.model.reset();
            self.processed.clear();
        }
        // The last proposed token is not forwarded, so a new round always
        // has at least one unprocessed committed token (the sampled seed).
        let pending = &prefix[self.processed.len()..];
        if pending.is_empty() {
            return Ok(proposals);
        }
        let mut logits = Vec::new();
        let chunks = pending.chunks(chunk_size);
        let total = chunks.len();
        for (i, chunk) in chunks.enumerate() {
            if Instant::now() >= deadline {
                return Ok(proposals);
            }
            logits = self.model.advance(chunk, i + 1 == total)?;
            self.processed.extend_from_slice(chunk);
        }
        let budget = budget.min(context - prefix.len() + 1);
        for i in 0..budget {
            if Instant::now() >= deadline {
                break;
            }
            let token = self.model.draft_argmax(&logits)?;
            proposals.push_back(token);
            if i + 1 != budget {
                logits = self.model.advance(&[token], true)?;
                self.processed.push(token);
            }
        }
        Ok(proposals)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Model, Snapshot};

    #[derive(Default)]
    struct Scripted {
        position: usize,
        resets: usize,
    }

    impl Decoder for Scripted {
        fn spawn(&self) -> Model {
            Box::<Self>::default()
        }
        fn context_size(&self) -> usize {
            8
        }
        fn reset(&mut self) {
            self.position = 0;
            self.resets += 1;
        }
        fn snapshot(&self) -> Snapshot {
            Box::new(self.position)
        }
        fn restore(&mut self, snapshot: &Snapshot) -> Result<(), String> {
            self.position = *snapshot.downcast_ref().unwrap();
            Ok(())
        }
        fn advance(&mut self, ids: &[u32], need_logits: bool) -> Result<Vec<f32>, String> {
            self.position += ids.len();
            assert!(self.position <= self.context_size());
            let next = (self.position + *ids.last().unwrap() as usize) % 4;
            Ok(if need_logits {
                (0..4)
                    .map(|id| if id == next { 1.0 } else { 0.0 })
                    .collect()
            } else {
                Vec::new()
            })
        }
    }

    #[test]
    fn external_draft_replays_only_on_rejected_processed_tokens() {
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        let mut model = Scripted::default();
        {
            let mut draft = Draft::new(&mut model);
            let proposed = draft.propose(&[0, 1], 3, 2, deadline).unwrap();
            assert_eq!(proposed, [3, 2, 2]);
            assert_eq!(draft.propose(&[0, 1, 3, 1], 1, 2, deadline).unwrap(), [1]);
            assert_eq!(
                draft.propose(&[0, 1, 3, 1, 1, 0], 3, 2, deadline).unwrap(),
                [2, 1, 1]
            );
            assert!(draft.propose(&[0; 9], 3, 2, deadline).unwrap().is_empty());
        }
        assert_eq!(model.resets, 2);
    }
}
