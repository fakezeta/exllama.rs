//! Prompt tokenization and request-local incremental output decoding.

#[cfg(any(not(feature = "hf-tokenizer"), test))]
mod byte_bpe;
#[cfg(feature = "hf-tokenizer")]
mod hf;

pub(crate) struct Tokenizer(Backend);

// Keep the handwritten implementation available for the default build and
// the existing in-memory server fixtures, even in feature-enabled tests.
enum Backend {
    #[cfg(any(not(feature = "hf-tokenizer"), test))]
    ByteBpe(Box<byte_bpe::Tokenizer>),
    #[cfg(feature = "hf-tokenizer")]
    Hf(Box<hf::Tokenizer>),
}

impl Tokenizer {
    pub(crate) fn load(path: &str) -> Result<Self, String> {
        #[cfg(not(feature = "hf-tokenizer"))]
        let backend = Backend::ByteBpe(Box::new(byte_bpe::Tokenizer::load(path)?));
        #[cfg(feature = "hf-tokenizer")]
        let backend = Backend::Hf(Box::new(hf::Tokenizer::load(path)?));
        Ok(Self(backend))
    }

    #[cfg(test)]
    pub(crate) fn tiny() -> Self {
        Self(Backend::ByteBpe(Box::new(byte_bpe::Tokenizer::tiny())))
    }

    pub(crate) fn vocab_size(&self) -> usize {
        match &self.0 {
            #[cfg(any(not(feature = "hf-tokenizer"), test))]
            Backend::ByteBpe(t) => t.vocab_size(),
            #[cfg(feature = "hf-tokenizer")]
            Backend::Hf(t) => t.vocab_size,
        }
    }

    pub(crate) fn eos_ids(&self) -> &[u32] {
        match &self.0 {
            #[cfg(any(not(feature = "hf-tokenizer"), test))]
            Backend::ByteBpe(t) => t.eos_ids(),
            #[cfg(feature = "hf-tokenizer")]
            Backend::Hf(t) => &t.eos_ids,
        }
    }

    pub(crate) fn extra_eos_ids(&self) -> &[u32] {
        match &self.0 {
            #[cfg(any(not(feature = "hf-tokenizer"), test))]
            Backend::ByteBpe(_) => &[],
            #[cfg(feature = "hf-tokenizer")]
            Backend::Hf(t) => &t.extra_eos_ids,
        }
    }

    pub(crate) fn token_id(&self, token: &str) -> Option<u32> {
        match &self.0 {
            #[cfg(any(not(feature = "hf-tokenizer"), test))]
            Backend::ByteBpe(t) => t.token_id(token),
            #[cfg(feature = "hf-tokenizer")]
            Backend::Hf(t) => t.token_id(token),
        }
    }

    /// Decoded bytes of one vocabulary entry, for the constrained-decoding
    /// token trie (G2). Special tokens keep their literal text; callers mark
    /// them with llguidance's special-token marker themselves.
    #[allow(dead_code)] // grammar-feature wiring only
    pub(crate) fn token_bytes(&self, id: u32) -> Vec<u8> {
        match &self.0 {
            #[cfg(any(not(feature = "hf-tokenizer"), test))]
            Backend::ByteBpe(t) => t.decode_token_bytes(id),
            #[cfg(feature = "hf-tokenizer")]
            Backend::Hf(t) => t.token_bytes(id),
        }
    }

    #[allow(dead_code)] // grammar-feature wiring only
    pub(crate) fn is_special(&self, id: u32) -> bool {
        match &self.0 {
            #[cfg(any(not(feature = "hf-tokenizer"), test))]
            Backend::ByteBpe(t) => t.is_special(id),
            #[cfg(feature = "hf-tokenizer")]
            Backend::Hf(t) => t.special.contains(&id),
        }
    }

    pub(crate) fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        match &self.0 {
            #[cfg(any(not(feature = "hf-tokenizer"), test))]
            Backend::ByteBpe(t) => Ok(t.encode(text)),
            #[cfg(feature = "hf-tokenizer")]
            Backend::Hf(t) => t.encode(text),
        }
    }

    /// Display text for logprobs/diagnostics; generation uses a stream to
    /// avoid decoding context-dependent pieces as standalone strings.
    pub(crate) fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        match &self.0 {
            #[cfg(any(not(feature = "hf-tokenizer"), test))]
            Backend::ByteBpe(t) => t.decode(ids, skip_special),
            #[cfg(feature = "hf-tokenizer")]
            Backend::Hf(t) => t.decode(ids, skip_special).unwrap_or_default(),
        }
    }

    pub(crate) fn stream(&self) -> Stream<'_> {
        Stream(match &self.0 {
            #[cfg(any(not(feature = "hf-tokenizer"), test))]
            Backend::ByteBpe(t) => StreamBackend::ByteBpe(t),
            #[cfg(feature = "hf-tokenizer")]
            Backend::Hf(t) => StreamBackend::Hf(hf::Stream::new(t)),
        })
    }
}

pub(crate) struct Stream<'a>(StreamBackend<'a>);

enum StreamBackend<'a> {
    #[cfg(any(not(feature = "hf-tokenizer"), test))]
    ByteBpe(&'a byte_bpe::Tokenizer),
    #[cfg(feature = "hf-tokenizer")]
    Hf(hf::Stream<'a>),
}

impl Stream<'_> {
    pub(crate) fn push(&mut self, id: u32) -> Result<Vec<u8>, String> {
        match &mut self.0 {
            #[cfg(any(not(feature = "hf-tokenizer"), test))]
            StreamBackend::ByteBpe(t) => Ok(if t.is_special(id) {
                Vec::new()
            } else {
                t.decode_token_bytes(id)
            }),
            #[cfg(feature = "hf-tokenizer")]
            StreamBackend::Hf(s) => s.push(id).map(String::into_bytes),
        }
    }

    /// Flush undecoded text at a reasoning boundary or end of generation.
    pub(crate) fn flush(&mut self) -> Result<Vec<u8>, String> {
        match &mut self.0 {
            #[cfg(any(not(feature = "hf-tokenizer"), test))]
            StreamBackend::ByteBpe(_) => Ok(Vec::new()),
            #[cfg(feature = "hf-tokenizer")]
            StreamBackend::Hf(s) => s.flush().map(String::into_bytes),
        }
    }
}
