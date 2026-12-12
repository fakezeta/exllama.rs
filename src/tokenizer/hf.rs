//! Hugging Face pipeline with local checkpoint sidecar metadata.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use tokenizers::{PostProcessorWrapper, Tokenizer as HfTokenizer};

use crate::json::{self, Json};

struct ExtraToken {
    text: String,
    id: u32,
}

pub(super) struct Tokenizer {
    inner: HfTokenizer,
    missing: Vec<ExtraToken>,
    literals: HashMap<u32, String>,
    pub(super) special: HashSet<u32>,
    pub(super) vocab_size: usize,
    pub(super) eos_ids: Vec<u32>,
    pub(super) extra_eos_ids: Vec<u32>,
}

fn sidecar(dir: &Path, file: &str) -> Result<Json, String> {
    let path = dir.join(file);
    match std::fs::read_to_string(&path) {
        Ok(raw) => json::parse(&raw).map_err(|e| format!("parse {}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Json::Null),
        Err(e) => Err(format!("read {}: {e}", path.display())),
    }
}

impl Tokenizer {
    pub(super) fn load(path: &str) -> Result<Self, String> {
        let mut inner = HfTokenizer::from_file(path).map_err(|e| format!("load {path}: {e}"))?;
        // Prompt construction owns special tokens and context limits, not the
        // tokenizer file's training post-processor, padding or truncation.
        inner.with_post_processor(None::<PostProcessorWrapper>);
        inner.with_padding(None);
        inner.with_truncation(None).map_err(|e| e.to_string())?;
        // HF's flag means *split* special tokens instead of recognizing them.
        // Preserve the server's literal special-token behavior in all prompts.
        inner.set_encode_special_tokens(false);

        let dir = Path::new(path).parent().unwrap_or_else(|| Path::new("."));
        let cfg = sidecar(dir, "tokenizer_config.json")?;
        let generation = sidecar(dir, "generation_config.json")?;
        let added = sidecar(dir, "added_tokens.json")?;
        let vocab = inner.get_vocab(true);
        let mut t = Self {
            vocab_size: vocab.values().max().map_or(0, |id| *id as usize + 1),
            special: inner
                .get_added_tokens_decoder()
                .into_iter()
                .filter_map(|(id, tok)| tok.special.then_some(id))
                .collect(),
            inner,
            missing: Vec::new(),
            literals: HashMap::new(),
            eos_ids: Vec::new(),
            extra_eos_ids: Vec::new(),
        };
        let mut configured_tokens = HashSet::new();
        if let Some(entries) = cfg.get("added_tokens_decoder").and_then(Json::as_object) {
            for (id, entry) in entries {
                if let (Ok(id), Some(text)) = (
                    id.parse::<u32>(),
                    entry.get("content").and_then(Json::as_str),
                ) {
                    configured_tokens.insert(text);
                    t.add_extra(
                        text,
                        id,
                        entry
                            .get("special")
                            .and_then(Json::as_bool)
                            .unwrap_or(false),
                    )?;
                }
            }
        }
        if let Some(entries) = added.as_object() {
            for (text, id) in entries {
                if configured_tokens.contains(text.as_str()) {
                    continue;
                }
                if let Some(id) = id.as_u64().and_then(|n| u32::try_from(n).ok()) {
                    t.add_extra(text, id, true)?;
                }
            }
        }
        // Longest match wins if two sidecar entries begin at the same offset.
        t.missing
            .sort_by_key(|token| std::cmp::Reverse(token.text.len()));
        let cfg_eos = cfg
            .get("eos_token")
            .and_then(|v| {
                v.as_str()
                    .or_else(|| v.get("content").and_then(Json::as_str))
            })
            .and_then(|s| t.token_id(s));
        t.extra_eos_ids.extend(cfg_eos);
        if let Some(ids) = generation.get("eos_token_id") {
            for id in ids
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or_else(|| std::slice::from_ref(ids))
            {
                if let Some(id) = id.as_u64().and_then(|n| u32::try_from(n).ok()) {
                    t.extra_eos_ids.push(id);
                }
            }
        }
        t.eos_ids.extend(
            cfg_eos
                .or_else(|| t.token_id("<|im_end|>"))
                .or_else(|| t.token_id("<|endoftext|>")),
        );
        Ok(t)
    }

    fn add_extra(&mut self, text: &str, id: u32, special: bool) -> Result<(), String> {
        if text.is_empty() {
            return Ok(());
        }
        if let Some(existing) = self.token_id(text) {
            // tokenizer.json (or the higher-priority tokenizer_config.json)
            // owns an already-known token's ID.
            if special && existing == id {
                self.special.insert(id);
            }
            return Ok(());
        }
        if self.inner.id_to_token(id).is_some() || self.literals.contains_key(&id) {
            return Err(format!(
                "sidecar token {text:?} conflicts with tokenizer ID {id}"
            ));
        }
        // HF's add_tokens assigns IDs itself. Match missing sidecar pieces
        // literally instead, so sparse checkpoint IDs are never renumbered.
        self.missing.push(ExtraToken {
            text: text.into(),
            id,
        });
        self.literals.insert(id, text.into());
        if special {
            self.special.insert(id);
        }
        self.vocab_size = self.vocab_size.max(id as usize + 1);
        Ok(())
    }

    pub(super) fn token_id(&self, text: &str) -> Option<u32> {
        self.inner
            .token_to_id(text)
            .or_else(|| self.missing.iter().find(|t| t.text == text).map(|t| t.id))
    }

    pub(super) fn encode(&self, mut text: &str) -> Result<Vec<u32>, String> {
        let mut ids = Vec::new();
        let base = |text: &str, ids: &mut Vec<u32>| -> Result<(), String> {
            if !text.is_empty() {
                ids.extend_from_slice(
                    self.inner
                        .encode(text, false)
                        .map_err(|e| format!("tokenizer encode: {e}"))?
                        .get_ids(),
                );
            }
            Ok(())
        };
        while let Some((pos, token)) = self
            .missing
            .iter()
            .filter_map(|t| text.find(&t.text).map(|i| (i, t)))
            .min_by_key(|(i, _)| *i)
        {
            base(&text[..pos], &mut ids)?;
            ids.push(token.id);
            text = &text[pos + token.text.len()..];
        }
        base(text, &mut ids)?;
        Ok(ids)
    }

    pub(super) fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String, String> {
        let mut out = String::new();
        let mut span = Vec::new();
        for &id in ids {
            if skip_special && self.special.contains(&id) {
                continue;
            }
            if let Some(text) = self.literals.get(&id) {
                out.push_str(&self.decode_base(&span)?);
                span.clear();
                out.push_str(text);
            } else {
                span.push(id);
            }
        }
        out.push_str(&self.decode_base(&span)?);
        Ok(out)
    }

    /// Raw bytes of one vocabulary entry, for the constrained-decoding
    /// token trie (G2). Sidecar literals decode directly; base tokens go
    /// through the incremental decoder with no pending prefix.
    pub(super) fn token_bytes(&self, id: u32) -> Vec<u8> {
        if let Some(text) = self.literals.get(&id) {
            return text.as_bytes().to_vec();
        }
        self.decode_base(&[id])
            .map(String::into_bytes)
            .unwrap_or_default()
    }

    fn decode_base(&self, ids: &[u32]) -> Result<String, String> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        self.inner
            .decode(ids, false)
            .map_err(|e| format!("tokenizer decode: {e}"))
    }
}

pub(super) struct Stream<'a> {
    tokenizer: &'a Tokenizer,
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}

impl<'a> Stream<'a> {
    pub(super) fn new(tokenizer: &'a Tokenizer) -> Self {
        Self {
            tokenizer,
            ids: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
        }
    }

    pub(super) fn push(&mut self, id: u32) -> Result<String, String> {
        if self.tokenizer.special.contains(&id) {
            return Ok(String::new());
        }
        if let Some(text) = self.tokenizer.literals.get(&id) {
            let mut out = self.flush()?;
            out.push_str(text);
            return Ok(out);
        }
        match self.step(vec![id]) {
            Err(err) if err.is::<tokenizers::DecodeStreamError>() => {
                // A malformed byte-fallback run can rewrite a valid prefix
                // (e.g. "é" + an incomplete lead byte). It is too late to
                // retract emitted text; decode just the pending IDs afresh.
                let pending = self.ids.split_off(self.prefix_index);
                self.clear();
                self.step(pending)
            }
            result => result,
        }
        .map(Option::unwrap_or_default)
        .map_err(|_| "tokenizer could not incrementally decode output".into())
    }

    fn step(&mut self, ids: Vec<u32>) -> tokenizers::Result<Option<String>> {
        // Same algorithm as HF DecodeStream, retaining the state so we can
        // flush its undecoded suffix at end-of-generation.
        tokenizers::step_decode_stream(
            &self.tokenizer.inner,
            ids,
            false,
            &mut self.ids,
            &mut self.prefix,
            &mut self.prefix_index,
        )
    }

    pub(super) fn flush(&mut self) -> Result<String, String> {
        let out = self.tokenizer.decode_base(&self.ids)?;
        let suffix = match out.strip_prefix(&self.prefix) {
            Some(suffix) => suffix.to_owned(),
            None => self.tokenizer.decode_base(&self.ids[self.prefix_index..])?,
        };
        self.clear();
        Ok(suffix)
    }

    fn clear(&mut self) {
        self.ids.clear();
        self.prefix.clear();
        self.prefix_index = 0;
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::TempDir;
    use crate::tokenizer::Tokenizer;
    use std::fs;

    fn fixture(dir: &TempDir, json: &str) -> Tokenizer {
        let path = dir.0.join("tokenizer.json");
        fs::write(&path, json).unwrap();
        Tokenizer::load(path.to_str().unwrap()).unwrap()
    }

    #[test]
    fn unigram_normalizes_and_decodes_metaspace_in_context() {
        let t = fixture(
            &TempDir::new(),
            r#"{
            "model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0],["▁café",-1],["▁",-5],["café",-5]]},
            "normalizer":{"type":"NFC"},
            "pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true},
            "decoder":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true},
            "truncation":{"direction":"Right","max_length":1,"strategy":"LongestFirst","stride":0},
            "padding":{"strategy":{"Fixed":8},"direction":"Right","pad_to_multiple_of":null,"pad_id":0,"pad_type_id":0,"pad_token":"<unk>"},
            "post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<unk>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[],"special_tokens":{"<unk>":{"id":"<unk>","ids":[0],"tokens":["<unk>"]}}}
        }"#,
        );
        assert_eq!(t.encode("cafe\u{301} café").unwrap(), [1, 1]);
        assert_eq!(t.decode(&[1, 1], false), "café café");
        let mut stream = t.stream();
        assert_eq!(stream.push(1).unwrap(), "café".as_bytes());
        assert_eq!(stream.push(1).unwrap(), " café".as_bytes());
        assert!(stream.flush().unwrap().is_empty());
    }

    #[test]
    fn stream_buffers_partial_utf8_and_flushes_incomplete_tail() {
        let t = fixture(
            &TempDir::new(),
            r#"{
            "model":{"type":"BPE","vocab":{"<0xC3>":0,"<0xA9>":1,"a":2},"merges":[],"byte_fallback":true},
            "decoder":{"type":"ByteFallback"}
        }"#,
        );
        let mut stream = t.stream();
        assert!(stream.push(0).unwrap().is_empty());
        assert_eq!(stream.push(1).unwrap(), "é".as_bytes());
        assert!(stream.push(0).unwrap().is_empty());
        assert_eq!(stream.flush().unwrap(), "�".as_bytes());
        assert!(stream.flush().unwrap().is_empty());
        assert!(stream.push(0).unwrap().is_empty());
        assert_eq!(stream.push(1).unwrap(), "é".as_bytes());
        assert!(stream.push(0).unwrap().is_empty());
        assert_eq!(stream.push(2).unwrap(), "�a".as_bytes());
    }

    #[test]
    fn sidecar_tokens_keep_checkpoint_ids_and_eos_metadata() {
        let dir = TempDir::new();
        fs::write(dir.0.join("tokenizer_config.json"), r#"{"eos_token":{"content":"<eos>"},"added_tokens_decoder":{"100":{"content":"<eos>","special":true},"101":{"content":"<lit>","special":false}}}"#).unwrap();
        fs::write(
            dir.0.join("added_tokens.json"),
            r#"{"<eos>":100,"<lit>":101,"<legacy>":200}"#,
        )
        .unwrap();
        fs::write(
            dir.0.join("generation_config.json"),
            r#"{"eos_token_id":[200,100]}"#,
        )
        .unwrap();
        let t = fixture(
            &dir,
            r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"decoder":{"type":"Fuse"}}"#,
        );
        let ids = t.encode("a<legacy><eos><lit>b").unwrap();
        assert_eq!(ids, [0, 200, 100, 101, 1]);
        assert_eq!(t.vocab_size(), 201);
        assert_eq!(t.eos_ids(), [100]);
        assert_eq!(t.extra_eos_ids(), [100, 200, 100]);
        assert_eq!(t.decode(&ids, false), "a<legacy><eos><lit>b");
        assert_eq!(t.decode(&ids, true), "a<lit>b");
        let mut stream = t.stream();
        let mut text = Vec::new();
        for id in ids {
            text.extend(stream.push(id).unwrap());
        }
        text.extend(stream.flush().unwrap());
        assert_eq!(text, b"a<lit>b");
    }

    #[test]
    #[ignore = "requires public tokenizer files; see docs/testing.md"]
    fn real_tokenizer_parity() {
        let root = std::path::PathBuf::from(
            std::env::var_os("EXLLAMA_TOKENIZER_FIXTURES").expect("set EXLLAMA_TOKENIZER_FIXTURES"),
        );
        let prompts = [
            "Hello, world!",
            "Cafe\u{301} — café\n東京 😀",
            "a  b\r\n\t العربية",
        ];
        let files: [(&str, [&[u32]; 3]); 2] = [
            (
                "qwen",
                [
                    &[9419, 11, 1814, 0],
                    &[34, 2492, 933, 1892, 50203, 198, 115197, 87209],
                    &[64, 220, 292, 317, 197, 171405],
                ],
            ),
            (
                "xlmr",
                [
                    &[35378, 4, 8999, 38],
                    &[61427, 292, 26216, 6, 22888, 21119],
                    &[10, 876, 15073],
                ],
            ),
        ];
        for (dir, expected) in files {
            let t =
                Tokenizer::load(root.join(dir).join("tokenizer.json").to_str().unwrap()).unwrap();
            for (prompt, ids) in prompts.into_iter().zip(expected) {
                assert_eq!(t.encode(prompt).unwrap(), ids, "{dir}: {prompt:?}");
                let mut stream = t.stream();
                let mut text = Vec::new();
                for &id in ids {
                    text.extend(stream.push(id).unwrap());
                }
                text.extend(stream.flush().unwrap());
                assert_eq!(text, t.decode(ids, true).as_bytes(), "{dir}: {prompt:?}");
            }
            if dir == "qwen" {
                assert_eq!(
                    t.encode("<|im_start|>assistant\n<think>hi</think><|im_end|>")
                        .unwrap(),
                    [248045, 74455, 198, 248068, 5834, 248069, 248046]
                );
                assert_eq!(t.encode("a<|audio_start|>b").unwrap(), [64, 248070, 65]);
            }
        }
    }
}
