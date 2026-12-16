//! GPT-2 style byte-level BPE built from GGUF tokenizer metadata.

use crate::gguf::Gguf;
use anyhow::{Context, anyhow, bail};
use std::collections::HashMap;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::normalizers::replace::ReplacePattern;
use tokenizers::normalizers::{Lowercase, NFKC, NFD, Replace, Sequence as NormalizerSequence, Strip, StripAccents};
use tokenizers::{AddedToken, NormalizedString, Normalizer, NormalizerWrapper, PreTokenizerWrapper, SplitDelimiterBehavior};

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN35` pre-tokenizer regex.
const QWEN35_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN2` pre-tokenizer regex (qwen3, qwen3moe, qwen3next).
const QWEN2_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_CHATGLM4` (GLM-4/5): digits in groups of up to 3.
const GLM4_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// MiniCPM5 first isolates groups of up to three digits, then applies the model's word split.
const MINICPM5_RE: [&str; 2] = [r"\p{N}{1,3}", r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"];

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM` (DeepSeek-V4): three splits applied one after another.
const JOYAI_RE: [&str; 3] = [
    r"\p{N}{1,3}",
    "[一-龥\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_FLINT`: digits in groups of three, CJK runs, then Llama-3-style words.
/// GPT-4o (o200k), used by Inkling 2: case-aware words with an optional contraction, digits in groups of three.
const GPT4O_RE: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const FLINT_RE: [&str; 3] = [
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_RAON` (KRAFTON Raon-1 mini): CJK runs, space-joined words, 3-digit groups, NFC normalized.
const RAON_RE: &str = " ?[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+| ?(?:(?:(?![\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}])\\p{L})\\p{M}*)+(?: (?:(?:(?![\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}])\\p{L})\\p{M}*)+)*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    eos: Vec<u32>,
    /// The BOS id when the GGUF asks for one at the start (`tokenizer.ggml.add_bos_token`).
    bos: Option<u32>,
    /// Control and user-defined tokens (types 3 and 4).
    special: Vec<bool>,
    /// Gemma 4 vocabulary: U+2581 for a space, `<0xXX>` for a byte.
    spm: bool,
    bytes: std::sync::OnceLock<Vec<Vec<u8>>>,
    gbytes: std::sync::OnceLock<std::sync::Arc<Vec<Vec<u8>>>>,
    /// Checkpoint-declared `engram_compressed_vocab_size`, if the file carries one.
    engram_compressed_vocab_size: Option<usize>,
}

/// The private-use sentinel of vLLM's Engram tokenizer compression pipeline: a token that is exactly one space
/// survives `Strip()` instead of collapsing to the empty string and merging with unrelated tokens.
pub const ENGRAM_SPACE_SENTINEL: &str = "\u{e000}";

/// The vLLM Engram tokenizer compression normalizer, in the exact documented order:
/// NFKC, NFD, strip accents, lowercase, collapse `[ \t\r\n]+` to one space, protect a lone space with a sentinel,
/// strip, restore the space.
pub fn engram_normalizer() -> anyhow::Result<NormalizerSequence> {
    let ws = Replace::new(ReplacePattern::Regex(r"[ \t\r\n]+".into()), " ").map_err(|e| anyhow!("{e}"))?;
    let lone_space = Replace::new(ReplacePattern::Regex(r"^ $".into()), ENGRAM_SPACE_SENTINEL).map_err(|e| anyhow!("{e}"))?;
    let restore = Replace::new(ENGRAM_SPACE_SENTINEL, " ").map_err(|e| anyhow!("{e}"))?;
    Ok(NormalizerSequence::new(vec![
        NormalizerWrapper::NFKC(NFKC),
        NormalizerWrapper::NFD(NFD),
        NormalizerWrapper::StripAccents(StripAccents),
        NormalizerWrapper::Lowercase(Lowercase),
        NormalizerWrapper::Replace(ws),
        NormalizerWrapper::Replace(lone_space),
        NormalizerWrapper::StripNormalizer(Strip::new(true, true)),
        NormalizerWrapper::Replace(restore),
    ]))
}

/// Normalize one token's text the way vLLM builds its Engram compressed token map.
pub fn normalize_engram_text(text: &str) -> String {
    let mut normalized = NormalizedString::from(text);
    engram_normalizer().expect("static Engram normalizer regexes compile").normalize(&mut normalized)
        .expect("Engram normalizer cannot fail on a UTF-8 string");
    normalized.get().to_string()
}

/// A checkpoint's Engram compressed tokenizer map: raw token id -> compressed id.
///
/// When the checkpoint supplies a stored `engram.token_map`, that stored map remains authoritative; this map is the
/// vLLM-compatible construction used by checkpoints that expect the tokenizer to build it (and to validate
/// `engram_compressed_vocab_size`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramTokenMap {
    lookup: Vec<u32>,
    compressed_vocab_size: usize,
}

impl EngramTokenMap {
    pub fn compressed_vocab_size(&self) -> usize { self.compressed_vocab_size }
    pub fn len(&self) -> usize { self.lookup.len() }
    pub fn is_empty(&self) -> bool { self.lookup.is_empty() }
    pub fn lookup(&self) -> &[u32] { &self.lookup }
    pub fn compress_token(&self, token_id: u32) -> Option<u32> { self.lookup.get(token_id as usize).copied() }

    /// Map raw token ids to compressed ids. An id outside the map is an error rather than silently rehashed.
    pub fn compress(&self, ids: &[u32]) -> anyhow::Result<Vec<u32>> {
        ids.iter().map(|&id| self.compress_token(id).ok_or_else(|| anyhow!("Engram token id {id} is outside the tokenizer map ({} tokens)", self.lookup.len()))).collect()
    }
}

/// The checkpoint-declared Engram compressed vocab size. GGUF files may store it unprefixed, under the model
/// architecture, or under `engram` / `ple`. This is shared with the Qwen4Exp PLE loader, which builds the tokenizer
/// compression map only when one of these keys declares it.
pub fn checkpoint_engram_compressed_vocab_size(g: &Gguf) -> Option<usize> {
    let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
    let keys = [
        format!("{arch}.engram_compressed_vocab_size"),
        "engram_compressed_vocab_size".to_string(),
        format!("{arch}.ple.compressed_vocab_size"),
        format!("{arch}.ple.engram_compressed_vocab_size"),
        format!("{arch}.engram.compressed_vocab_size"),
        format!("{arch}.engram.engram_compressed_vocab_size"),
        "engram.compressed_vocab_size".to_string(),
        "ple.compressed_vocab_size".to_string(),
        "ple.engram_compressed_vocab_size".to_string(),
        "tokenizer.ggml.engram_compressed_vocab_size".to_string(),
        "tokenizer.ggml.engram.compressed_vocab_size".to_string(),
        "tokenizer.ggml.ple.compressed_vocab_size".to_string(),
    ];
    keys.iter().find_map(|k| g.meta.get(k).and_then(|v| v.as_u64()).map(|v| v as usize))
}

fn engram_compressed_vocab_size(g: &Gguf) -> Option<usize> {
    checkpoint_engram_compressed_vocab_size(g)
}

fn build_engram_token_map(inner: &tokenizers::Tokenizer, expected: Option<usize>) -> anyhow::Result<EngramTokenMap> {
    let normalizer = engram_normalizer()?;
    let vocab_size = inner.get_vocab_size(true);
    let mut key_to_new: HashMap<String, u32> = HashMap::new();
    let mut lookup = vec![0u32; vocab_size];
    for id in 0..vocab_size as u32 {
        // Match vLLM's `backend.decode([token_id], skip_special_tokens=False)`; a partial UTF-8 token decodes to
        // U+FFFD and is keyed by its raw vocabulary string.
        let text = match inner.decode(&[id], false) {
            Ok(t) => t,
            Err(_) => inner.id_to_token(id).unwrap_or_default(),
        };
        let key = if text.contains('\u{fffd}') {
            inner.id_to_token(id).unwrap_or_default()
        } else {
            let mut normalized = NormalizedString::from(text.as_str());
            normalizer.normalize(&mut normalized).map_err(|e| anyhow!("Engram tokenizer normalization failed for token {id}: {e}"))?;
            let norm = normalized.get().to_string();
            if norm.is_empty() { text } else { norm }
        };
        let next = key_to_new.len() as u32;
        let new_id = *key_to_new.entry(key).or_insert(next);
        lookup[id as usize] = new_id;
    }
    let compressed_vocab_size = key_to_new.len();
    if let Some(want) = expected {
        if compressed_vocab_size != want {
            bail!(
                "Engram compressed vocab size mismatch: built {compressed_vocab_size} from the tokenizer, checkpoint expects {want}; every hash multiplier derives from it, so the Engram tables would be silently rehashed"
            );
        }
    }
    Ok(EngramTokenMap { lookup, compressed_vocab_size })
}

/// The BOS id when the GGUF asks for one at the start of a prompt.
fn add_bos(g: &Gguf) -> Option<u32> {
    let on = g.meta.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_u64()) == Some(1);
    on.then(|| g.meta.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32)).flatten()
}

/// GPT-2 byte-level BPE writes byte `b` as one printable char: itself for the printable ones, 256 + n for the n-th
/// other byte. This is its inverse.
fn gpt2_byte(c: char) -> Option<u8> {
    let printable = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let c = c as u32;
    if printable(c) { return Some(c as u8); }
    (0..256u32).filter(|&b| !printable(b)).nth(c.checked_sub(256)? as usize).map(|b| b as u8)
}

/// Drops merges whose parts or result are not in the vocab: `BPE::build` refuses them, llama.cpp loads them and never applies them.
/// The result is `a + b`, as the crate builds it with no `continuing_subword_prefix`.
fn known_merges(vocab: &HashMap<String, u32>, merges: Vec<(String, String)>) -> Vec<(String, String)> {
    let n = merges.len();
    let kept: Vec<_> = merges.into_iter()
        .filter(|(a, b)| vocab.contains_key(a) && vocab.contains_key(b) && vocab.contains_key(&format!("{a}{b}")))
        .collect();
    if kept.len() < n { crate::detail!("tokenizer: skipped {} merges with tokens not in the vocab", n - kept.len()); }
    kept
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> anyhow::Result<Tokenizer> {
        let model = g.get("tokenizer.ggml.model")?.as_str().unwrap_or("");
        if model == "gemma4" { return Self::gemma4(g); }
        if model != "gpt2" { bail!("unsupported tokenizer model '{model}'"); }
        let pre = g.get("tokenizer.ggml.pre")?.as_str().unwrap_or("");
        let res: &[&str] = match pre {
            "qwen35" | "qwen4" => &[QWEN35_RE], "qwen2" => &[QWEN2_RE], "joyai-llm" | "hy_v4" => &JOYAI_RE,
            "flint" => &FLINT_RE,
            "minicpm5" => &MINICPM5_RE, // tokenizer.ggml.pre, independent of general.architecture = minicpm5_moe
            "glm4" | "glm5" | "chatglm-bpe" => &[GLM4_RE],
            "inkling2" | "gigachat4" => &[GPT4O_RE],
            "raon" => &[RAON_RE],
            _ => bail!("unsupported pre-tokenizer '{pre}'"),
        };
        let strs = |k: &str| -> anyhow::Result<Vec<String>> {
            g.get(k)?.as_arr().with_context(|| format!("{k}: not an array"))?
                .iter().map(|v| v.as_str().map(str::to_string).with_context(|| format!("{k}: not a string"))).collect()
        };
        let tokens = strs("tokenizer.ggml.tokens")?;
        let merges = strs("tokenizer.ggml.merges")?
            .into_iter()
            .map(|m| m.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())).context("bad merge"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let merges = known_merges(&vocab, merges);
        // llama.cpp `qwen4`: the QWEN35 split, and a piece already in the vocabulary is one token (`ignore_merges`).
        let bpe = BPE::builder().vocab_and_merges(vocab, merges).ignore_merges(pre == "qwen4").build().map_err(|e| anyhow!("{e}"))?;

        let mut inner = tokenizers::Tokenizer::new(bpe);
        if pre == "raon" {
            inner.with_normalizer(Some(tokenizers::normalizers::unicode::NFC));
        }
        let mut pre_tok = Vec::new();
        for re in res {
            let split = Split::new(SplitPattern::Regex((*re).into()), SplitDelimiterBehavior::Isolated, false)
                .map_err(|e| anyhow!("{e}"))?;
            pre_tok.push(PreTokenizerWrapper::Split(split));
        }
        pre_tok.push(PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, false, false)));
        inner.with_pre_tokenizer(Some(Sequence::new(pre_tok)));
        inner.with_decoder(Some(ByteLevelDecoder::default()));

        let types = g.get("tokenizer.ggml.token_type")?.as_arr().context("token_type")?;
        let special: Vec<AddedToken> = types.iter().enumerate()
            .filter(|(_, t)| matches!(t.as_u64(), Some(3 | 4)))
            .map(|(i, _)| AddedToken::from(tokens[i].clone(), true))
            .collect();
        inner.add_special_tokens(&special);
        let special = types.iter().map(|t| matches!(t.as_u64(), Some(3 | 4))).collect();

        let mut eos: Vec<u32> = g.meta.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32).into_iter().collect();
        if let Some(a) = g.meta.get("tokenizer.ggml.eog_token_ids").and_then(|v| v.as_arr()) {
            for v in a { if let Some(id) = v.as_u64().map(|x| x as u32) && !eos.contains(&id) { eos.push(id); } }
        }
        for t in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = inner.token_to_id(t) && !eos.contains(&id) { eos.push(id); }
        }
        if pre == "inkling2" && let Some(id) = inner.token_to_id("<|content_model_end_sampling|>") && !eos.contains(&id) { eos.push(id); }
        // A GigaChat 4 reply ends with the turn separator.
        if pre == "gigachat4" && let Some(id) = inner.token_to_id("<|message_sep|>") && !eos.contains(&id) { eos.push(id); }
        if pre == "flint" {
            // llama.cpp treats these turn markers as end of generation for Flint.
            for t in ["<|user|>", "<|observation|>"] {
                if let Some(id) = inner.token_to_id(t) && !eos.contains(&id) { eos.push(id); }
            }
        }
        Ok(Tokenizer { inner, eos, bos: add_bos(g), special, spm: false, bytes: Default::default(), gbytes: Default::default(),
            engram_compressed_vocab_size: engram_compressed_vocab_size(g) })
    }

    /// Gemma 4: SPM-style BPE. Spaces become U+2581, merges run over each newline-free run of raw UTF-8, unknown bytes fall back to <0xXX>.
    fn gemma4(g: &Gguf) -> anyhow::Result<Tokenizer> {
        use tokenizers::decoders::{byte_fallback::ByteFallback, fuse::Fuse, sequence::Sequence as DSeq, DecoderWrapper};
        use tokenizers::normalizers::Replace;
        let tokens: Vec<String> = g.get("tokenizer.ggml.tokens")?.as_arr().context("tokens")?
            .iter().map(|v| v.as_str().map(str::to_string).context("token")).collect::<anyhow::Result<_>>()?;
        let merges = g.get("tokenizer.ggml.merges")?.as_arr().context("merges")?.iter()
            .map(|v| v.as_str().and_then(|m| m.split_once(' ')).map(|(a, b)| (a.to_string(), b.to_string())).context("bad merge"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let merges = known_merges(&vocab, merges);
        let bpe = BPE::builder().vocab_and_merges(vocab, merges).byte_fallback(true).unk_token("<unk>".into()).build().map_err(|e| anyhow!("{e}"))?;
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_normalizer(Some(Replace::new(" ", "\u{2581}").map_err(|e| anyhow!("{e}"))?));
        let split = Split::new(SplitPattern::Regex("[^\\n]+|[\\n]+".into()), SplitDelimiterBehavior::Isolated, false).map_err(|e| anyhow!("{e}"))?;
        inner.with_pre_tokenizer(Some(split));
        inner.with_decoder(Some(DSeq::new(vec![
            DecoderWrapper::Replace(tokenizers::normalizers::replace::Replace::new("\u{2581}", " ").map_err(|e| anyhow!("{e}"))?),
            DecoderWrapper::ByteFallback(ByteFallback::new()),
            DecoderWrapper::Fuse(Fuse::new()),
        ])));
        let types = g.get("tokenizer.ggml.token_type")?.as_arr().context("token_type")?;
        let special: Vec<AddedToken> = types.iter().enumerate()
            .filter(|(_, t)| matches!(t.as_u64(), Some(3 | 4)))
            .map(|(i, _)| AddedToken::from(tokens[i].clone(), true))
            .collect();
        inner.add_special_tokens(&special);
        let special = types.iter().map(|t| matches!(t.as_u64(), Some(3 | 4))).collect();
        let mut eos: Vec<u32> = g.meta.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32).into_iter().collect();
        for t in ["<turn|>", "<eos>"] {
            if let Some(id) = inner.token_to_id(t) && !eos.contains(&id) { eos.push(id); }
        }
        Ok(Tokenizer { inner, eos, bos: add_bos(g), special, spm: true, bytes: Default::default(), gbytes: Default::default(),
            engram_compressed_vocab_size: engram_compressed_vocab_size(g) })
    }

    /// The checkpoint's `engram_compressed_vocab_size`, when the GGUF declares one.
    pub fn engram_compressed_vocab_size(&self) -> Option<usize> { self.engram_compressed_vocab_size }

    /// Build vLLM's Engram compressed token map for the whole vocabulary and validate it against the checkpoint's
    /// `engram_compressed_vocab_size` when present. Finding the map does not alter ordinary tokenization.
    pub fn build_engram_token_map(&self) -> anyhow::Result<EngramTokenMap> {
        self.build_engram_token_map_with_expected(self.engram_compressed_vocab_size)
    }

    /// Build the Engram compressed token map and validate it against an explicit expected size (and the GGUF's
    /// declared size, when both are present).
    pub fn build_engram_token_map_with_expected(&self, expected: Option<usize>) -> anyhow::Result<EngramTokenMap> {
        let want = match (self.engram_compressed_vocab_size, expected) {
            (Some(meta), Some(arg)) => {
                if meta != arg { bail!("Engram compressed vocab size mismatch: GGUF declares {meta}, caller expects {arg}"); }
                Some(meta)
            }
            (Some(meta), None) => Some(meta),
            (None, Some(arg)) => Some(arg),
            (None, None) => None,
        };
        build_engram_token_map(&self.inner, want)
    }

    /// Normalize raw token ids through an Engram compressed token map.
    pub fn engram_compress_ids(&self, map: &EngramTokenMap, ids: &[u32]) -> anyhow::Result<Vec<u32>> {
        map.compress(ids)
    }

    /// Encode text and map the raw token ids through an Engram compressed token map.
    pub fn engram_compress_text(&self, map: &EngramTokenMap, text: &str) -> anyhow::Result<Vec<u32>> {
        let ids = self.encode(text)?;
        map.compress(&ids)
    }

    pub fn token_id(&self, t: &str) -> Option<u32> { self.inner.token_to_id(t) }

    pub fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        Ok(self.inner.encode(text, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec())
    }

    /// `encode` with the BOS token in front when `add_special` and the model asks for one (llama.cpp `/tokenize`).
    pub fn encode_special(&self, text: &str, add_special: bool) -> anyhow::Result<Vec<u32>> {
        let mut ids = self.encode(text)?;
        if add_special && let Some(b) = self.bos { ids.insert(0, b); }
        Ok(ids)
    }

    /// Whether `id` is a control or user-defined token (`<|im_end|>`, `<think>`).
    pub fn is_special(&self, id: u32) -> bool { self.special.get(id as usize).copied().unwrap_or(false) }

    /// The bytes token `id` stands for: its text for a special token, nothing for an id outside the vocabulary.
    /// A token may hold part of a UTF-8 character.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        let all = self.bytes.get_or_init(|| (0..self.vocab_size() as u32).map(|i| self.bytes_of(i)).collect());
        all.get(id as usize).map_or(&[], |b| b.as_slice())
    }

    /// The bytes of each token for a grammar: none for a special token, which a grammar never takes.
    pub fn grammar_bytes(&self) -> std::sync::Arc<Vec<Vec<u8>>> {
        self.gbytes.get_or_init(|| std::sync::Arc::new((0..self.vocab_size() as u32)
            .map(|i| if self.is_special(i) { vec![] } else { self.token_bytes(i).to_vec() }).collect())).clone()
    }

    fn bytes_of(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.inner.id_to_token(id) else { return vec![] };
        if self.is_special(id) { return t.into_bytes(); }
        if self.spm {
            if let Some(h) = t.strip_prefix("<0x").and_then(|h| h.strip_suffix('>')) && let Ok(b) = u8::from_str_radix(h, 16) { return vec![b]; }
            return t.replace('\u{2581}', " ").into_bytes();
        }
        // A char outside the byte map (an added non-special token) stands for itself.
        let mut out = vec![];
        for c in t.chars() {
            match gpt2_byte(c) { Some(b) => out.push(b), None => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()) }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> anyhow::Result<String> {
        self.inner.decode(ids, false).map_err(|e| anyhow!("{e}"))
    }

    pub fn eos_ids(&self) -> Vec<u32> { self.eos.clone() }

    pub fn vocab_size(&self) -> usize { self.inner.get_vocab_size(true) }
}

#[cfg(test)]
mod tests {
    #[test]
    fn gpt2_byte_map_is_the_inverse() {
        assert_eq!(super::gpt2_byte('a'), Some(b'a'));
        assert_eq!(super::gpt2_byte('\u{120}'), Some(b' '));  // Ġ
        assert_eq!(super::gpt2_byte('\u{10a}'), Some(b'\n'));  // Ċ
        assert_eq!(super::gpt2_byte('\u{100}'), Some(0));
        assert_eq!(super::gpt2_byte('\u{143}'), Some(173));  // the last of the 68 remapped bytes
        assert_eq!(super::gpt2_byte('\u{144}'), None);
    }

    #[test]
    fn merges_outside_the_vocab_are_dropped() {
        use tokenizers::Model;
        use tokenizers::models::bpe::BPE;
        let vocab: std::collections::HashMap<String, u32> =
            ["a", "b", "c", "ab", "abc"].iter().enumerate().map(|(i, t)| (t.to_string(), i as u32)).collect();
        let m = |a: &str, b: &str| (a.to_string(), b.to_string());
        let good = vec![m("a", "b"), m("ab", "c")];
        let mut all = good.clone();
        all.insert(1, m("b", "c"));  // "bc" is not in the vocab
        all.push(m("x", "a"));  // "x" is not in the vocab
        assert!(BPE::builder().vocab_and_merges(vocab.clone(), all.clone()).build().is_err());
        let kept = super::known_merges(&vocab, all);
        assert_eq!(kept, good);
        let ids = |merges| BPE::builder().vocab_and_merges(vocab.clone(), merges).build().unwrap()
            .tokenize("abcab").unwrap().into_iter().map(|t| t.id).collect::<Vec<_>>();
        assert_eq!(ids(kept), ids(good));
    }

    fn printable_gpt2(b: u32) -> bool {
        (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b)
    }

    fn gpt2_bytes(bytes: &[u8]) -> String {
        let mut out = String::new();
        for &b in bytes {
            if printable_gpt2(b as u32) {
                out.push(b as char);
            } else {
                let rank = (0..b as u32).filter(|&x| !printable_gpt2(x)).count();
                out.push(char::from_u32(256 + rank as u32).unwrap());
            }
        }
        out
    }

    fn gpt2_token(text: &str) -> String { gpt2_bytes(text.as_bytes()) }

    fn tiny_byte_tokenizer(logical_tokens: &[String]) -> super::Tokenizer {
        let vocab: std::collections::HashMap<String, u32> = logical_tokens.iter().enumerate()
            .map(|(i, text)| (gpt2_token(text), i as u32)).collect();
        let bpe = tokenizers::models::bpe::BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap();
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        let n = inner.get_vocab_size(true);
        super::Tokenizer {
            inner,
            eos: vec![],
            bos: None,
            special: vec![false; n],
            spm: false,
            bytes: Default::default(),
            gbytes: Default::default(),
            engram_compressed_vocab_size: None,
        }
    }

    #[test]
    fn engram_normalization_matches_vllm_pipeline() {
        use super::normalize_engram_text;
        assert_eq!(normalize_engram_text("  HELLO\t\nWorld  "), "hello world");
        assert_eq!(normalize_engram_text("Café"), "cafe");
        assert_eq!(normalize_engram_text("Cafe\u{301}"), "cafe", "NFD accent stripping");
        assert_eq!(normalize_engram_text("ＡＢＣ１２３"), "abc123", "NFKC fullwidth folding");
        assert_eq!(normalize_engram_text("ﬁ"), "fi", "NFKC ligature folding");
        assert_eq!(normalize_engram_text("Grüße"), "gruße");
        assert_eq!(normalize_engram_text("a\t\r\nb   c"), "a b c");
        assert_eq!(normalize_engram_text(" "), " ", "a lone space survives via the sentinel");
        assert_eq!(normalize_engram_text(""), "");
        assert_eq!(normalize_engram_text("ǅ"), "dz", "NFKC + NFD + accent strip + lowercase");
    }

    #[test]
    fn engram_compression_map_collapses_normalized_tokens_and_validates_size() {
        let logical: Vec<String> = [
            "The", "the", "THE", " the", "  THE\t", " ",
            "Café", "Cafe\u{301}", "ＡＢＣ", "ﬁ", "hello   world\n", "HELLO WORLD", "a",
        ].iter().map(|s| s.to_string()).collect();
        let mut tok = tiny_byte_tokenizer(&logical);
        assert_eq!(tok.engram_compressed_vocab_size(), None);
        let map = tok.build_engram_token_map().unwrap();
        assert_eq!(map.compressed_vocab_size(), 7);
        assert_eq!(map.lookup(), &[0, 0, 0, 0, 0, 1, 2, 2, 3, 4, 5, 5, 6]);
        assert_eq!(tok.engram_compress_ids(&map, &[0, 2, 5, 7, 11]).unwrap(), vec![0, 0, 1, 2, 5]);

        // Declared metadata size: a mismatch is rejected rather than silently rehashing the tables.
        tok.engram_compressed_vocab_size = Some(7);
        assert!(tok.build_engram_token_map().is_ok());
        tok.engram_compressed_vocab_size = Some(5);
        let err = tok.build_engram_token_map().unwrap_err().to_string();
        assert!(err.contains("compressed vocab size mismatch") && err.contains("expects 5"), "{err}");
        tok.engram_compressed_vocab_size = None;
        let err = tok.build_engram_token_map_with_expected(Some(8)).unwrap_err().to_string();
        assert!(err.contains("built 7") && err.contains("expects 8"), "{err}");
        assert!(tok.build_engram_token_map_with_expected(Some(7)).is_ok());

        assert_eq!(map.compress_token(0), Some(0));
        assert_eq!(map.compress_token(999), None);
        assert!(map.compress(&[0, 999]).is_err());
    }

    #[test]
    fn partial_utf8_token_uses_raw_vocab_key() {
        // A single non-UTF-8 byte token decodes with U+FFFD and must be keyed by its raw vocabulary string.
        let partial = gpt2_bytes(&[0xC3]);
        let vocab: std::collections::HashMap<String, u32> = [
            (gpt2_token("a"), 0u32),
            (partial.clone(), 1u32),
        ].into_iter().collect();
        let bpe = tokenizers::models::bpe::BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap();
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        let n = inner.get_vocab_size(true);
        let tok = super::Tokenizer {
            inner, eos: vec![], bos: None, special: vec![false; n], spm: false,
            bytes: Default::default(), gbytes: Default::default(), engram_compressed_vocab_size: None,
        };
        let map = tok.build_engram_token_map().unwrap();
        assert_eq!(map.lookup().len(), 2);
        assert_ne!(map.compress_token(0), map.compress_token(1));
        assert!(map.compress_token(1).is_some());
    }
}