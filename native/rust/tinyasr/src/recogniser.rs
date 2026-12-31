//! The recogniser, without Python: one model's files, and what is said in a recording.

use tinyasr::{Files, Models, Transcription, Word, DEFAULT_BEAM, DEFAULT_CONTEXT_SCORE};

/// How much a text to listen for counts: upstream's weight for its most important kind of text.
const CONTEXT_WEIGHT: f32 = 2.0;

/// What was decoded at once: about a sentence.
pub type Piece = Vec<Word>;

/// 32-bit little-endian floats as samples; None where `bytes` are not a whole number of them.
pub fn samples_of(bytes: &[u8]) -> Option<Vec<f32>> {
    let (samples, rest) = bytes.as_chunks::<4>();
    rest.is_empty().then(|| {
        samples
            .iter()
            .map(|four| f32::from_le_bytes(*four))
            .collect()
    })
}

pub struct Recogniser {
    models: Models,
}

impl Recogniser {
    /// `asr`: a `.tzf` model, `vad`: Silero VAD's ONNX file, both as they are once decompressed.
    pub fn load(asr: &[u8], vad: &[u8], threads: usize) -> Result<Self, String> {
        let mut models = Models::load(Files { asr, vad })?;
        models.set_threads(threads);
        Ok(Self { models })
    }

    /// The languages the model hears, as its file names them.
    pub fn languages(&self) -> Vec<String> {
        self.models.langs().into_iter().map(String::from).collect()
    }

    /// What is said in `samples` (16 kHz mono) in `language`, one of [`Self::languages`]. `context`:
    /// text whose rarer words it listens for; "" for none.
    pub fn transcribe(
        &self,
        samples: &[f32],
        language: &str,
        context: &str,
    ) -> Result<Vec<Piece>, String> {
        let mut heard = Transcription::new(&self.models, language, DEFAULT_BEAM)?;
        heard.set_context(&[(context, CONTEXT_WEIGHT)], DEFAULT_CONTEXT_SCORE);
        heard.push(samples);
        heard.finish();
        Ok(heard.collect())
    }
}
