//! Direct CLI runner and Apple Silicon Metal benchmark for `inclusionAI/LLaDA3.0-Live`.
//!
//! Supports both real 22 GB checkpoints (`thinker/` + `talker/` + `router/`) and deterministic
//! synthetic weights (`tiny` for instant smoke checks, `canonical` for full 8B+1.4B Metal latency
//! profiling on local Apple Silicon hardware).

use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use tensa_llada3_live::{
    DUPLEX_CHUNK_SAMPLES, DecodeMode, DuplexTurnEvent, FullDuplexConfig, INPUT_SAMPLE_RATE,
    Llada3LiveBundle, Llada3TalkerRootConfig, Llada3ThinkerRootConfig, OUTPUT_SAMPLE_RATE,
    TalkerSamplingConfig, WeightPrecision,
};
use tensa_metal::MetalContext;

/// CLI precision selector for `LLaDA3.0-Live` weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Llada3PrecisionArg {
    /// Mixed Q4 (MoE / Thinker experts) + Q8 (dense / Talker) — balanced quality & VRAM (~8.6 GiB).
    Mixed,
    /// Full Q4 quantization across Thinker and Talker — fastest & lowest VRAM (~7.1 GiB).
    Q4,
    /// Unquantized BF16 reference precision (~22.1 GiB).
    Bf16,
}

impl From<Llada3PrecisionArg> for WeightPrecision {
    fn from(value: Llada3PrecisionArg) -> Self {
        match value {
            Llada3PrecisionArg::Mixed => Self::MixedQ4Q8,
            Llada3PrecisionArg::Q4 => Self::FullQ4,
            Llada3PrecisionArg::Bf16 => Self::Bf16,
        }
    }
}

/// CLI Thinker decode mode selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Llada3ModeArg {
    /// Standard autoregressive decode (recommended on Apple Silicon unified memory).
    Ar,
    /// BiKDA block-diffusion Self-Speculative decode.
    SelfSpec,
}

impl From<Llada3ModeArg> for DecodeMode {
    fn from(value: Llada3ModeArg) -> Self {
        match value {
            Llada3ModeArg::Ar => Self::Ar,
            Llada3ModeArg::SelfSpec => Self::SelfSpec,
        }
    }
}

/// Synthetic hardware benchmark size selector when running without downloaded checkpoint files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SyntheticScale {
    /// Minimal synthetic geometry (~few MiB) for fast end-to-end Metal pipeline verification.
    Tiny,
    /// Full canonical `LLaDA3.0-Live` geometry (7.9B MoE Thinker + 1.4B Talker + Code2Wav).
    Canonical,
}

/// Parameters for `tensa-ane llada3`.
#[derive(Debug, Clone)]
pub struct Llada3RunArgs {
    /// Local `inclusionAI/LLaDA3.0-Live` checkpoint directory (omitted when `--synthetic` is set).
    pub model_dir: Option<PathBuf>,
    /// Optional synthetic smoke/benchmark scale.
    pub synthetic: Option<SyntheticScale>,
    /// Weight storage precision.
    pub precision: Llada3PrecisionArg,
    /// Thinker decoding mode.
    pub mode: Llada3ModeArg,
    /// Optional input WAV file (16 kHz / 24 kHz / 48 kHz mono or multi-channel PCM16 / F32).
    pub input_wav: Option<PathBuf>,
    /// Output 24 kHz mono PCM16 WAV file path.
    pub output_wav: Option<PathBuf>,
    /// Number of 400 ms chunks to execute in synthetic / no-WAV mode.
    pub chunks: usize,
    /// Trailing silence 400 ms chunks appended after `--input-wav` to drain the spoken reply.
    pub tail_chunks: usize,
    /// Speaker voice ID from `talker/config.json`.
    pub speaker: String,
    /// Optional target language (`chinese` | `english`; omitted for bilingual auto).
    pub language: Option<String>,
    /// Optional system prompt override.
    pub system_prompt: Option<String>,
}

/// Returns `true` if `dir` has the canonical `inclusionAI/LLaDA3.0-Live` split layout
/// (`thinker/config.json` and `talker/config.json`).
#[must_use]
pub fn is_llada3_checkpoint_dir(dir: &Path) -> bool {
    dir.join("thinker/config.json").is_file() && dir.join("talker/config.json").is_file()
}

/// Executes an end-to-end `LLaDA3.0-Live` turn or synthetic Metal benchmark.
pub fn run_llada3(args: &Llada3RunArgs) -> Result<()> {
    let dev = Arc::new(MetalContext::new().context("failed to initialize Apple Metal device")?);
    let precision: WeightPrecision = args.precision.into();
    let decode_mode: DecodeMode = args.mode.into();

    let t_load = Instant::now();
    let (bundle, label) = match (args.model_dir.as_deref(), args.synthetic) {
        (Some(dir), None) => {
            if !is_llada3_checkpoint_dir(dir) {
                bail!(
                    "{} is not a valid inclusionAI/LLaDA3.0-Live directory \
                     (missing thinker/config.json and talker/config.json)",
                    dir.display()
                );
            }
            let b = Llada3LiveBundle::load_from_dir(Arc::clone(&dev), dir, precision)
                .with_context(|| format!("failed to load LLaDA3.0-Live from {}", dir.display()))?;
            (b, format!("checkpoint:{}", dir.display()))
        }
        (None, Some(scale)) => {
            let (thinker_cfg, talker_cfg, tag) = match scale {
                SyntheticScale::Tiny => (
                    Llada3ThinkerRootConfig::synthetic_tiny(),
                    Llada3TalkerRootConfig::synthetic_tiny(),
                    "synthetic:tiny",
                ),
                SyntheticScale::Canonical => (
                    Llada3ThinkerRootConfig::canonical_live_8b(),
                    Llada3TalkerRootConfig::canonical_live_talker(),
                    "synthetic:canonical-8b",
                ),
            };
            let b = Llada3LiveBundle::synthetic(
                Arc::clone(&dev),
                thinker_cfg,
                talker_cfg,
                precision,
                42,
            )
            .context("failed to construct synthetic LLaDA3.0-Live bundle")?;
            (b, tag.to_owned())
        }
        (Some(_), Some(_)) => {
            bail!("pass either <model_dir> or --synthetic <tiny|canonical>, not both");
        }
        (None, None) => {
            bail!(
                "missing <model_dir>: pass a local inclusionAI/LLaDA3.0-Live checkpoint directory \
                 or --synthetic tiny|canonical"
            );
        }
    };
    let load_s = t_load.elapsed().as_secs_f64();
    let mem_gib = (bundle.memory_bytes() as f64) / (1024.0 * 1024.0 * 1024.0);
    tracing::info!(
        source = %label,
        precision = ?precision,
        decode_mode = ?decode_mode,
        load_s = format_args!("{load_s:.2}"),
        mem_gib = format_args!("{mem_gib:.3}"),
        "LLaDA3.0-Live bundle loaded on Metal"
    );

    let mut session_cfg = FullDuplexConfig::default();
    session_cfg.decode_mode = decode_mode;
    session_cfg.speaker = args.speaker.clone();
    session_cfg.language = args.language.clone();
    session_cfg.system_prompt = args.system_prompt.clone();
    session_cfg.sampling = TalkerSamplingConfig::default();
    if matches!(args.synthetic, Some(SyntheticScale::Tiny)) {
        session_cfg.max_thinker_seq = 256;
        session_cfg.max_talker_seq = 128;
        session_cfg.auto_chatml_framing = false;
    }

    let t_sess = Instant::now();
    let mut session = bundle
        .create_session(session_cfg)
        .context("failed to initialize FullDuplexSession")?;
    let sess_ms = t_sess.elapsed().as_secs_f64() * 1000.0;

    let chunks: Vec<Vec<f32>> = if let Some(ref wav_path) = args.input_wav {
        let samples = read_wav_mono_16k(wav_path)?;
        let mut out: Vec<Vec<f32>> = samples
            .chunks(DUPLEX_CHUNK_SAMPLES)
            .map(|sl| {
                let mut buf = vec![0.0_f32; DUPLEX_CHUNK_SAMPLES];
                buf[..sl.len()].copy_from_slice(sl);
                buf
            })
            .collect();
        for _ in 0..args.tail_chunks {
            out.push(vec![0.0_f32; DUPLEX_CHUNK_SAMPLES]);
        }
        out
    } else {
        let n = args.chunks.max(1);
        (0..n)
            .map(|idx| {
                if idx == 0 {
                    (0..DUPLEX_CHUNK_SAMPLES)
                        .map(|i| {
                            0.08 * (2.0 * std::f32::consts::PI * 320.0 * (i as f32)
                                / (INPUT_SAMPLE_RATE as f32))
                                .sin()
                        })
                        .collect()
                } else {
                    vec![0.0_f32; DUPLEX_CHUNK_SAMPLES]
                }
            })
            .collect()
    };

    println!(
        "LLaDA3.0-Live ({label}) | precision={precision:?} mode={decode_mode:?} | \
         load={load_s:.2}s vram={mem_gib:.3} GiB | session_init={sess_ms:.1} ms | \
         chunks={}",
        chunks.len()
    );
    println!(
        "{:>5} {:>8} {:>9} {:>8} {:>9} {:>9} {:>6} {:>6}  text",
        "chunk", "AuT(ms)", "Thk(ms)", "Tlk(ms)", "C2W(ms)", "Cyc(ms)", "RTF", "frms"
    );

    let mut out_pcm_24k: Vec<f32> = Vec::new();
    let mut full_transcript = String::new();
    let mut total_cycle_ms = 0.0_f64;
    let mut counted_chunks = 0usize;

    for (idx, chunk) in chunks.iter().enumerate() {
        let events = session
            .step_audio_chunk_400ms(chunk)
            .with_context(|| format!("step_audio_chunk_400ms failed at chunk {idx}"))?;

        let mut chunk_text = String::new();
        let mut telemetry = None;
        for ev in events {
            match ev {
                DuplexTurnEvent::TextDelta { spoken_text, .. } => {
                    chunk_text.push_str(&spoken_text);
                    full_transcript.push_str(&spoken_text);
                }
                DuplexTurnEvent::AudioFrame { pcm_24k, .. } => {
                    out_pcm_24k.extend_from_slice(&pcm_24k);
                }
                DuplexTurnEvent::Telemetry(t) => telemetry = Some(t),
                DuplexTurnEvent::DelegationCall { payload } => {
                    tracing::info!(chunk = idx, payload = %payload, "delegation_call");
                }
                _ => {}
            }
        }
        if let Some(t) = telemetry {
            total_cycle_ms += t.cycle_ms;
            counted_chunks += 1;
            println!(
                "{:>5} {:>8.2} {:>9.2} {:>8.2} {:>9.2} {:>9.2} {:>5.2}x {:>6}  {}",
                t.chunk_index,
                t.aut_ms,
                t.thinker_ms,
                t.talker_ms,
                t.code2wav_ms,
                t.cycle_ms,
                t.rtf,
                t.frames_emitted,
                chunk_text.replace('\n', " ")
            );
        }
    }

    let avg_ms = if counted_chunks > 0 {
        total_cycle_ms / (counted_chunks as f64)
    } else {
        0.0
    };
    let out_secs = (out_pcm_24k.len() as f64) / (OUTPUT_SAMPLE_RATE as f64);
    println!(
        "\nSummary: avg_cycle={avg_ms:.2} ms (RTF {:.3}x, {:.2}x RT) | \
         audio_out={out_secs:.2}s ({} samples @ {OUTPUT_SAMPLE_RATE} Hz)",
        avg_ms / 400.0,
        if avg_ms > 0.0 { 400.0 / avg_ms } else { 0.0 },
        out_pcm_24k.len()
    );
    if !full_transcript.trim().is_empty() {
        println!("Transcript: {}", full_transcript.trim());
    }

    if let Some(ref out_path) = args.output_wav {
        write_wav_mono_pcm16(out_path, &out_pcm_24k, OUTPUT_SAMPLE_RATE as u32)?;
        println!("Saved 24 kHz WAV reply to {}", out_path.display());
    }

    Ok(())
}

/// Decodes a RIFF/WAVE PCM16 or IEEE-F32 file to mono 16 kHz FP32 samples.
pub fn read_wav_mono_16k(path: &Path) -> Result<Vec<f32>> {
    let raw = fs::read(path).with_context(|| format!("failed to read WAV {}", path.display()))?;
    if raw.len() < 44 || raw.get(0..4) != Some(b"RIFF") || raw.get(8..12) != Some(b"WAVE") {
        bail!("{} is not a valid RIFF/WAVE file", path.display());
    }

    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while let Some(hdr) = raw.get(pos..pos.saturating_add(8)) {
        let id = &hdr[0..4];
        let size = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(raw.len());
        if id == b"fmt " {
            let Some(fmt) = raw.get(body_start..body_start.saturating_add(16)) else {
                bail!("truncated fmt chunk in {}", path.display());
            };
            audio_format = u16::from_le_bytes([fmt[0], fmt[1]]);
            channels = u16::from_le_bytes([fmt[2], fmt[3]]);
            sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
            bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);
        } else if id == b"data" {
            data_slice = raw.get(body_start..body_end);
        }
        pos = body_end.saturating_add(size & 1);
    }

    let Some(data) = data_slice else {
        bail!("WAV {} missing data chunk", path.display());
    };
    if channels == 0 || channels > 8 || !(8_000..=96_000).contains(&sample_rate) {
        bail!(
            "unsupported WAV geometry in {}: channels={channels} sample_rate={sample_rate}",
            path.display()
        );
    }
    let ch = usize::from(channels);
    let mut mono = Vec::new();
    match (audio_format, bits_per_sample) {
        (1, 16) => {
            let stride = ch * 2;
            mono.reserve(data.len() / stride);
            for frame in data.chunks_exact(stride) {
                let mut acc = 0.0_f32;
                for sample in frame.as_chunks::<2>().0 {
                    acc += f32::from(i16::from_le_bytes(*sample)) / 32768.0;
                }
                mono.push(acc / (ch as f32));
            }
        }
        (3, 32) => {
            let stride = ch * 4;
            mono.reserve(data.len() / stride);
            for frame in data.chunks_exact(stride) {
                let mut acc = 0.0_f32;
                for sample in frame.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(*sample);
                    if !v.is_finite() {
                        bail!("WAV {} contains non-finite float sample", path.display());
                    }
                    acc += v;
                }
                mono.push(acc / (ch as f32));
            }
        }
        _ => bail!(
            "unsupported WAV encoding format={audio_format} bits={bits_per_sample} \
             (expected PCM16 or IEEE float32)"
        ),
    }

    if sample_rate as usize == INPUT_SAMPLE_RATE {
        return Ok(mono);
    }
    let out_len = ((mono.len() as f64) * (INPUT_SAMPLE_RATE as f64) / f64::from(sample_rate))
        .round() as usize;
    let ratio = f64::from(sample_rate) / (INPUT_SAMPLE_RATE as f64);
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = (i as f64) * ratio;
        let idx = src.floor() as usize;
        let frac = (src - idx as f64) as f32;
        let a = mono.get(idx).copied().unwrap_or(0.0);
        let b = mono.get(idx + 1).copied().unwrap_or(a);
        resampled.push(a + (b - a) * frac);
    }
    Ok(resampled)
}

/// Writes mono FP32 samples clamped to `[-1.0, 1.0]` as a standard RIFF/WAVE PCM16 file.
pub fn write_wav_mono_pcm16(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let data_bytes = u32::try_from(samples.len().saturating_mul(2))
        .context("WAV output exceeds 4 GiB RIFF limit")?;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&data_bytes.saturating_add(36).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate.saturating_mul(2)).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, buf).with_context(|| format!("failed to write WAV {}", path.display()))
}

#[cfg(test)]
mod tests {
    use uuid::Uuid;

    use super::*;

    #[test]
    fn test_is_llada3_checkpoint_dir_detection() -> Result<()> {
        let root = std::env::temp_dir().join(format!("tensa-ane-llada3-detect-{}", Uuid::new_v4()));
        fs::create_dir_all(root.join("thinker"))?;
        fs::create_dir_all(root.join("talker"))?;
        assert!(!is_llada3_checkpoint_dir(&root));

        fs::write(root.join("thinker/config.json"), b"{}")?;
        assert!(!is_llada3_checkpoint_dir(&root));

        fs::write(root.join("talker/config.json"), b"{}")?;
        assert!(is_llada3_checkpoint_dir(&root));

        let _ = fs::remove_dir_all(&root);
        Ok(())
    }

    #[test]
    fn test_wav_pcm16_roundtrip_16k() -> Result<()> {
        let path = std::env::temp_dir().join(format!("tensa-ane-wav-rt-{}.wav", Uuid::new_v4()));
        let orig: Vec<f32> = (0..320).map(|i| 0.5 * ((i as f32) * 0.1).sin()).collect();
        write_wav_mono_pcm16(&path, &orig, INPUT_SAMPLE_RATE as u32)?;
        let decoded = read_wav_mono_16k(&path)?;
        let _ = fs::remove_file(&path);

        assert_eq!(decoded.len(), orig.len());
        for (a, b) in orig.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 1e-3, "sample drift {a} vs {b}");
        }
        Ok(())
    }
}
