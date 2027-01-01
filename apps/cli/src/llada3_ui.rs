//! Built-in self-contained `LLaDA3.0-Live` Full-Duplex Speech-to-Speech workbench adapter
//! (`/studio/ext/llada3`) for `tensa-ane serve`.
//!
//! Because published `tensa-studio` crates do not bundle compiled React assets on crates.io, this
//! adapter mounts an out-of-the-box browser UI directly speaking `tensa-server-builtins`'s
//! `WS /v1/realtime/llada3` and `POST /v1/realtime/llada3/wav` endpoints, while also registering
//! a `StudioPanelDescriptor` when full Tensa Studio is supplied via `--studio-dir`.

use crate::llada3_ws::{Llada3WsState, llada3_canonical_router};
use axum::{
    Router,
    response::{Html, Redirect},
    routing::get,
};
use tensa_llada3_live::{DecodeMode, WeightPrecision};
use tensa_server::host::{
    AdapterRegistration, CapabilityGroup, HostError, HostRegistrationContext, ModelAdapter,
    StudioPanelDescriptor,
};

const WORKBENCH_HTML: &str = r##"<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>tensa-ane · LLaDA3.0-Live Full-Duplex Workbench</title>
<style>
  :root {
    --bg: #0b0e14; --panel: #131822; --panel-2: #192130; --border: #263247;
    --text: #e6edf3; --muted: #8b9bb4; --accent: #58a6ff; --ok: #3fb950;
    --warn: #d29922; --err: #f85149; --purple: #bc8cff;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 20px; display: grid; gap: 16px; }
  .header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px 20px;
  }
  .title { font-size: 18px; font-weight: 700; display: flex; align-items: center; gap: 10px; }
  .badge {
    font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 999px;
    background: var(--panel-2); border: 1px solid var(--border); color: var(--muted);
  }
  .badge.ok { color: var(--ok); border-color: rgba(63,185,80,.4); background: rgba(63,185,80,.12); }
  .badge.warn { color: var(--warn); border-color: rgba(210,153,34,.4); background: rgba(210,153,34,.12); }
  .badge.live { color: var(--accent); border-color: rgba(88,166,255,.45); background: rgba(88,166,255,.14); }
  .badge.err { color: var(--err); border-color: rgba(248,81,73,.45); background: rgba(248,81,73,.14); }
  .grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
    display: flex; flex-direction: column; gap: 12px;
  }
  .card h3 { margin: 0; font-size: 14px; font-weight: 600; color: #c9d5e6; letter-spacing: .02em; }
  .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  label.field { display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); flex: 1; min-width: 130px; }
  select, input[type="text"], textarea {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font: inherit; font-size: 13px;
  }
  textarea { min-height: 68px; resize: vertical; }
  button {
    border: 1px solid var(--border); background: var(--panel-2); color: var(--text);
    border-radius: 8px; padding: 8px 14px; font: inherit; font-size: 13px; font-weight: 600;
    cursor: pointer; transition: .12s ease;
  }
  button:hover:not(:disabled) { border-color: var(--accent); color: #fff; }
  button:disabled { opacity: .45; cursor: not-allowed; }
  button.primary { background: #1f6feb; border-color: #388bfd; color: #fff; }
  button.primary:hover:not(:disabled) { background: #388bfd; }
  button.danger { background: rgba(248,81,73,.16); border-color: rgba(248,81,73,.5); color: #ff9492; }
  button.warn { background: rgba(210,153,34,.16); border-color: rgba(210,153,34,.5); color: #f2cc60; }
  .metrics {
    display: grid; grid-template-columns: repeat(6, minmax(80px, 1fr)); gap: 8px;
  }
  @media (max-width: 720px) { .metrics { grid-template-columns: repeat(3, 1fr); } }
  .metric {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px;
  }
  .metric .k { font-size: 11px; color: var(--muted); }
  .metric .v { font-size: 15px; font-weight: 700; font-variant-numeric: tabular-nums; margin-top: 2px; }
  .log {
    background: #090c12; border: 1px solid var(--border); border-radius: 8px; padding: 12px;
    height: 260px; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px; white-space: pre-wrap; word-break: break-word;
  }
  .transcript {
    background: #0d131d; border: 1px solid var(--border); border-radius: 8px; padding: 12px;
    min-height: 110px; max-height: 220px; overflow-y: auto; font-size: 14px; white-space: pre-wrap;
  }
  .muted { color: var(--muted); font-size: 12px; }
  a { color: var(--accent); text-decoration: none; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <div class="title">
        <span>LLaDA3.0-Live Full-Duplex Speech-to-Speech</span>
        <span id="connBadge" class="badge">Disconnected</span>
        <span id="stateBadge" class="badge">State: Idle</span>
      </div>
      <div class="muted" id="metaLine">Powered by tensa-ane · WS /v1/realtime/llada3 &amp; POST /v1/realtime/llada3/wav</div>
    </div>
    <div class="row">
      <a class="badge" href="/v1/runtime/status" target="_blank">/v1/runtime/status</a>
      <a class="badge" href="/studio/ext/ane" target="_blank">/studio/ext/ane</a>
    </div>
  </div>

  <div class="metrics">
    <div class="metric"><div class="k">AuT Enc</div><div class="v" id="mAut">-</div></div>
    <div class="metric"><div class="k">Thinker</div><div class="v" id="mThinker">-</div></div>
    <div class="metric"><div class="k">Talker</div><div class="v" id="mTalker">-</div></div>
    <div class="metric"><div class="k">Code2Wav</div><div class="v" id="mC2w">-</div></div>
    <div class="metric"><div class="k">400ms Cycle</div><div class="v" id="mCycle">-</div></div>
    <div class="metric"><div class="k">RTF</div><div class="v" id="mRtf">-</div></div>
  </div>

  <div class="grid">
    <div class="card">
      <h3>Live Full-Duplex Microphone (16 kHz In · 24 kHz Out)</h3>
      <div class="row">
        <label class="field">Speaker
          <select id="speakerSel"><option value="llada_female">llada_female</option></select>
        </label>
        <label class="field">Language
          <select id="langSel">
            <option value="auto">auto (bilingual)</option>
            <option value="chinese">chinese</option>
            <option value="english">english</option>
          </select>
        </label>
        <label class="field">Decode Mode
          <select id="modeSel">
            <option value="ar">ar</option>
            <option value="self_spec">self_spec</option>
          </select>
        </label>
      </div>
      <label class="field">System Prompt (optional override)
        <textarea id="sysPrompt" placeholder="Leave blank for model default duplex system prompt...">你是一个实时全双工语音助手，能够在说话时持续聆听，区分用户的简短附和与真正打断，并在被打断时停止当前回答、听取新的要求。

你叫“LLaDA-Live”，也可以称为“LLaDA”，是蚂蚁集团打造的人工智能助手。

回复使用自然连贯的口语表达，不使用换行、编号列表、markdown 等特殊格式符号。直接回答用户的问题，不要使用委派或让用户等待后台查询。</textarea>
      </label>
      <div class="row">
        <button id="btnStart" class="primary">Start Live Mic</button>
        <button id="btnStop" class="danger" disabled>Stop</button>
        <button id="btnBarge" class="warn" disabled>Barge-In (打断)</button>
        <button id="btnClear">Clear Log</button>
        <label style="font-size:12px;color:var(--muted);display:inline-flex;align-items:center;gap:4px"><input id="chkNoiseGate" type="checkbox" checked /> 静音降噪门</label>
        <label style="font-size:12px;color:var(--muted);display:inline-flex;align-items:center;gap:4px"><input id="chkEchoGuard" type="checkbox" /> 防外放自打断</label>
        <label style="font-size:12px;color:var(--muted);display:inline-flex;align-items:center;gap:4px"><input id="chkAec" type="checkbox" /> AEC</label>
      </div>
      <div>
        <div class="muted" style="margin-bottom:4px">Spoken Transcript</div>
        <div id="transcript" class="transcript"></div>
      </div>
      <div class="row">
        <input id="delegationInput" type="text" style="flex:1" placeholder="Inject asynchronous delegation feedback text..." />
        <button id="btnDelegation" disabled>Send Delegation</button>
      </div>
    </div>

    <div class="card">
      <h3>WAV Clip Test (POST /v1/realtime/llada3/wav)</h3>
      <div class="muted">Upload a 16 kHz / 24 kHz / 48 kHz PCM16 WAV file (or generate a silent/tone probe clip) to run an offline full-duplex turn without a microphone.</div>
      <div class="row">
        <input id="wavFile" type="file" accept=".wav,audio/wav" />
      </div>
      <div class="row">
        <button id="btnRunWav" class="primary">Run Uploaded WAV</button>
        <button id="btnRunProbe">Run 1.2s Probe WAV</button>
      </div>
      <audio id="wavPlayer" controls style="width:100%"></audio>
      <div id="wavSummary" class="muted"></div>
      <div>
        <div class="muted" style="margin-bottom:4px">Protocol &amp; Telemetry Events</div>
        <div id="eventLog" class="log"></div>
      </div>
    </div>
  </div>
</div>

<script>
(() => {
  const $ = (id) => document.getElementById(id);
  const CHUNK_SAMPLES = 6400; // 400 ms @ 16 kHz
  let ws = null;
  let audioCtx = null;
  let mediaStream = null;
  let micNode = null;
  let sourceNode = null;
  let watchdogTimer = null;
  let sessionReady = false;
  let resampleState = { phase: 0, carry: new Float32Array(0) };
  let pcmQueue = new Float32Array(0);
  let activeEpoch = 1;
  let nextPlayTime = 0;
  let playEndWallMs = 0;
  let noiseFloor = 0.0025;
  let hangoverChunks = 0;
  let scheduledSources = [];

  const isSafari = /Safari/i.test(navigator.userAgent) && !/Chrome|Chromium|Edg|OPR|CriOS/i.test(navigator.userAgent);
  $("chkEchoGuard").checked = isSafari;
  $("chkAec").checked = !isSafari;

  function log(msg) {
    const el = $("eventLog");
    const ts = new Date().toTimeString().slice(0, 8);
    el.textContent += `[${ts}] ${msg}\n`;
    el.scrollTop = el.scrollHeight;
  }

  function setConn(text, cls) {
    const b = $("connBadge");
    b.textContent = text;
    b.className = "badge " + (cls || "");
  }

  function setState(st) {
    const b = $("stateBadge");
    b.textContent = "State: " + st;
    const cls = st === "Response" ? "ok" : st === "Listen" ? "warn" : "";
    b.className = "badge " + cls;
  }

  function f32ToB64(f32) {
    const bytes = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
    let bin = "";
    const step = 0x8000;
    for (let i = 0; i < bytes.length; i += step) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + step));
    }
    return btoa(bin);
  }

  function b64ToF32(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }

  function resampleStreaming(input, srcRate, dstRate) {
    if (!input.length || srcRate === dstRate) return input;
    const combined = new Float32Array(resampleState.carry.length + input.length);
    combined.set(resampleState.carry, 0);
    combined.set(input, resampleState.carry.length);
    const ratio = srcRate / dstRate;
    const halfWin = Math.max(1, Math.ceil(ratio));
    let pos = resampleState.phase + resampleState.carry.length;
    const out = [];
    while (pos + halfWin < combined.length) {
      if (ratio > 1.05) {
        let acc = 0, wSum = 0;
        const start = Math.max(0, Math.floor(pos - ratio));
        const end = Math.min(combined.length - 1, Math.ceil(pos + ratio));
        for (let j = start; j <= end; j++) {
          const w = Math.max(0, 1 - Math.abs(j - pos) / ratio);
          acc += combined[j] * w;
          wSum += w;
        }
        out.push(wSum > 0 ? acc / wSum : combined[Math.floor(pos)]);
      } else {
        const idx = Math.floor(pos);
        const frac = pos - idx;
        const a = combined[idx] || 0;
        const b = combined[idx + 1] !== undefined ? combined[idx + 1] : a;
        out.push(a + (b - a) * frac);
      }
      pos += ratio;
    }
    const keepFrom = Math.max(0, Math.floor(pos) - halfWin);
    resampleState.carry = combined.slice(keepFrom);
    resampleState.phase = pos - combined.length;
    return Float32Array.from(out);
  }

  function flushPlayback() {
    for (const s of scheduledSources) {
      try { s.stop(); } catch (_) {}
    }
    scheduledSources = [];
    playEndWallMs = 0;
    if (audioCtx) nextPlayTime = audioCtx.currentTime;
  }

  function enqueuePlayback(samples, sampleRate, epoch) {
    if (!audioCtx || epoch < activeEpoch) return;
    if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
    if (epoch > activeEpoch) {
      activeEpoch = epoch;
      flushPlayback();
    }
    const buf = audioCtx.createBuffer(1, samples.length, sampleRate);
    buf.getChannelData(0).set(samples);
    const src = audioCtx.createBufferSource();
    src.buffer = buf;
    src.connect(audioCtx.destination);
    const startAt = Math.max(audioCtx.currentTime + 0.015, nextPlayTime);
    src.start(startAt);
    nextPlayTime = startAt + buf.duration;
    const remSec = Math.max(0, nextPlayTime - audioCtx.currentTime);
    playEndWallMs = Math.max(playEndWallMs, performance.now() + remSec * 1000 + 350);
    scheduledSources.push(src);
    src.onended = () => {
      scheduledSources = scheduledSources.filter((x) => x !== src);
    };
  }

  function pushMicSamples(raw, srcRate) {
    if (!ws || ws.readyState !== WebSocket.OPEN || !sessionReady) return;
    const resampled = resampleStreaming(raw, srcRate, 16000);
    const merged = new Float32Array(pcmQueue.length + resampled.length);
    merged.set(pcmQueue, 0);
    merged.set(resampled, pcmQueue.length);
    let off = 0;
    while (merged.length - off >= CHUNK_SAMPLES) {
      const rawChunk = merged.slice(off, off + CHUNK_SAMPLES);
      let sumSq = 0, maxSub = 0;
      for (let sub = 0; sub < CHUNK_SAMPLES; sub += 800) {
        let s = 0;
        for (let i = sub; i < sub + 800; i++) s += rawChunk[i] * rawChunk[i];
        sumSq += s;
        const sr = Math.sqrt(s / 800);
        if (sr > maxSub) maxSub = sr;
      }
      const rawRms = Math.sqrt(sumSq / CHUNK_SAMPLES);
      const echoGated = $("chkEchoGuard").checked && performance.now() < playEndWallMs;
      let mute = echoGated;
      if (echoGated) {
        hangoverChunks = 0;
      } else if ($("chkNoiseGate").checked) {
        const thresh = Math.min(0.035, Math.max(0.008, noiseFloor * 3.0));
        if (maxSub >= thresh) {
          hangoverChunks = 2;
        } else {
          noiseFloor = Math.min(0.012, Math.max(0.0005, noiseFloor * 0.92 + rawRms * 0.08));
          if (hangoverChunks > 0) hangoverChunks -= 1;
          else mute = true;
        }
      }
      const chunk = mute ? new Float32Array(CHUNK_SAMPLES) : rawChunk;
      ws.send(JSON.stringify({ type: "audio_chunk", pcm_f32_b64: f32ToB64(chunk) }));
      off += CHUNK_SAMPLES;
    }
    pcmQueue = merged.slice(off);
  }

  async function startLive() {
    $("btnStart").disabled = true;
    setConn("Connecting...", "warn");
    sessionReady = false;
    resampleState = { phase: 0, carry: new Float32Array(0) };
    pcmQueue = new Float32Array(0);
    playEndWallMs = 0;
    noiseFloor = 0.0025;
    hangoverChunks = 0;
    // Create & resume AudioContext synchronously inside click handler for Safari/WebKit.
    const AudioCtxCtor = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AudioCtxCtor();
    audioCtx.resume().catch(() => {});
    await startMicrophone();
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${location.host}/v1/realtime/llada3`;
    ws = new WebSocket(url);

    let sentConfigure = false;
    ws.onopen = () => {
      setConn("Loading model...", "warn");
      log("WS connected: " + url);
    };

    ws.onmessage = async (ev) => {
      const msg = JSON.parse(ev.data);
      switch (msg.type) {
        case "session_ready": {
          const wantMode = $("modeSel").value;
          const srvMode = String(msg.decode_mode || "Ar").toLowerCase();
          const wantSpk = $("speakerSel").value;
          const wantLang = $("langSel").value;
          const wantPrompt = $("sysPrompt").value.trim();
          const needCfg = !sentConfigure && (
            (wantMode === "self_spec" ? "selfspec" : "ar") !== srvMode ||
            (wantSpk && wantSpk !== msg.default_speaker) ||
            wantLang !== "auto" ||
            wantPrompt.length > 0
          );
          if (needCfg) {
            sentConfigure = true;
            ws.send(JSON.stringify({
              type: "configure",
              decode_mode: wantMode,
              speaker: wantSpk,
              language: wantLang === "auto" ? null : wantLang,
              system_prompt: wantPrompt || null,
            }));
            log(`Configuring session (mode=${wantMode}, speaker=${wantSpk}, lang=${wantLang})...`);
            break;
          }
          sessionReady = true;
          pcmQueue = new Float32Array(0);
          setConn("Live", "live");
          $("metaLine").textContent =
            `model=${msg.model} · precision=${msg.precision} · mode=${msg.decode_mode} · ${msg.sample_rate_in}Hz→${msg.sample_rate_out}Hz`;
          if (Array.isArray(msg.speakers) && msg.speakers.length > 0) {
            const sel = $("speakerSel");
            const cur = sel.value;
            sel.innerHTML = "";
            for (const spk of msg.speakers) {
              const opt = document.createElement("option");
              opt.value = spk; opt.textContent = spk;
              if (spk === cur || spk === msg.default_speaker) opt.selected = true;
              sel.appendChild(opt);
            }
          }
          log(`session_ready: model=${msg.model} precision=${msg.precision} mode=${msg.decode_mode}`);
          $("btnStop").disabled = false;
          $("btnBarge").disabled = false;
          $("btnDelegation").disabled = false;
          break;
        }
        case "state_changed":
          setState(msg.to);
          log(`state: ${msg.from} -> ${msg.to}`);
          break;
        case "text_delta":
          if (msg.spoken_text) $("transcript").textContent += msg.spoken_text;
          break;
        case "audio_frame":
          enqueuePlayback(b64ToF32(msg.pcm_f32_b64), msg.sample_rate || 24000, msg.utterance_epoch || 1);
          break;
        case "barge_in_cancelled":
          activeEpoch = msg.new_epoch || activeEpoch + 1;
          flushPlayback();
          log(`barge_in: cancelled epoch ${msg.cancelled_epoch} -> ${msg.new_epoch}`);
          break;
        case "delegation_call":
          log(`delegation_call: ${msg.payload}`);
          break;
        case "telemetry":
          if (msg.cycle_ms > 0) {
            $("mAut").textContent = `${msg.aut_ms.toFixed(1)} ms`;
            $("mThinker").textContent = `${msg.thinker_ms.toFixed(1)} ms`;
            $("mTalker").textContent = `${msg.talker_ms.toFixed(1)} ms`;
            $("mC2w").textContent = `${msg.code2wav_ms.toFixed(1)} ms`;
            $("mCycle").textContent = `${msg.cycle_ms.toFixed(1)} ms`;
            $("mRtf").textContent = `${msg.rtf.toFixed(2)}×`;
          }
          break;
        case "context_status":
          if (msg.idle_paused) {
            $("mCycle").textContent = "休眠保活";
            $("mRtf").textContent = "0% GPU";
          }
          break;
        case "session_rolled_over":
          log(`无感续期 #${msg.rollover_count}: ${msg.previous_tokens} -> ${msg.fresh_tokens} tok (保留 ${msg.memory_turns} 轮记忆)`);
          break;
        case "error":
          setConn("Error", "err");
          log("ERROR: " + msg.message);
          break;
      }
    };

    ws.onerror = () => {
      setConn("WS Error", "err");
      log("WebSocket transport error");
    };

    ws.onclose = () => {
      stopLive();
    };
  }

  async function startMicrophone() {
    const aecOn = $("chkAec").checked;
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: aecOn, noiseSuppression: aecOn, autoGainControl: aecOn }
    });
    if (audioCtx.state === "suspended") await audioCtx.resume();
    sourceNode = audioCtx.createMediaStreamSource(mediaStream);
    const rate = audioCtx.sampleRate;
    let callbacks = 0;

    const attachScriptProc = (why) => {
      if (micNode) { try { micNode.disconnect(); } catch (_) {} micNode = null; }
      micNode = audioCtx.createScriptProcessor(4096, 1, 1);
      micNode.onaudioprocess = (e) => {
        callbacks += 1;
        e.outputBuffer.getChannelData(0).fill(0);
        pushMicSamples(e.inputBuffer.getChannelData(0), rate);
      };
      sourceNode.connect(micNode);
      micNode.connect(audioCtx.destination);
      log(`${why} (ScriptProcessor @ ${rate} Hz, ctx=${audioCtx.state})`);
    };

    if (audioCtx.audioWorklet) {
      try {
        const code = `class PcmCap extends AudioWorkletProcessor {
          constructor() { super(); this.buf = new Float32Array(4096); this.len = 0; }
          process(inputs, outputs) {
            const ch = inputs[0] && inputs[0][0];
            if (ch && ch.length) {
              for (let i = 0; i < ch.length; i++) {
                this.buf[this.len++] = ch[i];
                if (this.len >= this.buf.length) { this.port.postMessage(this.buf.slice(0)); this.len = 0; }
              }
            }
            if (outputs[0] && outputs[0][0]) outputs[0][0].fill(0);
            return true;
          }
        } registerProcessor("pcm-cap", PcmCap);`;
        const blob = new Blob([code], { type: "application/javascript" });
        const blobUrl = URL.createObjectURL(blob);
        await audioCtx.audioWorklet.addModule(blobUrl);
        URL.revokeObjectURL(blobUrl);
        if (audioCtx.state === "suspended") await audioCtx.resume();
        micNode = new AudioWorkletNode(audioCtx, "pcm-cap", { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1 });
        micNode.port.onmessage = (e) => { callbacks += 1; pushMicSamples(e.data, rate); };
        sourceNode.connect(micNode);
        micNode.connect(audioCtx.destination);
        log(`Mic capture active (AudioWorklet @ ${rate} Hz, ctx=${audioCtx.state})`);
        watchdogTimer = setTimeout(() => {
          watchdogTimer = null;
          if (callbacks === 0 && audioCtx) {
            audioCtx.resume().catch(() => {});
            attachScriptProc("AudioWorklet silent after 800ms; switched");
          }
        }, 800);
        return;
      } catch (err) {
        log("AudioWorklet failed, falling back: " + err);
      }
    }
    attachScriptProc("Mic capture active");
  }

  function stopLive() {
    flushPlayback();
    if (watchdogTimer) { clearTimeout(watchdogTimer); watchdogTimer = null; }
    sessionReady = false;
    resampleState = { phase: 0, carry: new Float32Array(0) };
    pcmQueue = new Float32Array(0);
    if (micNode) { try { micNode.disconnect(); } catch (_) {} micNode = null; }
    if (sourceNode) { try { sourceNode.disconnect(); } catch (_) {} sourceNode = null; }
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }
    if (audioCtx) { audioCtx.close().catch(() => {}); audioCtx = null; }
    if (ws) {
      const old = ws; ws = null;
      if (old.readyState === WebSocket.OPEN || old.readyState === WebSocket.CONNECTING) old.close();
    }
    setConn("Disconnected", "");
    setState("Idle");
    $("btnStart").disabled = false;
    $("btnStop").disabled = true;
    $("btnBarge").disabled = true;
    $("btnDelegation").disabled = true;
  }

  function encodeWav16k(samples) {
    const dataBytes = samples.length * 2;
    const buf = new ArrayBuffer(44 + dataBytes);
    const v = new DataView(buf);
    const wStr = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); };
    wStr(0, "RIFF"); v.setUint32(4, 36 + dataBytes, true); wStr(8, "WAVE");
    wStr(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, 16000, true); v.setUint32(28, 32000, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    wStr(36, "data"); v.setUint32(40, dataBytes, true);
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      v.setInt16(44 + i * 2, Math.round(s * 32767), true);
    }
    const bytes = new Uint8Array(buf);
    let bin = "";
    for (let i = 0; i < bytes.length; i += 0x8000) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    }
    return btoa(bin);
  }

  async function postWavB64(wavB64) {
    $("wavSummary").textContent = "Running LLaDA3.0-Live WAV turn (first call loads model weights)...";
    log("POST /v1/realtime/llada3/wav ...");
    const resp = await fetch("/v1/realtime/llada3/wav", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        wav_b64: wavB64,
        decode_mode: $("modeSel").value,
        speaker: $("speakerSel").value,
        language: $("langSel").value,
        system_prompt: $("sysPrompt").value.trim() || null,
        tail_chunks: 10,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      $("wavSummary").textContent = "Error: " + (data.message || resp.status);
      log("WAV error: " + JSON.stringify(data));
      return;
    }
    $("transcript").textContent = data.transcript || "(silence / no spoken text)";
    $("wavSummary").textContent =
      `chunks=${data.chunks.length} · out=${data.duration_secs.toFixed(2)}s @ ${data.sample_rate}Hz · avg=${data.avg_cycle_ms.toFixed(1)}ms (RTF ${data.avg_rtf.toFixed(2)}×)`;
    if (data.audio_wav_b64) {
      $("wavPlayer").src = "data:audio/wav;base64," + data.audio_wav_b64;
    }
    if (data.chunks.length > 0) {
      const t = data.chunks[data.chunks.length - 1].telemetry;
      $("mAut").textContent = `${t.aut_ms.toFixed(1)} ms`;
      $("mThinker").textContent = `${t.thinker_ms.toFixed(1)} ms`;
      $("mTalker").textContent = `${t.talker_ms.toFixed(1)} ms`;
      $("mC2w").textContent = `${t.code2wav_ms.toFixed(1)} ms`;
      $("mCycle").textContent = `${t.cycle_ms.toFixed(1)} ms`;
      $("mRtf").textContent = `${t.rtf.toFixed(2)}×`;
    }
    log(`WAV done: transcript="${data.transcript}" avg=${data.avg_cycle_ms.toFixed(1)}ms rtf=${data.avg_rtf.toFixed(2)}x`);
  }

  $("btnStart").onclick = () => startLive().catch((e) => { log("Start failed: " + e); stopLive(); });
  $("btnStop").onclick = () => stopLive();
  $("btnBarge").onclick = () => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "barge_in" }));
      flushPlayback();
    }
  };
  $("btnDelegation").onclick = () => {
    const text = $("delegationInput").value.trim();
    if (text && ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "delegation_feedback", text }));
      $("delegationInput").value = "";
      log("Sent delegation feedback: " + text);
    }
  };
  $("btnClear").onclick = () => { $("eventLog").textContent = ""; $("transcript").textContent = ""; };
  $("btnRunWav").onclick = async () => {
    const file = $("wavFile").files && $("wavFile").files[0];
    if (!file) { $("wavSummary").textContent = "Please choose a .wav file first."; return; }
    const arr = new Uint8Array(await file.arrayBuffer());
    let bin = "";
    for (let i = 0; i < arr.length; i += 0x8000) {
      bin += String.fromCharCode.apply(null, arr.subarray(i, i + 0x8000));
    }
    await postWavB64(btoa(bin));
  };
  $("btnRunProbe").onclick = async () => {
    const n = 16000 * 1.2;
    const pcm = new Float32Array(n);
    for (let i = 0; i < n; i++) pcm[i] = 0.08 * Math.sin((2 * Math.PI * 320 * i) / 16000);
    await postWavB64(encodeWav16k(pcm));
  };
})();
</script>
</body>
</html>
"##;

/// Built-in Studio panel adapter exposing the self-contained `LLaDA3.0-Live` workbench at
/// `/studio/ext/llada3`.
#[derive(Debug, Clone)]
pub struct Llada3StudioPanelAdapter {
    model_id: String,
    precision: WeightPrecision,
    decode_mode: DecodeMode,
    max_thinker_seq: usize,
    rollover_seq: usize,
    idle_pause: bool,
}

impl Llada3StudioPanelAdapter {
    /// Creates a new LLaDA3.0-Live workbench adapter.
    #[must_use]
    pub fn new(
        model_id: String,
        precision: WeightPrecision,
        decode_mode: DecodeMode,
        max_thinker_seq: usize,
        rollover_seq: usize,
        idle_pause: bool,
    ) -> Self {
        Self {
            model_id,
            precision,
            decode_mode,
            max_thinker_seq,
            rollover_seq,
            idle_pause,
        }
    }
}

impl ModelAdapter for Llada3StudioPanelAdapter {
    fn capability_group(&self) -> Option<CapabilityGroup> {
        CapabilityGroup::new("llada3-workbench").ok()
    }

    fn supports_multiple_checkpoints(&self) -> bool {
        false
    }

    fn validate(&self) -> Result<(), HostError> {
        Ok(())
    }

    fn register(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let _ = (self.precision, self.decode_mode);
        let mut reg = AdapterRegistration::default();
        reg.advertised_capabilities
            .push("llada3-live-workbench".into());
        // `tensa-server-builtins 0.20.2`'s `Llada3Live` adapter mounts `llada3_live_v1_router`
        // (whose paths already start with `/v1/realtime/llada3`) inside `reg.v1_router`, which
        // `tensa-server` nests under `/v1` -> `/v1/v1/realtime/llada3`, and hardcodes WS Thinker
        // context to 4096 tokens (~80s). Mounting our canonical router on `root_router` restores
        // `/v1/realtime/llada3*` and raises WS context to `max_thinker_seq` (default 32768).
        let canonical_llada3_router = llada3_canonical_router(Llada3WsState {
            models: ctx.models.clone(),
            model_id: self.model_id.clone(),
            max_thinker_seq: self.max_thinker_seq,
            rollover_seq: self.rollover_seq,
            idle_pause: self.idle_pause,
        });
        reg.root_router = Some(
            Router::new()
                .route("/studio/ext/llada3", get(|| async { Html(WORKBENCH_HTML) }))
                .merge(canonical_llada3_router),
        );
        reg.studio_panels.push(
            StudioPanelDescriptor::new("llada3", "LLaDA3.0-Live", "mic", "/studio/ext/llada3")
                .map_err(|err| HostError::InvalidConfiguration(err.to_string()))?
                .with_order(175),
        );
        Ok(reg)
    }
}

/// Fallback router redirecting `/` to `target_path` when external compiled `tensa-studio` static
/// assets are not present on disk.
pub fn root_redirect_fallback(target_path: &'static str) -> Router {
    Router::new().route(
        "/",
        get(move || async move { Redirect::temporary(target_path) }),
    )
}
