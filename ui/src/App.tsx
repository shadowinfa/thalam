import { For, Show, createSignal, onCleanup, onMount } from "solid-js";
import { ConnectomeCanvas } from "./components/ConnectomeCanvas";
import { type ClassGauge, DistanceGauges } from "./components/DistanceGauges";
import { HyperVecStrip } from "./components/HyperVecStrip";
import { type ThalamBridge, createThalamBridge } from "./lib/thalam";

type InputSource = "iot" | "gesture" | "audio";

const CLASS_LABELS = [
  "Normal IoT",
  "Port Scan",
  "Exfiltration",
  "DDoS Flood",
  "Gesture A",
  "Gesture B",
  "Audio Cue A",
  "Audio Cue B",
];

const IOT_MODES = [
  { id: 0, label: "Normal IoT" },
  { id: 1, label: "Port Scan" },
  { id: 2, label: "Exfiltration" },
  { id: 3, label: "DDoS Flood" },
];

export function App() {
  const [bridge, setBridge] = createSignal<ThalamBridge | null>(null);
  const [errorMsg, setErrorMsg] = createSignal<string | null>(null);
  const [renderer, setRenderer] = createSignal<"WebGPU" | "Canvas2D" | "Init">("Init");

  const [source, setSource] = createSignal<InputSource>("iot");
  const [iotMode, setIotMode] = createSignal<number>(0);
  const [selectedClass, setSelectedClass] = createSignal<number>(0);
  const [corruptionPct, setCorruptionPct] = createSignal<number>(0);
  const [plasticity, setPlasticity] = createSignal<boolean>(true);
  const [micActive, setMicActive] = createSignal<boolean>(false);

  const [matchClass, setMatchClass] = createSignal<number>(0);
  const [matchDist, setMatchDist] = createSignal<number>(0.5);
  const [isUnknown, setIsUnknown] = createSignal<boolean>(true);
  const [surprise, setSurprise] = createSignal<number>(1.0);
  const [totalSpikes, setTotalSpikes] = createSignal<number>(0);
  const [gauges, setGauges] = createSignal<ClassGauge[]>([]);

  let audioCtx: AudioContext | null = null;
  let analyser: AnalyserNode | null = null;
  let audioStream: MediaStream | null = null;
  let freqData: Uint8Array<ArrayBuffer> | null = null;
  let lastPointer = { x: 0.5, y: 0.5, t: 0 };

  const stopMic = () => {
    if (audioStream) {
      for (const track of audioStream.getTracks()) track.stop();
      audioStream = null;
    }
    if (audioCtx) {
      void audioCtx.close();
      audioCtx = null;
    }
    analyser = null;
    freqData = null;
    setMicActive(false);
  };

  const enableMic = async () => {
    try {
      audioStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioCtx = new AudioContext();
      const src = audioCtx.createMediaStreamSource(audioStream);
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 128;
      src.connect(analyser);
      freqData = new Uint8Array(new ArrayBuffer(analyser.frequencyBinCount));
      setMicActive(true);
    } catch {
      setErrorMsg("Microphone access denied — switch back to IoT or Gesture mode.");
      setSource("iot");
    }
  };

  const switchSource = (next: InputSource) => {
    setErrorMsg(null);
    if (source() === "audio" && next !== "audio") {
      stopMic();
    }
    setSource(next);
    if (next === "audio") {
      void enableMic();
    }
  };

  onMount(() => {
    let rafId = 0;
    let simTimeUs = 0;

    void createThalamBridge()
      .then((b) => {
        setBridge(b);

        const tick = () => {
          simTimeUs += 16_000;
          const src = source();

          if (src === "iot") {
            b.brain.step_iot_stream(iotMode(), simTimeUs);
          } else if (src === "audio" && analyser && freqData) {
            analyser.getByteFrequencyData(freqData);
            const bands = new Float32Array(16);
            const step = Math.max(1, Math.floor(freqData.length / 16));
            for (let i = 0; i < 16; i++) {
              bands[i] = (freqData[i * step] ?? 0) / 255.0;
            }
            b.brain.ingest_audio_bands(bands, simTimeUs);
          }

          setMatchClass(b.brain.last_match_class());
          setMatchDist(b.brain.last_match_distance());
          setIsUnknown(b.brain.last_match_unknown());
          setSurprise(b.brain.last_match_surprise());
          setTotalSpikes(b.brain.total_spikes());

          const v = b.views();
          const nextGauges: ClassGauge[] = [];
          for (let i = 0; i < CLASS_LABELS.length; i++) {
            nextGauges.push({
              classId: i,
              label: CLASS_LABELS[i],
              distance: v.distances[i] ?? 1.0,
              active: (v.classActive[i] ?? 0) === 1,
            });
          }
          setGauges(nextGauges);

          rafId = requestAnimationFrame(tick);
        };
        rafId = requestAnimationFrame(tick);
      })
      .catch((err: unknown) => {
        setErrorMsg(err instanceof Error ? err.message : "Failed to initialize Thalam WASM");
      });

    onCleanup(() => {
      cancelAnimationFrame(rafId);
      stopMic();
    });
  });

  const handleGestureMove = (e: PointerEvent) => {
    const b = bridge();
    if (!b || source() !== "gesture") return;
    const rect = (e.currentTarget as HTMLDivElement).getBoundingClientRect();
    const x = (e.clientX - rect.left) / Math.max(1, rect.width);
    const y = (e.clientY - rect.top) / Math.max(1, rect.height);
    const now = performance.now();
    const dt = Math.max(0.008, (now - lastPointer.t) / 1000);
    const vx = (x - lastPointer.x) / dt;
    const vy = (y - lastPointer.y) / dt;
    lastPointer = { x, y, t: now };
    b.brain.ingest_gesture(x, y, vx, vy, now * 1000);
  };

  const teachCurrent = () => {
    const b = bridge();
    if (!b) return;
    b.brain.teach_class(selectedClass(), 2);
  };

  const onCorruptionChange = (pct: number) => {
    setCorruptionPct(pct);
    bridge()?.brain.set_corruption_ratio(pct / 100);
  };

  const togglePlasticity = () => {
    const next = !plasticity();
    setPlasticity(next);
    bridge()?.brain.set_plasticity_enabled(next);
  };

  return (
    <div class="layout">
      <section class="left-pane">
        <div class="hud-top">
          <div class="brand">
            <h1>THALAM OBSERVATORY</h1>
            <p>512-Neuron sLTC Liquid Connectome · 10,240-D WASM SIMD128 Cortex</p>
          </div>
          <div class="badges">
            <span class="badge">{renderer()}</span>
            <span class={isUnknown() ? "badge warn" : "badge ok"}>
              {isUnknown()
                ? "OOD NOVELTY (>5σ)"
                : `MATCH: ${CLASS_LABELS[matchClass()] ?? `Class ${matchClass()}`}`}
            </span>
          </div>
        </div>

        <Show when={bridge()} keyed>
          {(b) => <ConnectomeCanvas bridge={b} onRendererReady={setRenderer} />}
        </Show>

        <Show when={source() === "gesture"}>
          <div class="gesture-overlay" onPointerMove={handleGestureMove}>
            <div class="gesture-hint">
              Move pointer across the connectome to inject 2D gesture kinematics
            </div>
          </div>
        </Show>
      </section>

      <aside class="right-pane">
        <Show when={errorMsg()}>
          {(msg) => (
            <div class="card" style={{ "border-color": "var(--rose)", color: "var(--rose)" }}>
              {msg()}
            </div>
          )}
        </Show>

        <div class="card">
          <div class="card-header">
            <span class="card-title">Live 10,240-Bit Working Memory (128×80)</span>
            <span class="mono" style={{ "font-size": "11px", color: "var(--cyan)" }}>
              1,280 B · 20 Cache Lines
            </span>
          </div>
          <Show when={bridge()} keyed>
            {(b) => <HyperVecStrip bridge={b} />}
          </Show>
        </div>

        <div class="metrics-grid">
          <div class="metric-box">
            <div class="metric-label">Best Hamming</div>
            <div
              class="metric-value mono"
              style={{ color: isUnknown() ? "var(--rose)" : "var(--emerald)" }}
            >
              {matchDist().toFixed(3)}
            </div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Surprise M(t)</div>
            <div class="metric-value mono" style={{ color: "var(--amber)" }}>
              {(surprise() * 100).toFixed(0)}%
            </div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Total Spikes</div>
            <div class="metric-value mono" style={{ color: "var(--cyan)" }}>
              {totalSpikes().toLocaleString()}
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-header">
            <span class="card-title">Input Stream Source</span>
            <Show when={source() === "audio"}>
              <span class="mono" style={{ "font-size": "11px", color: "var(--emerald)" }}>
                {micActive() ? "MIC LIVE" : "REQUESTING MIC..."}
              </span>
            </Show>
          </div>
          <div class="controls-row">
            <button
              type="button"
              class={source() === "iot" ? "btn active" : "btn"}
              onClick={() => switchSource("iot")}
            >
              IoT / eBPF Stream
            </button>
            <button
              type="button"
              class={source() === "gesture" ? "btn active" : "btn"}
              onClick={() => switchSource("gesture")}
            >
              Mouse Gesture
            </button>
            <button
              type="button"
              class={source() === "audio" ? "btn active" : "btn"}
              onClick={() => switchSource("audio")}
            >
              Live Microphone
            </button>
          </div>

          <Show when={source() === "iot"}>
            <div class="controls-row" style={{ "margin-top": "10px" }}>
              <For each={IOT_MODES}>
                {(m) => (
                  <button
                    type="button"
                    class={iotMode() === m.id ? "btn active" : "btn"}
                    onClick={() => {
                      setIotMode(m.id);
                      setSelectedClass(m.id);
                    }}
                  >
                    {m.label}
                  </button>
                )}
              </For>
            </div>
          </Show>
        </div>

        <div class="card">
          <div class="card-header">
            <span class="card-title">1-Shot Online Learning &amp; STDP Plasticity</span>
          </div>
          <div class="controls-row">
            <select
              class="select"
              value={selectedClass()}
              onChange={(e) => setSelectedClass(Number(e.currentTarget.value))}
            >
              <For each={CLASS_LABELS}>
                {(lbl, idx) => <option value={idx()}>{lbl}</option>}
              </For>
            </select>
            <button type="button" class="btn primary" onClick={teachCurrent}>
              Teach Pattern (1-Shot)
            </button>
            <button
              type="button"
              class={plasticity() ? "btn active" : "btn"}
              onClick={togglePlasticity}
            >
              3-Factor STDP: {plasticity() ? "ON" : "OFF"}
            </button>
            <button
              type="button"
              class="btn danger"
              onClick={() => bridge()?.brain.clear_memory()}
            >
              Clear Memory
            </button>
          </div>
        </div>

        <div class="card">
          <div class="card-header">
            <span class="card-title">RAM Bit-Corruption Chaos Slider</span>
            <span class="mono" style={{ "font-size": "12px", color: "var(--rose)" }}>
              {corruptionPct()}% bits flipped
            </span>
          </div>
          <div class="slider-wrap">
            <input
              type="range"
              min={0}
              max={45}
              step={1}
              value={corruptionPct()}
              onInput={(e) => onCorruptionChange(Number(e.currentTarget.value))}
            />
            <span style={{ "font-size": "11px", color: "var(--muted)" }}>
              Flips random bits across every learned prototype in WASM memory live — recall holds
              past 35% corruption (&gt; 40σ margin from 0.50 noise).
            </span>
          </div>
        </div>

        <div class="card">
          <div class="card-header">
            <span class="card-title">Associative Memory Hamming Gauges</span>
            <span class="mono" style={{ "font-size": "11px", color: "var(--rose)" }}>
              5σ OOD Gate = {(bridge()?.oodThreshold ?? 0.475).toFixed(3)}
            </span>
          </div>
          <DistanceGauges
            gauges={gauges()}
            oodThreshold={bridge()?.oodThreshold ?? 0.475}
            bestClassId={matchClass()}
            isUnknown={isUnknown()}
          />
        </div>
      </aside>
    </div>
  );
}
