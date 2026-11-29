import { onCleanup, onMount } from "solid-js";
import type { ThalamBridge } from "../lib/thalam";

interface ConnectomeCanvasProps {
  bridge: ThalamBridge;
  onRendererReady?: (backend: "WebGPU" | "Canvas2D") => void;
}

const NEURON_WGSL = /* wgsl */ `
struct Uniforms {
  rotY: f32,
  rotX: f32,
  aspect: f32,
  _pad: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> potentials: array<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) local: vec2<f32>,
  @location(1) act: f32,
};

@vertex
fn vs_main(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) iid: u32
) -> VsOut {
  let corners = array<vec2<f32>, 4>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0,  1.0)
  );
  let base = iid * 3u;
  let p = vec3<f32>(positions[base], positions[base + 1u], positions[base + 2u]);
  let cy = cos(u.rotY);
  let sy = sin(u.rotY);
  let cx = cos(u.rotX);
  let sx = sin(u.rotX);

  let rx = p.x * cy - p.z * sy;
  let rz = p.x * sy + p.z * cy;
  let ry = p.y * cx - rz * sx;
  let rz2 = p.y * sx + rz * cx;

  let depth = 2.6 + rz2;
  let invZ = 1.45 / max(depth, 0.4);
  let act = clamp(potentials[iid], 0.0, 1.0);
  let radius = (0.011 + act * 0.024) * invZ;
  let corner = corners[vid];

  var out: VsOut;
  out.pos = vec4<f32>(
    (rx * invZ + corner.x * radius) / u.aspect,
    ry * invZ + corner.y * radius,
    clamp((depth - 0.5) / 5.0, 0.0, 1.0),
    1.0
  );
  out.local = corner;
  out.act = act;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let d = length(in.local);
  if (d > 1.0) { discard; }
  let glow = pow(1.0 - d, 1.7);
  let idleCol = vec3<f32>(0.12, 0.28, 0.52);
  let fireCol = vec3<f32>(0.18, 0.95, 1.0);
  let col = mix(idleCol, fireCol, in.act) * (0.45 + 1.35 * glow);
  return vec4<f32>(col, glow * (0.55 + 0.45 * in.act));
}
`;

const EDGE_WGSL = /* wgsl */ `
struct Uniforms {
  rotY: f32,
  rotX: f32,
  aspect: f32,
  _pad: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> edgeEndpoints: array<u32>;
@group(0) @binding(3) var<storage, read> edgeWeights: array<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) weight: f32,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  let edgeIdx = vid / 2u;
  let isDst = vid % 2u;
  let packed = edgeEndpoints[edgeIdx];
  let nid = select(packed & 0xFFFFu, packed >> 16u, isDst == 1u);
  let base = nid * 3u;
  let p = vec3<f32>(positions[base], positions[base + 1u], positions[base + 2u]);

  let cy = cos(u.rotY);
  let sy = sin(u.rotY);
  let cx = cos(u.rotX);
  let sx = sin(u.rotX);

  let rx = p.x * cy - p.z * sy;
  let rz = p.x * sy + p.z * cy;
  let ry = p.y * cx - rz * sx;
  let rz2 = p.y * sx + rz * cx;

  let depth = 2.6 + rz2;
  let invZ = 1.45 / max(depth, 0.4);

  var out: VsOut;
  out.pos = vec4<f32>((rx * invZ) / u.aspect, ry * invZ, clamp((depth - 0.5) / 5.0, 0.0, 1.0), 1.0);
  out.weight = edgeWeights[edgeIdx];
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let mag = clamp(abs(in.weight) * 1.4, 0.05, 1.0);
  let exc = vec3<f32>(0.14, 0.72, 0.92);
  let inh = vec3<f32>(0.92, 0.35, 0.52);
  let col = select(inh, exc, in.weight >= 0.0);
  return vec4<f32>(col, 0.05 + mag * 0.22);
}
`;

export function ConnectomeCanvas(props: ConnectomeCanvasProps) {
  let canvasRef: HTMLCanvasElement | undefined;

  onMount(() => {
    const canvas = canvasRef;
    if (!canvas) return;

    let stopped = false;
    let rafId = 0;

    const startWebGPU = async (): Promise<boolean> => {
      if (!navigator.gpu) return false;
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) return false;
      const device = await adapter.requestDevice();
      const ctx = canvas.getContext("webgpu");
      if (!ctx) return false;

      const format = navigator.gpu.getPreferredCanvasFormat();
      ctx.configure({ device, format, alphaMode: "premultiplied" });

      const initViews = props.bridge.views();
      const posBuffer = device.createBuffer({
        size: initViews.positions.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(posBuffer, 0, initViews.positions.buffer, initViews.positions.byteOffset, initViews.positions.byteLength);

      const potBuffer = device.createBuffer({
        size: initViews.potentials.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });

      const edgeEpBuffer = device.createBuffer({
        size: initViews.edgeEndpoints.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(
        edgeEpBuffer,
        0,
        initViews.edgeEndpoints.buffer,
        initViews.edgeEndpoints.byteOffset,
        initViews.edgeEndpoints.byteLength,
      );

      const edgeWBuffer = device.createBuffer({
        size: initViews.edgeWeights.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });

      const uniformBuffer = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      const blend: GPUBlendState = {
        color: { srcFactor: "src-alpha", dstFactor: "one", operation: "add" },
        alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
      };

      const edgeModule = device.createShaderModule({ code: EDGE_WGSL });
      const edgePipeline = device.createRenderPipeline({
        layout: "auto",
        vertex: { module: edgeModule, entryPoint: "vs_main" },
        fragment: { module: edgeModule, entryPoint: "fs_main", targets: [{ format, blend }] },
        primitive: { topology: "line-list" },
      });

      const neuronModule = device.createShaderModule({ code: NEURON_WGSL });
      const neuronPipeline = device.createRenderPipeline({
        layout: "auto",
        vertex: { module: neuronModule, entryPoint: "vs_main" },
        fragment: { module: neuronModule, entryPoint: "fs_main", targets: [{ format, blend }] },
        primitive: { topology: "triangle-strip" },
      });

      const edgeBindGroup = device.createBindGroup({
        layout: edgePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uniformBuffer } },
          { binding: 1, resource: { buffer: posBuffer } },
          { binding: 2, resource: { buffer: edgeEpBuffer } },
          { binding: 3, resource: { buffer: edgeWBuffer } },
        ],
      });

      const neuronBindGroup = device.createBindGroup({
        layout: neuronPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uniformBuffer } },
          { binding: 1, resource: { buffer: posBuffer } },
          { binding: 2, resource: { buffer: potBuffer } },
        ],
      });

      const uniforms = new Float32Array(4);
      props.onRendererReady?.("WebGPU");

      const frame = (nowMs: number) => {
        if (stopped) return;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
        const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w;
          canvas.height = h;
        }

        const v = props.bridge.views();
        device.queue.writeBuffer(potBuffer, 0, v.potentials.buffer, v.potentials.byteOffset, v.potentials.byteLength);
        device.queue.writeBuffer(edgeWBuffer, 0, v.edgeWeights.buffer, v.edgeWeights.byteOffset, v.edgeWeights.byteLength);

        uniforms[0] = nowMs * 0.00028;
        uniforms[1] = 0.25 * Math.sin(nowMs * 0.00017);
        uniforms[2] = w / h;
        uniforms[3] = 0;
        device.queue.writeBuffer(uniformBuffer, 0, uniforms);

        const encoder = device.createCommandEncoder();
        const pass = encoder.beginRenderPass({
          colorAttachments: [
            {
              view: ctx.getCurrentTexture().createView(),
              clearValue: { r: 0.025, g: 0.04, b: 0.08, a: 1.0 },
              loadOp: "clear",
              storeOp: "store",
            },
          ],
        });

        pass.setPipeline(edgePipeline);
        pass.setBindGroup(0, edgeBindGroup);
        pass.draw(props.bridge.edgeCount * 2);

        pass.setPipeline(neuronPipeline);
        pass.setBindGroup(0, neuronBindGroup);
        pass.draw(4, props.bridge.neuronCount);

        pass.end();
        device.queue.submit([encoder.finish()]);
        rafId = requestAnimationFrame(frame);
      };

      rafId = requestAnimationFrame(frame);
      return true;
    };

    const startCanvas2DFallback = () => {
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      props.onRendererReady?.("Canvas2D");

      const frame = (nowMs: number) => {
        if (stopped) return;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
        const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w;
          canvas.height = h;
        }

        ctx.fillStyle = "#060a14";
        ctx.fillRect(0, 0, w, h);

        const v = props.bridge.views();
        const rotY = nowMs * 0.0003;
        const cy = Math.cos(rotY);
        const sy = Math.sin(rotY);
        const scale = Math.min(w, h) * 0.55;
        const cx = w * 0.5;
        const cyScreen = h * 0.5;

        // Sparse subset of edges
        ctx.lineWidth = 1;
        for (let e = 0; e < props.bridge.edgeCount; e += 3) {
          const s = v.edgeEndpoints[e * 2];
          const d = v.edgeEndpoints[e * 2 + 1];
          const sx0 = v.positions[s * 3];
          const sy0 = v.positions[s * 3 + 1];
          const sz0 = v.positions[s * 3 + 2];
          const dx0 = v.positions[d * 3];
          const dy0 = v.positions[d * 3 + 1];
          const dz0 = v.positions[d * 3 + 2];

          const srx = sx0 * cy - sz0 * sy;
          const srz = sx0 * sy + sz0 * cy;
          const drx = dx0 * cy - dz0 * sy;
          const drz = dx0 * sy + dz0 * cy;
          const sInv = 1.4 / (2.6 + srz);
          const dInv = 1.4 / (2.6 + drz);

          const wt = v.edgeWeights[e];
          ctx.strokeStyle =
            wt >= 0
              ? `rgba(34,211,238,${0.06 + Math.min(0.25, Math.abs(wt) * 0.25)})`
              : `rgba(251,113,133,${0.06 + Math.min(0.25, Math.abs(wt) * 0.25)})`;
          ctx.beginPath();
          ctx.moveTo(cx + srx * sInv * scale, cyScreen - sy0 * sInv * scale);
          ctx.lineTo(cx + drx * dInv * scale, cyScreen - dy0 * dInv * scale);
          ctx.stroke();
        }

        // Neurons
        for (let i = 0; i < props.bridge.neuronCount; i++) {
          const x = v.positions[i * 3];
          const y = v.positions[i * 3 + 1];
          const z = v.positions[i * 3 + 2];
          const rx = x * cy - z * sy;
          const rz = x * sy + z * cy;
          const inv = 1.4 / (2.6 + rz);
          const act = v.potentials[i];
          const r = (2.2 + act * 5.2) * inv;
          ctx.fillStyle =
            act > 0.35
              ? `rgba(34,211,238,${0.55 + act * 0.45})`
              : "rgba(56,112,188,0.55)";
          ctx.beginPath();
          ctx.arc(cx + rx * inv * scale, cyScreen - y * inv * scale, r, 0, Math.PI * 2);
          ctx.fill();
        }

        rafId = requestAnimationFrame(frame);
      };
      rafId = requestAnimationFrame(frame);
    };

    void startWebGPU().then((ok) => {
      if (!ok && !stopped) {
        startCanvas2DFallback();
      }
    });

    onCleanup(() => {
      stopped = true;
      cancelAnimationFrame(rafId);
    });
  });

  return <canvas ref={canvasRef} class="connectome-canvas" />;
}
