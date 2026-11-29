import { onCleanup, onMount } from "solid-js";
import type { ThalamBridge } from "../lib/thalam";

interface HyperVecStripProps {
  bridge: ThalamBridge;
}

const WIDTH = 128;
const HEIGHT = 80; // 128 * 80 = 10,240 bits

export function HyperVecStrip(props: HyperVecStripProps) {
  let canvasRef: HTMLCanvasElement | undefined;

  onMount(() => {
    const canvas = canvasRef;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const img = ctx.createImageData(WIDTH, HEIGHT);
    const data = img.data;
    let rafId = 0;

    const render = () => {
      const words = props.bridge.views().hvWords;
      let px = 0;
      for (let w = 0; w < words.length; w++) {
        let word = words[w];
        for (let b = 0; b < 32; b++) {
          const on = (word & 1) !== 0;
          word >>>= 1;
          const off = px * 4;
          if (on) {
            data[off] = 34;
            data[off + 1] = 211;
            data[off + 2] = 238;
            data[off + 3] = 255;
          } else {
            data[off] = 8;
            data[off + 1] = 15;
            data[off + 2] = 30;
            data[off + 3] = 255;
          }
          px++;
        }
      }
      ctx.putImageData(img, 0, 0);
      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    onCleanup(() => cancelAnimationFrame(rafId));
  });

  return (
    <canvas
      ref={canvasRef}
      width={WIDTH}
      height={HEIGHT}
      class="hv-canvas"
      aria-label="Live 10,240-bit Hypervector Bitmap"
    />
  );
}
