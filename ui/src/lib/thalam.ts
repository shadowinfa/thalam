import init, { WasmThalam } from "../wasm/thalam_wasm";

export interface ZeroCopyViews {
  potentials: Float32Array;
  positions: Float32Array;
  edgeEndpoints: Uint16Array;
  edgeWeights: Float32Array;
  hvWords: Uint32Array;
  distances: Float32Array;
  classActive: Uint8Array;
}

export interface ThalamBridge {
  brain: WasmThalam;
  views: () => ZeroCopyViews;
  neuronCount: number;
  edgeCount: number;
  maxClasses: number;
  oodThreshold: number;
}

export async function createThalamBridge(): Promise<ThalamBridge> {
  const wasmExports = await init();
  const brain = new WasmThalam();
  const neuronCount = brain.neuron_count();
  const edgeCount = brain.edge_count();
  const maxClasses = brain.max_classes();
  const hvWordsLen = brain.hv_words_len();
  const oodThreshold = brain.ood_threshold();

  const potentialsPtr = brain.potentials_ptr();
  const positionsPtr = brain.positions_ptr();
  const edgeEndpointsPtr = brain.edge_endpoints_ptr();
  const edgeWeightsPtr = brain.edge_weights_ptr();
  const hvWordsPtr = brain.hv_words_ptr();
  const distancesPtr = brain.distances_ptr();
  const classActivePtr = brain.class_active_ptr();

  let cachedBuffer: ArrayBufferLike | null = null;
  let cachedViews: ZeroCopyViews | null = null;

  // Zero-copy views over wasm.memory.buffer; automatically re-wraps only if linear memory grows
  const views = (): ZeroCopyViews => {
    const buf = wasmExports.memory.buffer;
    if (cachedViews && cachedBuffer === buf) {
      return cachedViews;
    }
    cachedBuffer = buf;
    cachedViews = {
      potentials: new Float32Array(buf, potentialsPtr, neuronCount),
      positions: new Float32Array(buf, positionsPtr, neuronCount * 3),
      edgeEndpoints: new Uint16Array(buf, edgeEndpointsPtr, edgeCount * 2),
      edgeWeights: new Float32Array(buf, edgeWeightsPtr, edgeCount),
      hvWords: new Uint32Array(buf, hvWordsPtr, hvWordsLen),
      distances: new Float32Array(buf, distancesPtr, maxClasses),
      classActive: new Uint8Array(buf, classActivePtr, maxClasses),
    };
    return cachedViews;
  };

  return {
    brain,
    views,
    neuronCount,
    edgeCount,
    maxClasses,
    oodThreshold,
  };
}
