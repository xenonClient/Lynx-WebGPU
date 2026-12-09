/**
 * Shared helpers for the JS shim tests — they swap NativeModules.WebGPU for a hand-built mock.
 *
 * The shim looks the native module up at each call (webgpu.js `nativeModule()`), so laying a fresh mock
 * per test lets call counts and payloads be observed independently.
 */
import gpu from '../webgpu.js';

/**
 * The listeners of Lynx's `GlobalEventEmitter`, for the whole test process.
 *
 * **One emitter object, never replaced**: the shim registers its `webgpu:batchresult` listener once per page
 * and keeps it, so an emitter swapped per test would leave that listener on an object nobody emits on.
 * @type {Map<string, Function[]>}
 */
const listeners = new Map();

const emitterModule = {
  addListener(event, listener) {
    listeners.set(event, [...(listeners.get(event) || []), listener]);
  },
  removeListener(event, listener) {
    listeners.set(event, (listeners.get(event) || []).filter((entry) => entry !== listener));
  },
};

/** Delivers a global event the way native does (`webgpu:frame`, `webgpu:canvaschange`, `webgpu:batchresult`). */
export function emitGlobalEvent(event, payload) {
  for (const listener of listeners.get(event) || []) listener(payload);
}

/**
 * Lays a mock `NativeModules.WebGPU` — and, unless `overrides.emitter === false`, Lynx's event emitter:
 * a batch's result comes back as a global event, so without one no error and no error scope result can
 * reach the shim (pass `emitter: false` to test exactly that, or the frame loop's timer fallback).
 *
 * `executeAsync` **answers at once**: the result `executeResult` gives is turned into the
 * `webgpu:batchresult` event native would send (only when it has something to report, or the batch asked
 * with `reply`) and delivered before the call returns. A real host delivers it later; answering in place
 * keeps the tests deterministic and is the earliest moment the contract allows. Set `state.deferResults`
 * to hold the answers back, then `state.deliverResults()`.
 */
export function installNativeMock(overrides = {}) {
  if (overrides.emitter === false) delete globalThis.lynx;
  else globalThis.lynx = { getJSModule: () => emitterModule };

  const state = {
    /** When true, `executeAsync` holds its answers until `deliverResults()`. */
    deferResults: false,
    /** @type {object[]} */
    heldResults: [],
    deliverResults() {
      const held = state.heldResults;
      state.heldResults = [];
      for (const event of held) emitGlobalEvent('webgpu:batchresult', event);
    },
    /** Every batch native received, in order — however many bridge calls carried them. */
    executeCalls: [],
    /** One entry per `executeAsync` call: how many batches it carried. */
    bridgeCalls: [],
    canvasInfoCalls: 0,
    readBufferCalls: [],
    resetCalls: 0,
    executeResult:
      overrides.executeResult ?? ((payload) => ({ ok: true, commandCount: payload.commands.length })),
    canvasInfoResult:
      overrides.canvasInfoResult ?? { ok: true, width: 300, height: 150, format: 'bgra8unorm' },
    loadAssetCalls: [],
    // Native puts a `Data` on and Lynx converts it to an ArrayBuffer — the mock gives an ArrayBuffer too.
    readBufferResult: overrides.readBufferResult ?? { ok: true, data: new ArrayBuffer(0) },
    loadAssetResult: overrides.loadAssetResult ?? { ok: true, data: new ArrayBuffer(0) },
    /** The params of every `startFrameLoop` — a call while running is native swapping the link's rate. */
    startFrameLoopCalls: [],
    stopFrameLoopCalls: 0,
    frameHandledCalls: 0,
    decodeImageCalls: [],
    decodeImageResult: overrides.decodeImageResult ?? { ok: true, width: 4, height: 4 },
    importSharedTextureCalls: [],
    importSharedTextureResult:
      overrides.importSharedTextureResult ?? { ok: true, width: 4, height: 4, format: 'rgba8unorm' },
  };

  const resolve = (value, argument) => (typeof value === 'function' ? value(argument) : value);

  globalThis.NativeModules = {
    WebGPU: {
      executeAsync(request) {
        // One bridge crossing, any number of batches — each answered on its own, in order.
        state.bridgeCalls.push(request.batches.length);
        for (const payload of request.batches) {
          state.executeCalls.push(payload);
          const result = resolve(state.executeResult, payload) || {};
          const event = { batch: payload.batch, recorder: payload.recorder };
          let worthSending = payload.reply === true;
          for (const key of ['errors', 'errorScopes', 'canvases']) {
            if (result[key] !== undefined) {
              event[key] = result[key];
              worthSending = true;
            }
          }
          if (!worthSending) continue;
          // Rides along whenever a result is sent — never a reason to send one.
          if (result.objects !== undefined) event.objects = result.objects;
          if (state.deferResults) state.heldResults.push(event);
          else emitGlobalEvent('webgpu:batchresult', event);
        }
      },
      adapterInfo() {
        return { ok: true, name: 'mock-gpu', backend: 'metal', limits: {}, hasUnifiedMemory: true };
      },
      canvasInfo(params) {
        state.canvasInfoCalls += 1;
        return resolve(state.canvasInfoResult, params);
      },
      readBuffer(params, callback) {
        state.readBufferCalls.push(params);
        callback(resolve(state.readBufferResult, params));
      },
      loadAsset(params, callback) {
        state.loadAssetCalls.push(params);
        callback(resolve(state.loadAssetResult, params));
      },
      decodeImage(params, callback) {
        state.decodeImageCalls.push(params);
        callback(resolve(state.decodeImageResult, params));
      },
      importSharedTexture(params, callback) {
        state.importSharedTextureCalls.push(params);
        callback(resolve(state.importSharedTextureResult, params));
      },
      startFrameLoop(params) {
        state.startFrameLoopCalls.push(params);
        return { ok: true };
      },
      stopFrameLoop() {
        state.stopFrameLoopCalls += 1;
        return { ok: true };
      },
      frameHandled() {
        state.frameHandledCalls += 1;
        return { ok: true };
      },
      reset() {
        state.resetCalls += 1;
        return { ok: true };
      },
    },
  };
  return state;
}

/**
 * The path `startFrameLoop` really takes on a device — Lynx's `GlobalEventEmitter`.
 *
 * Unlike the timer fallback it **can drive ticks synchronously**, which makes frame boundary verification
 * deterministic (a throwing callback is caught right there too).
 */
export function installFrameEmitter() {
  globalThis.lynx = { getJSModule: () => emitterModule };
  return {
    /** Drives one tick now. If the handler throws, it comes straight back up here. */
    tick(frame = { timestamp: 0, delta: 16 }) {
      emitGlobalEvent('webgpu:frame', frame);
    },
    /** Delivers any other global event native sends (`webgpu:canvaschange`, say). */
    emit(event, payload) {
      emitGlobalEvent(event, payload);
    },
    uninstall() {
      delete globalThis.lynx;
    },
  };
}

export async function makeDevice() {
  const adapter = await gpu.requestAdapter();
  return adapter.requestDevice();
}

/** The command array of the index-th execute call (negative counts from the end). */
export function commandsOf(state, index = -1) {
  const calls = state.executeCalls;
  const call = calls[index < 0 ? calls.length + index : index];
  return call ? call.commands : [];
}

/** A deterministic pseudo-random byte sequence — a failure has to be reproducible. */
export function randomBytes(length, seed = 1) {
  const bytes = new Uint8Array(length);
  let s = (seed >>> 0) || 1;
  for (let index = 0; index < length; index += 1) {
    s ^= s << 13;
    s >>>= 0;
    s ^= s >>> 17;
    s ^= s << 5;
    s >>>= 0;
    bytes[index] = s & 0xff;
  }
  return bytes;
}
