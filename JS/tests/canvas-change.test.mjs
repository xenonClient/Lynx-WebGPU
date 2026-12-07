/**
 * `webgpu:canvaschange` — native telling the shim that the surface under a canvas changed.
 *
 * The size cache used to be corrected only by a submission **response**, so the first frame after a
 * resize was always built for the old size: a depth texture of the old size beside a canvas texture
 * of the new one, a render pass the backend rejects, and a canvas that shows nothing for that frame
 * (for good, in code that reads the size once). The event empties the cache before that frame starts.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import gpu, { startFrameLoop } from '../webgpu.js';
import { installNativeMock, makeDevice, installFrameEmitter } from './helpers.mjs';

/** Lays the global event emitter, runs the body, and always removes it. */
function withEmitter(body) {
  return async () => {
    const emitter = installFrameEmitter();
    try {
      await body(emitter);
    } finally {
      emitter.uninstall();
    }
  };
}

/** A native whose canvas has `size` — mutate it to move the surface. `canvasInfo` and `execute` agree. */
function mockWithCanvas(canvasId, size) {
  return installNativeMock({
    canvasInfoResult: () => ({ ok: true, width: size.width, height: size.height, format: 'bgra8unorm' }),
    executeResult: (payload) => ({
      ok: true,
      commandCount: payload.commands.length,
      canvases: size.width > 0 ? { [canvasId]: { width: size.width, height: size.height } } : {},
    }),
  });
}

test('a canvas change makes the next getSize ask native — before any submission', withEmitter(async (emitter) => {
  const size = { width: 2208, height: 1840 };
  const state = mockWithCanvas('change-size', size);
  const device = await makeDevice();
  const context = gpu.getCanvasContext('change-size');
  context.configure({ device, format: 'bgra8unorm' });
  assert.deepEqual(context.getSize(), { width: 2208, height: 1840 });
  assert.equal(state.canvasInfoCalls, 1);

  // The window moved to the other display of a foldable.
  size.width = 1080;
  size.height = 2092;
  emitter.emit('webgpu:canvaschange', { canvas: 'change-size' });

  assert.deepEqual(context.getSize(), { width: 1080, height: 2092 }, 'right on the first query, with no frame lost');
  assert.equal(state.canvasInfoCalls, 2, 'one synchronous query per change');
  context.getSize();
  assert.equal(state.canvasInfoCalls, 2, 'and it is cached again');
}));

test('the first frame after a canvas change is built for the new size', withEmitter(async (emitter) => {
  const size = { width: 400, height: 300 };
  mockWithCanvas('change-frame', size);
  const device = await makeDevice();
  const context = gpu.getCanvasContext('change-frame');
  context.configure({ device, format: 'bgra8unorm' });

  /** @type {Array<{canvas: {width: number, height: number}, texture: {width: number, height: number}}>} */
  const frames = [];
  const stop = startFrameLoop(() => {
    const canvas = context.getSize();
    const texture = context.getCurrentTexture();
    frames.push({ canvas, texture: { width: texture.width, height: texture.height } });
    device.queue.submit([]);
  });
  try {
    emitter.tick();
    size.width = 300;
    size.height = 400;
    // Native applies a resize at a frame boundary and announces it ahead of that frame's event.
    emitter.emit('webgpu:canvaschange', { canvas: 'change-frame' });
    emitter.tick();
  } finally {
    stop();
  }

  assert.deepEqual(frames[0], { canvas: { width: 400, height: 300 }, texture: { width: 400, height: 300 } });
  assert.deepEqual(
    frames[1],
    { canvas: { width: 300, height: 400 }, texture: { width: 300, height: 400 } },
    'what a scene sizes its depth texture by and the canvas texture agree in the very first frame',
  );
}));

test('a canvas change expires the current texture', withEmitter(async (emitter) => {
  const size = { width: 64, height: 64 };
  mockWithCanvas('change-expire', size);
  const device = await makeDevice();
  const context = gpu.getCanvasContext('change-expire');
  context.configure({ device, format: 'bgra8unorm' });

  const before = context.getCurrentTexture();
  assert.equal(context.getCurrentTexture(), before, 'the same object until it expires');

  size.width = 128;
  emitter.emit('webgpu:canvaschange', { canvas: 'change-expire' });

  const after = context.getCurrentTexture();
  assert.notEqual(after, before, 'the spec expires the current texture when the drawing buffer is replaced');
  assert.equal(after.width, 128);
}));

test('a surface going away reads as size 0, and coming back as its new size', withEmitter(async (emitter) => {
  const size = { width: 500, height: 500 };
  const state = mockWithCanvas('change-gone', size);
  const device = await makeDevice();
  const context = gpu.getCanvasContext('change-gone');
  context.configure({ device, format: 'bgra8unorm' });
  assert.deepEqual(context.getSize(), { width: 500, height: 500 });

  // The app left the screen — the platform took the surface.
  size.width = 0;
  size.height = 0;
  emitter.emit('webgpu:canvaschange', { canvas: 'change-gone' });
  assert.deepEqual(context.getSize(), { width: 0, height: 0 }, 'a frame loop skips drawing on 0, as before layout');
  const whileGone = state.canvasInfoCalls;
  context.getSize();
  assert.equal(state.canvasInfoCalls, whileGone + 1, 'size 0 is never cached, so the return is seen without an event too');

  // It came back on a display of another size.
  size.width = 700;
  size.height = 900;
  emitter.emit('webgpu:canvaschange', { canvas: 'change-gone' });
  assert.deepEqual(context.getSize(), { width: 700, height: 900 });
}));

test('a change to one canvas leaves the others alone', withEmitter(async (emitter) => {
  const state = mockWithCanvas('change-a', { width: 10, height: 20 });
  const device = await makeDevice();
  const a = gpu.getCanvasContext('change-a');
  const b = gpu.getCanvasContext('change-b');
  a.configure({ device, format: 'bgra8unorm' });
  b.configure({ device, format: 'bgra8unorm' });
  const texture = a.getCurrentTexture();
  const calls = state.canvasInfoCalls;

  emitter.emit('webgpu:canvaschange', { canvas: 'change-b' });

  a.getSize();
  assert.equal(state.canvasInfoCalls, calls, "the other canvas's cache is untouched");
  assert.equal(a.getCurrentTexture(), texture, 'and so is its current texture');
}));

test('a malformed canvas change is ignored', withEmitter(async (emitter) => {
  const state = mockWithCanvas('change-odd', { width: 10, height: 10 });
  const device = await makeDevice();
  const context = gpu.getCanvasContext('change-odd');
  context.configure({ device, format: 'bgra8unorm' });
  const calls = state.canvasInfoCalls;

  assert.doesNotThrow(() => emitter.emit('webgpu:canvaschange', undefined));
  assert.doesNotThrow(() => emitter.emit('webgpu:canvaschange', {}));
  assert.doesNotThrow(() => emitter.emit('webgpu:canvaschange', { canvas: 7 }));
  assert.doesNotThrow(() => emitter.emit('webgpu:canvaschange', { canvas: 'nobody-made-this-context' }));

  context.getSize();
  assert.equal(state.canvasInfoCalls, calls);
}));

test('without an emitter a context still works — the cache follows submission responses', async () => {
  const size = { width: 30, height: 40 };
  mockWithCanvas('change-no-emitter', size);
  const device = await makeDevice();
  const context = gpu.getCanvasContext('change-no-emitter');
  context.configure({ device, format: 'bgra8unorm' });

  size.width = 60;
  context.getCurrentTexture();
  device.queue.submit([]);
  assert.deepEqual(context.getSize(), { width: 60, height: 40 });
});
