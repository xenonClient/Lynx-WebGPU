/**
 * Queued batches — `executeAsync` returns nothing, and what a batch has to report arrives **later** in the
 * `webgpu:batchresult` global event.
 *
 * The other tests let the mock answer in place. These hold the answers back (`state.deferResults`) and
 * deliver them by hand, to pin what must be true of a host that answers whenever it gets to it: a result
 * finds its Promises by batch number, its errors find their device by recorder number, and a clean batch
 * asks for no answer at all.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import gpu from '../webgpu.js';
import { installNativeMock, makeDevice, emitGlobalEvent } from './helpers.mjs';

/** Lets the microtasks queued so far run — a settled Promise's `then` has fired after this. */
const settle = () => new Promise((resolve) => setImmediate(resolve));

test('a batch carries its batch and recorder numbers, and a clean batch asks for no answer', async () => {
  const state = installNativeMock();
  const device = await makeDevice();
  device.createBuffer({ size: 16, usage: 0x40 });
  device.queue.submit([]);
  device.createBuffer({ size: 16, usage: 0x40 });
  device.queue.submit([]);

  const [first, second] = state.executeCalls.slice(-2);
  assert.equal(typeof first.batch, 'number');
  assert.equal(second.batch, first.batch + 1, 'batch numbers count up');
  assert.equal(first.recorder, second.recorder, 'one device, one recorder number');
  assert.equal(first.reply, false, 'nothing waits on this batch — native need not answer');
});

test('a batch that pops an error scope asks for its answer', async () => {
  const state = installNativeMock({ executeResult: { ok: true, errorScopes: [null] } });
  const device = await makeDevice();
  device.pushErrorScope('validation');
  await device.popErrorScope();

  assert.equal(state.executeCalls[state.executeCalls.length - 1].reply, true);
});

test('popErrorScope stays pending until the result event arrives', async () => {
  const captured = { kind: 'validation', message: 'late' };
  const state = installNativeMock({ executeResult: { ok: true, errorScopes: [captured] } });
  const device = await makeDevice();
  state.deferResults = true;

  device.pushErrorScope('validation');
  let resolved;
  device.popErrorScope().then((error) => { resolved = { error }; });
  await settle();
  assert.equal(resolved, undefined, 'executeAsync returning is not the batch having run');

  state.deliverResults();
  await settle();
  assert.deepEqual(resolved, { error: captured });
});

test('results delivered out of order still reach the batch that owes them', async () => {
  const state = installNativeMock({
    executeResult: (payload) => ({
      ok: true,
      errorScopes: [{ kind: 'validation', message: `batch ${payload.batch}` }],
    }),
  });
  const device = await makeDevice();
  state.deferResults = true;

  device.pushErrorScope('validation');
  const first = device.popErrorScope();
  device.pushErrorScope('validation');
  const second = device.popErrorScope();
  const [firstBatch, secondBatch] = state.executeCalls.slice(-2).map((call) => call.batch);

  state.heldResults.reverse();
  state.deliverResults();
  assert.equal((await first).message, `batch ${firstBatch}`);
  assert.equal((await second).message, `batch ${secondBatch}`);
});

test('a late uncaptured error reaches the device that recorded the batch', async () => {
  const state = installNativeMock({
    executeResult: { ok: false, errors: [{ kind: 'validation', message: 'bad draw' }] },
  });
  const one = await makeDevice();
  const two = await makeDevice();
  /** @type {string[]} */
  const seen = [];
  one.addEventListener('uncapturederror', (event) => seen.push(`one: ${event.error.message}`));
  two.addEventListener('uncapturederror', (event) => seen.push(`two: ${event.error.message}`));
  state.deferResults = true;

  two.createBuffer({ size: 16, usage: 0x40 });
  two.queue.submit([]);
  assert.deepEqual(seen, [], 'nothing is known until native answers');

  state.deliverResults();
  assert.deepEqual(seen, ['two: bad draw']);
});

test('a canvas size in a result refreshes the size cache', async () => {
  const state = installNativeMock({ canvasInfoResult: { ok: true, width: 100, height: 50, format: 'bgra8unorm' } });
  const device = await makeDevice();
  const context = gpu.getCanvasContext('batch-result-canvas');
  context.configure({ device, format: 'bgra8unorm' });
  assert.deepEqual(context.getSize(), { width: 100, height: 50 });
  const queries = state.canvasInfoCalls;

  emitGlobalEvent('webgpu:batchresult', {
    batch: 0,
    canvases: { 'batch-result-canvas': { width: 640, height: 480 } },
  });
  assert.deepEqual(context.getSize(), { width: 640, height: 480 });
  assert.equal(state.canvasInfoCalls, queries, 'the size came with the result — no synchronous query');
});

test('a result for an unknown batch is ignored', async () => {
  installNativeMock();
  await makeDevice();
  assert.doesNotThrow(() => emitGlobalEvent('webgpu:batchresult', { batch: 987654321, errorScopes: [null] }));
  assert.doesNotThrow(() => emitGlobalEvent('webgpu:batchresult', undefined));
});

test('a bridge call that throws settles the waiting scope and reports the failure', async () => {
  installNativeMock();
  const device = await makeDevice();
  /** @type {string[]} */
  const reported = [];
  device.addEventListener('uncapturederror', (event) => reported.push(event.error.message));
  globalThis.NativeModules.WebGPU.executeAsync = () => {
    throw new Error('bridge down');
  };

  device.pushErrorScope('validation');
  assert.equal(await device.popErrorScope(), null, 'a Promise must not be left pending');
  assert.equal(reported.length, 1);
  assert.match(reported[0], /bridge down/);
});

test('onSubmittedWorkDone resolves once native reports the batch done', async () => {
  const state = installNativeMock({ executeResult: { ok: true, objects: 7 } });
  const device = await makeDevice();
  state.deferResults = true;

  device.createBuffer({ size: 16, usage: 0x40 });
  let done = false;
  device.queue.onSubmittedWorkDone().then(() => { done = true; });
  await settle();
  assert.equal(done, false, 'the batch is queued — it has not run yet');
  assert.equal(state.executeCalls[state.executeCalls.length - 1].reply, true, 'it asks for the answer');
  assert.equal(device.liveObjectCount, undefined);

  state.deliverResults();
  await settle();
  assert.equal(done, true);
  assert.equal(device.liveObjectCount, 7, 'the live object count came with the result');
});

test('onSubmittedWorkDone sends a batch even with nothing pending', async () => {
  const state = installNativeMock();
  const device = await makeDevice();
  device.queue.submit([]);
  const before = state.executeCalls.length;

  await device.queue.onSubmittedWorkDone();
  assert.equal(state.executeCalls.length, before + 1, 'an empty batch carries the question');
  assert.deepEqual(state.executeCalls[before].commands, []);
});

// --- One bridge crossing per frame tick ---------------------------------------------------------

/** Runs `frame` as one frame tick through the native ticker's event. */
async function inOneTick(frame) {
  const { startFrameLoop } = await import('../webgpu.js');
  const stop = startFrameLoop(frame);
  try {
    emitGlobalEvent('webgpu:frame', { timestamp: 0, delta: 16 });
  } finally {
    stop();
  }
}

test('the batches of one frame tick cross the bridge in one call, still as separate batches in order', async () => {
  const state = installNativeMock();
  const device = await makeDevice();
  device.queue.submit([]);
  state.bridgeCalls.length = 0;
  const before = state.executeCalls.length;

  await inOneTick(() => {
    for (let pass = 0; pass < 3; pass += 1) {
      device.createBuffer({ size: 16 + pass, usage: 0x40 });
      device.queue.submit([]);
      assert.equal(state.bridgeCalls.length, 0, 'nothing crosses before the tick ends');
    }
  });

  // Three submissions and the tick's closing present — four batches, one crossing.
  assert.deepEqual(state.bridgeCalls, [4], 'one crossing carried the whole frame');
  const frame = state.executeCalls.slice(before);
  assert.deepEqual(frame.slice(0, 3).map((call) => call.commands[0].size), [16, 17, 18], 'in the order they were recorded');
  assert.deepEqual(frame.slice(0, 3).map((call) => call.present), [false, false, false]);
  assert.deepEqual(frame[3].commands, []);
  assert.equal(frame[3].present, true, 'the present is the last batch of the frame');
});

test('outside a frame tick every batch crosses at once', async () => {
  const state = installNativeMock();
  const device = await makeDevice();
  state.bridgeCalls.length = 0;

  device.createBuffer({ size: 16, usage: 0x40 });
  device.queue.submit([]);
  assert.deepEqual(state.bridgeCalls, [1]);
  device.createBuffer({ size: 16, usage: 0x40 });
  device.queue.submit([]);
  assert.deepEqual(state.bridgeCalls, [1, 1]);
});

test('a batch something waits on is not held to the tick end, and takes the earlier ones along', async () => {
  const state = installNativeMock({ executeResult: (payload) => (payload.reply ? { ok: true, errorScopes: [null] } : { ok: true }) });
  const device = await makeDevice();
  state.bridgeCalls.length = 0;
  let scope;

  await inOneTick(() => {
    device.createBuffer({ size: 16, usage: 0x40 });
    device.queue.submit([]);
    device.pushErrorScope('validation');
    scope = device.popErrorScope();
    assert.deepEqual(state.bridgeCalls, [2], 'the earlier batch went with it — order is kept');
  });

  assert.equal(await scope, null);
});

test('a read inside a tick sends what was gathered before it asks to read', async () => {
  const state = installNativeMock({ readBufferResult: { ok: true, data: new ArrayBuffer(16) } });
  const device = await makeDevice();
  const buffer = device.createBuffer({ size: 16, usage: 0x1 | 0x8 });
  device.queue.submit([]);
  state.bridgeCalls.length = 0;
  const batchesBefore = state.executeCalls.length;
  let pending;

  await inOneTick(() => {
    device.createBuffer({ size: 32, usage: 0x40 });
    device.queue.submit([]);
    pending = buffer.mapAsync(0x1);
    assert.ok(state.executeCalls.length > batchesBefore, 'the gathered batch is in the queue ahead of the read');
    assert.equal(state.readBufferCalls.length, 1);
  });

  await pending;
});

test('a failing bridge call settles everything its batches owed', async () => {
  installNativeMock();
  const device = await makeDevice();
  /** @type {string[]} */
  const reported = [];
  device.addEventListener('uncapturederror', (event) => reported.push(event.error.message));
  globalThis.NativeModules.WebGPU.executeAsync = () => {
    throw new Error('bridge down');
  };
  let done = false;

  await inOneTick(() => {
    device.createBuffer({ size: 16, usage: 0x40 });
    device.queue.submit([]);
    device.createBuffer({ size: 16, usage: 0x40 });
    device.queue.submit([]);
  });
  device.queue.onSubmittedWorkDone().then(() => { done = true; });
  await settle();

  assert.equal(done, true, 'a Promise must not be left pending');
  assert.ok(reported.length >= 1 && reported.length <= 2, `one report per failed call (got ${reported.length})`);
  assert.match(reported[0], /bridge down/);
});
