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
