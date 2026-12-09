/**
 * Queued batches **with no event emitter** — nothing native reports can reach the shim.
 *
 * Its own file on purpose: the shim registers its `webgpu:batchresult` listener once per page and keeps
 * it, so this state only exists in a process where no test has laid an emitter before.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { installNativeMock, makeDevice } from './helpers.mjs';

test('onSubmittedWorkDone does not hang where no result can come back', async () => {
  const state = installNativeMock({ emitter: false });
  const device = await makeDevice();
  device.createBuffer({ size: 16, usage: 0x40 });

  await device.queue.onSubmittedWorkDone();
  const last = state.executeCalls[state.executeCalls.length - 1];
  assert.equal(last.reply, false, 'asking for an answer nobody can hear would be pointless');
});

test('a batch is still queued with no emitter', async () => {
  const state = installNativeMock({ emitter: false });
  const device = await makeDevice();
  device.createBuffer({ size: 16, usage: 0x40 });
  device.queue.submit([]);

  assert.equal(state.executeCalls[state.executeCalls.length - 1].commands[0].op, 'createBuffer');
});
