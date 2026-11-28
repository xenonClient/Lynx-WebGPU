package org.lynxwebgpu.core

import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * Deferred reporting queue for asynchronous GPU failures — **filled by the completion handler
 * (arbitrary thread) and drained by the next batch.**
 *
 * A batch collects its errors before the commit, so GPU-side failures (out of memory, timeout,
 * device removal) structurally cannot be caught at that point. The completion handler gathers them
 * here instead and they ride out on the **next batch's result** — without this they would surface
 * nowhere at all and stay silent.
 *
 * The deferred-delivery model is itself part of the wire contract (`docs/COMMAND-STREAM.md` §2)
 * and every backend needs the same channel, which is why it lives here in Core — under Dawn this
 * is what the uncaptured-error callback fills.
 */
class WGPUDeferredErrorQueue {
    private val lock = ReentrantLock()
    private var pending = ArrayList<WGPUError>()

    /** Records a failure. Safe from any thread. */
    fun report(error: WGPUError) {
        lock.withLock { pending.add(error) }
    }

    /**
     * Takes the accumulated failures and clears them (the caller feeds them into this batch's
     * error collection).
     */
    fun drain(): List<WGPUError> = lock.withLock {
        if (pending.isEmpty()) return@withLock emptyList()
        val failures = pending
        pending = ArrayList()
        failures
    }
}
