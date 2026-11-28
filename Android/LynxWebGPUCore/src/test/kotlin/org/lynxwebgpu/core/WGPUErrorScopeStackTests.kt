package org.lynxwebgpu.core

import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The error scope stack, batch result assembler and deferred failure queue — wire policy verified with no GPU.
 *
 * Here it is the contract of **the Core types alone** — what must hold when an external runtime takes only these types.
 *
 * The Kotlin counterpart of iOS's `WGPUErrorScopeStackTests`.
 */
class WGPUErrorScopeStackTests {

    // --- Scope stack -------------------------------------------------------------------------

    @Test
    fun test_poppingAnEmptyStackIsUnmatched() {
        val stack = WGPUErrorScopeStack()
        assertEquals(WGPUPoppedErrorScope.Unmatched, stack.pop())
    }

    @Test
    fun test_aScopeThatCaughtNothingClosesClean() {
        val stack = WGPUErrorScopeStack()
        stack.push(WGPUErrorFilter.Validation)
        assertEquals(WGPUPoppedErrorScope.Clean, stack.pop())
    }

    @Test
    fun test_aMatchingFilterCatchesAndKeepsItOutOfErrors() {
        val stack = WGPUErrorScopeStack()
        stack.push(WGPUErrorFilter.Validation)
        val error = WGPUError.validation("bad argument")
        assertTrue(stack.capture(error))
        assertEquals(WGPUPoppedErrorScope.Captured(error), stack.pop())
    }

    @Test
    fun test_aNonMatchingFilterDoesNotCatch() {
        val stack = WGPUErrorScopeStack()
        stack.push(WGPUErrorFilter.OutOfMemory)
        assertFalse(stack.capture(WGPUError.validation("bad argument")))
        assertEquals(WGPUPoppedErrorScope.Clean, stack.pop())
    }

    @Test
    fun test_innermostScopeCatchesFirst() {
        val stack = WGPUErrorScopeStack()
        stack.push(WGPUErrorFilter.Validation)   // outer
        stack.push(WGPUErrorFilter.Validation)   // inner
        val error = WGPUError.validation("the inner one must catch")
        assertTrue(stack.capture(error))
        assertEquals(WGPUPoppedErrorScope.Captured(error), stack.pop())   // inner
        assertEquals(WGPUPoppedErrorScope.Clean, stack.pop())             // the outer one is empty
    }

    @Test
    fun test_aScopeReturnsOnlyTheFirstErrorItCaught() {
        val stack = WGPUErrorScopeStack()
        stack.push(WGPUErrorFilter.Validation)
        val first = WGPUError.validation("first")
        assertTrue(stack.capture(first))
        assertTrue(stack.capture(WGPUError.validation("second")))   // it is caught (but not propagated)
        assertEquals(WGPUPoppedErrorScope.Captured(first), stack.pop())
    }

    @Test
    fun test_aPlaceholderCatchesNothingAndOnlyHoldsDepth() {
        val stack = WGPUErrorScopeStack()
        stack.push(WGPUErrorFilter.Validation)   // outer
        stack.push(null)                         // placeholder (filter parsing failed)
        val error = WGPUError.validation("the outer one catches")
        assertTrue(stack.capture(error))
        assertEquals(WGPUPoppedErrorScope.Clean, stack.pop())             // placeholder
        assertEquals(WGPUPoppedErrorScope.Captured(error), stack.pop())   // outer
    }

    @Test
    fun test_filterMappingSplitsFourErrorKindsIntoThreeFilters() {
        // The basis is the WGPUErrorFilter.captures docs — validation takes unsupported, internal takes backend.
        val validation = WGPUErrorScopeStack()
        validation.push(WGPUErrorFilter.Validation)
        assertTrue(validation.capture(WGPUError.unsupported("a feature not done yet")))

        val internalScope = WGPUErrorScopeStack()
        internalScope.push(WGPUErrorFilter.Internal)
        assertTrue(internalScope.capture(WGPUError.backend("internal Metal failure")))
        assertFalse(internalScope.capture(WGPUError.validation("internal cannot catch validation")))
    }

    @Test
    fun test_afterDiscardAllNothingIsCaughtAndPopIsUnmatched() {
        val stack = WGPUErrorScopeStack()
        stack.push(WGPUErrorFilter.Validation)
        stack.discardAll()
        assertEquals(0, stack.depth)
        assertFalse(stack.capture(WGPUError.validation("a discarded scope")))
        assertEquals(WGPUPoppedErrorScope.Unmatched, stack.pop())
    }

    // --- Serializing the pop result ----------------------------------------------------------

    @Test
    fun test_thePayloadShapeOfAPopResult() {
        // iOS carries an NSNull here; on this side the clean slot is a plain null.
        assertNull(WGPUPoppedErrorScope.Clean.payload)

        val error = WGPUError.validation("caught error", "commands[0]")
        val captured = WGPUPoppedErrorScope.Captured(error).payload as? Map<*, *>
        assertEquals("validation", captured?.get("kind"))
        assertEquals("caught error", captured?.get("message"))
        assertEquals("commands[0]", captured?.get("path"))

        val unmatched = WGPUPoppedErrorScope.Unmatched.payload as? Map<*, *>
        assertEquals(true, unmatched?.get("rejected"))
    }

    // --- Batch result assembly ---------------------------------------------------------------

    @Test
    fun test_cleanBatchCarriesOnlyTheThreeRequiredKeys() {
        val payload = WGPUBatchResult(commandCount = 3, liveObjectCount = 7).payload
        assertEquals(true, payload["ok"])
        assertEquals(3L, payload["commandCount"])
        assertEquals(7L, payload["objects"])
        // An empty array omits the key entirely — the omission is the contract.
        assertFalse(payload.containsKey("errors"))
        assertFalse(payload.containsKey("canvases"))
        assertFalse(payload.containsKey("errorScopes"))
    }

    @Test
    fun test_withErrorsOkIsFalseAndErrorsAreCarried() {
        val payload = WGPUBatchResult(
            commandCount = 1, liveObjectCount = 0,
            errors = listOf(WGPUError.validation("broken command", "commands[0].draw")),
        ).payload
        assertEquals(false, payload["ok"])
        val errors = payload["errors"] as? List<*>
        assertEquals(1, errors?.size)
        assertEquals("commands[0].draw", (errors?.firstOrNull() as? Map<*, *>)?.get("path"))
    }

    @Test
    fun test_aCaughtErrorLeavesThroughErrorScopesNotErrors() {
        // A miniature of the interpreter flow: when capture is true it stays out of errors and leaves only as a pop result.
        val stack = WGPUErrorScopeStack()
        stack.push(WGPUErrorFilter.Validation)
        val error = WGPUError.validation("the scope caught it")
        assertTrue(stack.capture(error))

        val payload = WGPUBatchResult(
            commandCount = 2, liveObjectCount = 0, poppedScopes = listOf(stack.pop()),
        ).payload
        assertEquals(true, payload["ok"])   // a caught error does not break ok
        assertFalse(payload.containsKey("errors"))
        val scopes = payload["errorScopes"] as? List<*>
        assertEquals(1, scopes?.size)
        assertEquals("the scope caught it", (scopes?.firstOrNull() as? Map<*, *>)?.get("message"))
    }

    @Test
    fun test_errorScopesKeepsThePopOrder() {
        val payload = WGPUBatchResult(
            commandCount = 0, liveObjectCount = 0,
            poppedScopes = listOf(
                WGPUPoppedErrorScope.Clean,
                WGPUPoppedErrorScope.Captured(WGPUError.validation("second pop")),
                WGPUPoppedErrorScope.Unmatched,
            ),
        ).payload
        val scopes = payload["errorScopes"] as? List<*>
        // The clean scope is a null **element** — three slots, not two.
        assertEquals(3, scopes?.size)
        assertNull(scopes?.get(0))
        assertEquals("second pop", (scopes?.get(1) as? Map<*, *>)?.get("message"))
        assertEquals(true, (scopes?.get(2) as? Map<*, *>)?.get("rejected"))
    }

    @Test
    fun test_canvasesCarriesThePixelSizePerIdentifier() {
        val payload = WGPUBatchResult(
            commandCount = 1, liveObjectCount = 0,
            canvases = mapOf("main" to WGPUCanvasReport(width = 390, height = 844)),
        ).payload
        val canvases = payload["canvases"] as? Map<*, *>
        val main = canvases?.get("main") as? Map<*, *>
        assertEquals(390L, main?.get("width"))
        assertEquals(844L, main?.get("height"))
    }

    @Test
    fun test_aTopLevelFailureCarriesOnlyOkAndErrors() {
        val payload = WGPUBatchResult.failure(listOf(WGPUError.validation("no commands array")))
        assertEquals(false, payload["ok"])
        assertEquals(1, (payload["errors"] as? List<*>)?.size)
        // No command was seen, so there must be no batch result keys.
        assertFalse(payload.containsKey("commandCount"))
        assertFalse(payload.containsKey("objects"))
    }

    // --- Deferred failure queue --------------------------------------------------------------

    @Test
    fun test_theDeferredQueueEmptiesOnDrain() {
        val queue = WGPUDeferredErrorQueue()
        queue.report(WGPUError.backend("GPU work failed"))
        assertEquals(1, queue.drain().size)
        assertTrue(queue.drain().isEmpty())
    }

    @Test
    fun test_theDeferredQueueLosesNoReportFromAnyThread() {
        val queue = WGPUDeferredErrorQueue()
        concurrentPerform(iterations = 64) { index ->
            queue.report(WGPUError.backend("failure $index"))
        }
        assertEquals(64, queue.drain().size)
    }
}

/**
 * Runs `work` once per index across a thread pool and waits for all of them — the stand-in for
 * `DispatchQueue.concurrentPerform`. Every task is held at a gate until all are queued, so they
 * actually contend instead of running one after another.
 */
private fun concurrentPerform(iterations: Int, work: (Int) -> Unit) {
    val pool = Executors.newFixedThreadPool(8)
    val gate = CountDownLatch(1)
    try {
        val tasks = (0 until iterations).map { index ->
            pool.submit(Runnable {
                gate.await()
                work(index)
            })
        }
        gate.countDown()
        // `get` rethrows whatever a task threw, so a failure inside `work` fails the test.
        tasks.forEach { it.get(30, TimeUnit.SECONDS) }
    } finally {
        pool.shutdownNow()
    }
}
