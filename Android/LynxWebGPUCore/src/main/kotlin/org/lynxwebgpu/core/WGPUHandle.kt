package org.lynxwebgpu.core

import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * Integer handle pointing at a GPU object.
 *
 * Handles are **issued by the client (JS)**. Creating an object never waits for a native round
 * trip, so JS can record `createBuffer` → `writeBuffer` → `setVertexBuffer` back to back in a single
 * batch (the same model as the Dawn wire — `docs/ARCHITECTURE.md` §3).
 */
@JvmInline
value class WGPUHandle(val rawValue: Long) {
    override fun toString(): String = "#$rawValue"
}

/**
 * Handle → GPU object mapping.
 *
 * Command interpretation runs on the JS thread while resource release and canvas resizing can run on
 * the main thread, so every access is wrapped in a lock. Inside the locked section we only touch the
 * map — never GPU work.
 */
class WGPUObjectRegistry {
    private val storage = HashMap<WGPUHandle, Any>()
    private var warnedThreshold = 0
    /** How many times a live handle was overwritten — a sign that handle issuance is broken. */
    private var displacedCount = 0
    private val lock = ReentrantLock()

    /**
     * Registers an object under a handle.
     *
     * @return the object that was already registered there, if any — **the caller owns releasing it.**
     *   (On iOS the displaced object is simply dropped and ARC releases it; nothing does that here.)
     */
    fun insert(`object`: Any, handle: WGPUHandle): Any? {
        var crossed: Int? = null
        val displaced: Any?
        lock.withLock {
            displaced = storage.put(handle, `object`)
            if (displaced != null) displacedCount += 1
            val threshold = if (warnedThreshold == 0) growthWarningFloor else warnedThreshold * 2
            if (storage.size >= threshold) {
                warnedThreshold = threshold
                crossed = threshold
            }
        }

        // Overwriting a live handle means **handle issuance is broken.** JS mints the handles, so we
        // don't reject it here (hand-written command streams keep their freedom), but letting it pass
        // silently leaves only the symptom — "my buffer became someone else's texture" — with the
        // cause gone.
        if (displaced != null) {
            WGPULog.registry.warning(
                "Handle $handle was already in use (${displaced.javaClass.simpleName} → " +
                    "${`object`.javaClass.simpleName}). The previous object disappears here — check whether " +
                    "the handle allocator is reusing numbers (a per-device counter makes the second device " +
                    "start over at 1)."
            )
        }

        crossed?.let {
            WGPULog.registry.warning(
                "Live GPU objects passed $it — destroy() is probably missing. If you build a " +
                    "createView/createBindGroup every frame, either build it once at setup or destroy() it " +
                    "at the end of the frame (the JS GC does not know the native lifetime behind an " +
                    "integer handle)."
            )
        }
        return displaced
    }

    fun contains(handle: WGPUHandle): Boolean = lock.withLock { storage.containsKey(handle) }

    fun remove(handle: WGPUHandle): Any? = lock.withLock { storage.remove(handle) }

    /** Removes everything and hands the objects back — the caller releases them outside the lock. */
    fun removeAll(): List<Any> = lock.withLock {
        val objects = storage.values.toList()
        storage.clear()
        warnedThreshold = 0
        displacedCount = 0
        objects
    }

    /**
     * How many times a live handle was overwritten. Non-zero means **the handle allocator is reusing
     * numbers** — it never surfaces as an error, only as a swapped object, so without this counter
     * there is no way to track down the cause.
     */
    val displacedHandleCount: Int get() = lock.withLock { displacedCount }

    /** Test observation hook — the threshold we last warned at (0 means never). */
    internal val lastWarnedThreshold: Int get() = lock.withLock { warnedThreshold }

    val count: Int get() = lock.withLock { storage.size }

    /** The object behind a handle with no type expectation, or null. */
    fun peek(handle: WGPUHandle): Any? = lock.withLock { storage[handle] }

    /** Recovers a handle as the expected type. Missing or mistyped is a validation error. */
    fun <T : Any> lookup(handle: WGPUHandle, type: Class<T>, kind: String, path: String? = null): T {
        val `object` = lock.withLock { storage[handle] }
            ?: throw WGPUError.validation(
                "$kind $handle does not exist (already destroyed, or never created)", path
            )
        if (!type.isInstance(`object`)) {
            throw WGPUError.validation(
                "$handle is not a $kind (actual: ${`object`.javaClass.simpleName})", path
            )
        }
        return type.cast(`object`)!!
    }

    inline fun <reified T : Any> lookup(handle: WGPUHandle, kind: String, path: String? = null): T =
        lookup(handle, T::class.java, kind, path)

    companion object {
        /**
         * Past this count we start warning (and again on every doubling after that). Handles are plain
         * integers, so the JS GC knows nothing about native lifetimes — the common web idiom of building
         * a createView/createBindGroup every frame and forgetting destroy piles up here without bound.
         */
        const val growthWarningFloor = 4096
    }
}
