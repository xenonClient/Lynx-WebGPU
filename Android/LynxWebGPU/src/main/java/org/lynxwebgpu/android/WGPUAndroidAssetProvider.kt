package org.lynxwebgpu.android

import android.content.Context
import java.io.File
import java.io.FileNotFoundException
import java.io.IOException
import java.net.URI
import java.net.URISyntaxException
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import org.lynxwebgpu.core.WGPUAssetProvider
import org.lynxwebgpu.core.WGPUError
import org.lynxwebgpu.core.WGPUResult

/**
 * The default asset provider — resolves files and registered in-memory data under one name. The
 * Android counterpart of iOS's `WGPUFileAssetProvider`, with the APK's `assets/` standing where the
 * app bundle does there.
 *
 * Resolution order:
 * 1. A name registered with [register] — the channel for things that arrive **as bytes rather than
 *    a file**, such as a photo picker's result.
 * 2. A `file://` URL (percent-escapes decoded) or an absolute path starting with `/` (used as-is).
 * 3. Anything else — a path relative to the APK's `assets/` (`"hdr-sample.bin"`, `"LUTs/neutral.cube"`).
 *
 * Access scope: **everything is allowed by default**. Supplying `allowedRoots` restricts case 2 (file
 * paths) to those directories — the comparison uses canonical paths, so `..` or a symlink cannot
 * escape. Cases 1 (registered) and 3 (assets) are host-controlled and unrestricted.
 *
 * @param allowedRoots directories file-path access is confined to. `null` allows everything.
 */
class WGPUAndroidAssetProvider(
    context: Context,
    allowedRoots: List<File>? = null,
) : WGPUAssetProvider {
    private val assets = context.applicationContext.assets
    // Canonicalized once here instead of on every comparison.
    private val allowedRoots: List<String>? = allowedRoots?.map { it.canonicalPath }
    private val registered = ConcurrentHashMap<String, ByteArray>()

    // --- Registering in-memory data (for the host app) ---------------------------------------

    /** Binds in-memory bytes to a name. JS calling `loadAsset` with that name receives them. */
    fun register(data: ByteArray, name: String) {
        registered[name] = data
    }

    fun unregister(name: String) {
        registered.remove(name)
    }

    // --- Resolution --------------------------------------------------------------------------

    override fun loadAsset(name: String, completion: (WGPUResult<ByteArray>) -> Unit) {
        if (name.isEmpty()) {
            completion(WGPUResult.Failure(WGPUError.validation("asset name is required")))
            return
        }

        // Already in memory, so there is no reason to hand it to another thread.
        registered[name]?.let {
            completion(WGPUResult.Success(it))
            return
        }

        val file = filePath(name)
        if (file != null) {
            if (!isAllowed(file)) {
                completion(
                    WGPUResult.Failure(WGPUError.validation("path is outside the allowed directories: $name"))
                )
                return
            }
            readInBackground(name, completion) { file.readBytes() }
            return
        }

        val components = name.split('/').filter { it.isNotEmpty() }
        // There is no reason to climb out of the assets — `..` and hidden names count as tampering.
        if (components.isEmpty() || components.any { it == ".." || it.startsWith(".") }) {
            completion(WGPUResult.Failure(WGPUError.validation("'$name' is not in the bundle")))
            return
        }
        val assetPath = components.joinToString("/")
        readInBackground(name, completion) { assets.open(assetPath).use { it.readBytes() } }
    }

    /** Turns a name into a file when it denotes a file path. Otherwise `null` — treated as an asset name. */
    private fun filePath(name: String): File? = when {
        name.startsWith("file://") -> File(pathOfFileURL(name))
        name.startsWith("/") -> File(name)
        else -> null
    }

    /**
     * The path a `file://` URL names — **read as a URL**, so percent-escapes are decoded
     * (`…/My%20Theme/sky.png` is the file `My Theme/sky.png`). That is what `Path.toUri()` and
     * `Uri.fromFile()` produce, and what iOS's provider does with the same string (`URL(string:)`).
     *
     * A string that is not a valid URL (a raw space, a stray `%`) is taken as it always was: the text
     * after the scheme, untouched.
     */
    private fun pathOfFileURL(name: String): String {
        val literal = name.removePrefix("file://")
        return try {
            URI(name).path?.takeIf { it.isNotEmpty() } ?: literal
        } catch (_: URISyntaxException) {
            literal
        }
    }

    private fun isAllowed(file: File): Boolean {
        val roots = allowedRoots ?: return true
        val resolved = try {
            file.canonicalPath
        } catch (_: IOException) {
            return false
        }
        return roots.any { root -> resolved == root || resolved.startsWith(if (root.endsWith("/")) root else "$root/") }
    }

    private fun readInBackground(
        description: String,
        completion: (WGPUResult<ByteArray>) -> Unit,
        read: () -> ByteArray,
    ) {
        // A file can run to several MB, so it is never read synchronously on the JS thread.
        io.execute {
            val result = try {
                WGPUResult.Success(read())
            } catch (_: FileNotFoundException) {
                WGPUResult.Failure(WGPUError.validation("'$description' is not in the bundle"))
            } catch (error: IOException) {
                WGPUResult.Failure(WGPUError.backend("could not read asset '$description': $error"))
            } catch (error: SecurityException) {
                WGPUResult.Failure(WGPUError.backend("could not read asset '$description': $error"))
            } catch (_: OutOfMemoryError) {
                WGPUResult.Failure(WGPUError.outOfMemory("asset '$description' does not fit in memory"))
            }
            completion(result)
        }
    }

    private companion object {
        val io: Executor = Executors.newCachedThreadPool { runnable ->
            Thread(runnable, "LynxWebGPU-Assets").apply { isDaemon = true }
        }
    }
}
