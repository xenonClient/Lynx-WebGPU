package org.lynxwebgpu.android

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.lynxwebgpu.core.WGPUError
import org.lynxwebgpu.core.WGPUResult

/** How the default provider reads a name that denotes a file — a path, or a `file://` URL. */
@RunWith(AndroidJUnit4::class)
class WGPUAndroidAssetProviderTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val root = File(context.cacheDir, "asset provider test")
    private val directory = File(root, "My Theme")
    private val file = File(directory, "sky@2x.png")
    private val contents = byteArrayOf(10, 20, 30, 40)

    @Before
    fun setUp() {
        directory.mkdirs()
        file.writeBytes(contents)
    }

    @After
    fun tearDown() {
        root.deleteRecursively()
    }

    private fun load(provider: WGPUAndroidAssetProvider, name: String): WGPUResult<ByteArray> {
        val done = CountDownLatch(1)
        var result: WGPUResult<ByteArray>? = null
        provider.loadAsset(name) {
            result = it
            done.countDown()
        }
        assertTrue("loadAsset never answered for $name", done.await(10, TimeUnit.SECONDS))
        return result!!
    }

    private fun bytes(result: WGPUResult<ByteArray>): ByteArray = when (result) {
        is WGPUResult.Success -> result.value
        is WGPUResult.Failure -> throw AssertionError("expected bytes, got ${result.error}")
    }

    private fun failure(result: WGPUResult<ByteArray>): WGPUError = when (result) {
        is WGPUResult.Success -> throw AssertionError("expected a failure, got ${result.value.size}B")
        is WGPUResult.Failure -> result.error
    }

    /** `Path.toUri()` and `Uri.fromFile()` escape what a URL cannot carry — the space in the directory here. */
    @Test
    fun aFileURLIsReadAsAURL() {
        val provider = WGPUAndroidAssetProvider(context)
        val url = file.toPath().toUri().toString()
        assertTrue("the test needs an escaped URL — $url", url.contains("My%20Theme"))

        assertArrayEquals(contents, bytes(load(provider, url)))
    }

    @Test
    fun aPathAndAnUnescapedFileURLAreTakenAsTheyAre() {
        val provider = WGPUAndroidAssetProvider(context)

        assertArrayEquals(contents, bytes(load(provider, file.absolutePath)))
        // Not a valid URL (a raw space) — read as the text after the scheme, as it always was.
        assertArrayEquals(contents, bytes(load(provider, "file://${file.absolutePath}")))
    }

    /** The allowed roots judge the file the URL names, not the URL's spelling. */
    @Test
    fun allowedRootsApplyToTheDecodedPath() {
        val url = file.toPath().toUri().toString()

        val inside = WGPUAndroidAssetProvider(context, allowedRoots = listOf(directory))
        assertArrayEquals(contents, bytes(load(inside, url)))

        val elsewhere = WGPUAndroidAssetProvider(context, allowedRoots = listOf(File(root, "Other")))
        assertEquals(WGPUError.Kind.Validation, failure(load(elsewhere, url)).kind)
    }
}
