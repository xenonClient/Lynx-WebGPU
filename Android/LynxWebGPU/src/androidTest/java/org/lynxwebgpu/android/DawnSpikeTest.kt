package org.lynxwebgpu.android

import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.webgpu.BackendType
import androidx.webgpu.BufferUsage
import androidx.webgpu.DeviceLostCallback
import androidx.webgpu.FeatureName
import androidx.webgpu.GPU
import androidx.webgpu.GPUAdapter
import androidx.webgpu.GPUBufferDescriptor
import androidx.webgpu.GPUColor
import androidx.webgpu.GPUColorTargetState
import androidx.webgpu.GPUDevice
import androidx.webgpu.GPUDeviceDescriptor
import androidx.webgpu.GPUExtent3D
import androidx.webgpu.GPUFragmentState
import androidx.webgpu.GPUInstance
import androidx.webgpu.GPURenderPassColorAttachment
import androidx.webgpu.GPURenderPassDescriptor
import androidx.webgpu.GPURenderPipelineDescriptor
import androidx.webgpu.GPURequestAdapterOptions
import androidx.webgpu.GPURequestCallback
import androidx.webgpu.GPUShaderModuleDescriptor
import androidx.webgpu.GPUShaderSourceWGSL
import androidx.webgpu.GPUTexelCopyBufferInfo
import androidx.webgpu.GPUTexelCopyBufferLayout
import androidx.webgpu.GPUTexelCopyTextureInfo
import androidx.webgpu.GPUTextureDescriptor
import androidx.webgpu.GPUVertexState
import androidx.webgpu.LoadOp
import androidx.webgpu.MapMode
import androidx.webgpu.StoreOp
import androidx.webgpu.TextureFormat
import androidx.webgpu.TextureUsage
import androidx.webgpu.UncapturedErrorCallback
import androidx.webgpu.helper.initLibrary
import java.util.concurrent.Executor
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Feasibility spike — measures the properties of androidx.webgpu the engine design depends on,
 * before any of the engine exists:
 *
 * 1. Does Dawn come up on this device at all (adapter, device)?
 * 2. Does the uncaptured-error callback fire **synchronously inside the failing call**? Per-command
 *    error-scope attribution (docs/COMMAND-STREAM.md §4-9) is built on that.
 * 3. Do completions (mapAsync, onSubmittedWorkDone) need `processEvents()` pumping?
 * 4. Does an offscreen render read back the pixels it drew (the conformance suite's channel)?
 *
 * Results go to logcat under the tag `DawnSpike`.
 */
@RunWith(AndroidJUnit4::class)
class DawnSpikeTest {
    private val direct = Executor { it.run() }

    private fun note(message: String) {
        Log.i("DawnSpike", message)
    }

    private fun pumpUntil(instance: GPUInstance, timeoutMs: Long = 5_000, done: () -> Boolean): Boolean {
        val deadline = SystemClock.uptimeMillis() + timeoutMs
        while (!done()) {
            if (SystemClock.uptimeMillis() > deadline) return false
            instance.processEvents()
            Thread.sleep(2)
        }
        return true
    }

    @Test
    fun dawnComesUpAndBehavesTheWayTheEngineAssumes() {
        initLibrary()
        val instance = GPU.createInstance()
        val testThread = Thread.currentThread().name

        // --- 1. adapter / device -------------------------------------------------------------
        var adapter: GPUAdapter? = null
        var failure: Exception? = null
        instance.requestAdapter(
            direct,
            GPURequestAdapterOptions(backendType = BackendType.Vulkan),
            object : GPURequestCallback<GPUAdapter> {
                override fun onResult(result: GPUAdapter) {
                    adapter = result
                    note("adapter callback on thread=${Thread.currentThread().name}")
                }

                override fun onError(exception: Exception) {
                    failure = exception
                }
            },
        )
        note("requestAdapter: resolved before any pump = ${adapter != null}")
        assertTrue("requestAdapter timed out", pumpUntil(instance) { adapter != null || failure != null })
        assertNotNull("requestAdapter failed: $failure", adapter)
        val gpuAdapter = adapter!!
        val info = gpuAdapter.getInfo()
        note("adapter: vendor=${info.vendor} arch=${info.architecture} device=${info.device} " +
            "desc=${info.description} backend=${info.backendType} type=${info.adapterType}")
        val features = gpuAdapter.getFeatures().features
        note("features(${features.size}): " + features.joinToString { FeatureName.toString(it) })
        val limits = gpuAdapter.getLimits()
        note("limits: maxTextureDimension2D=${limits.maxTextureDimension2D} " +
            "maxBindGroups=${limits.maxBindGroups} maxVertexBuffers=${limits.maxVertexBuffers} " +
            "minUniformBufferOffsetAlignment=${limits.minUniformBufferOffsetAlignment}")

        val uncaptured = mutableListOf<String>()
        var insideCall = false
        var device: GPUDevice? = null
        gpuAdapter.requestDevice(
            direct,
            GPUDeviceDescriptor(
                deviceLostCallbackExecutor = direct,
                uncapturedErrorCallbackExecutor = direct,
                deviceLostCallback = DeviceLostCallback { _, reason, message ->
                    note("device lost: reason=$reason message=$message")
                },
                uncapturedErrorCallback = UncapturedErrorCallback { _, type, message ->
                    uncaptured += "type=$type insideCall=$insideCall thread=${Thread.currentThread().name} " +
                        "message=${message.lineSequence().first().take(140)}"
                },
            ),
            object : GPURequestCallback<GPUDevice> {
                override fun onResult(result: GPUDevice) {
                    device = result
                }

                override fun onError(exception: Exception) {
                    failure = exception
                }
            },
        )
        note("requestDevice: resolved before any pump = ${device != null}")
        assertTrue("requestDevice timed out", pumpUntil(instance) { device != null || failure != null })
        assertNotNull("requestDevice failed: $failure", device)
        val gpu = device!!

        // --- 2. uncaptured error timing ------------------------------------------------------
        insideCall = true
        val invalidBuffer = gpu.createBuffer(
            GPUBufferDescriptor(usage = BufferUsage.MapRead or BufferUsage.MapWrite, size = 16)
        )
        insideCall = false
        note("invalid createBuffer: errors with no pump = ${uncaptured.size} (test thread=$testThread)")
        instance.processEvents()
        note("invalid createBuffer: errors after one pump = ${uncaptured.size}")
        uncaptured.forEach { note("  uncaptured: $it") }
        val bufferErrors = uncaptured.size
        invalidBuffer.close()

        insideCall = true
        gpu.createShaderModule(
            GPUShaderModuleDescriptor(shaderSourceWGSL = GPUShaderSourceWGSL("this is not wgsl"))
        )
        insideCall = false
        note("broken shader: new errors with no pump = ${uncaptured.size - bufferErrors}")
        instance.processEvents()
        note("broken shader: new errors after one pump = ${uncaptured.size - bufferErrors}")
        uncaptured.drop(bufferErrors).forEach { note("  uncaptured: $it") }
        uncaptured.clear()

        // --- 3-4. offscreen render + readback ------------------------------------------------
        val size = 64
        val target = gpu.createTexture(
            GPUTextureDescriptor(
                usage = TextureUsage.RenderAttachment or TextureUsage.CopySrc,
                size = GPUExtent3D(size, size),
                format = TextureFormat.RGBA8Unorm,
            )
        )
        val module = gpu.createShaderModule(
            GPUShaderModuleDescriptor(
                shaderSourceWGSL = GPUShaderSourceWGSL(
                    """
                    @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                        var p = array<vec2f, 3>(vec2f(0.0, 0.8), vec2f(-0.8, -0.8), vec2f(0.8, -0.8));
                        return vec4f(p[i], 0.0, 1.0);
                    }
                    @fragment fn fs() -> @location(0) vec4f { return vec4f(1.0, 0.0, 0.0, 1.0); }
                    """.trimIndent()
                )
            )
        )
        val pipeline = gpu.createRenderPipeline(
            GPURenderPipelineDescriptor(
                vertex = GPUVertexState(module = module),
                fragment = GPUFragmentState(
                    module = module,
                    targets = arrayOf(GPUColorTargetState(format = TextureFormat.RGBA8Unorm)),
                ),
            )
        )
        val bytesPerRow = 256
        val readback = gpu.createBuffer(
            GPUBufferDescriptor(
                usage = BufferUsage.CopyDst or BufferUsage.MapRead,
                size = (bytesPerRow * size).toLong(),
            )
        )
        val encoder = gpu.createCommandEncoder()
        val pass = encoder.beginRenderPass(
            GPURenderPassDescriptor(
                colorAttachments = arrayOf(
                    GPURenderPassColorAttachment(
                        clearValue = GPUColor(0.0, 0.0, 1.0, 1.0),
                        view = target.createView(),
                        loadOp = LoadOp.Clear,
                        storeOp = StoreOp.Store,
                    )
                )
            )
        )
        pass.setPipeline(pipeline)
        pass.draw(3)
        pass.end()
        encoder.copyTextureToBuffer(
            GPUTexelCopyTextureInfo(texture = target),
            GPUTexelCopyBufferInfo(
                buffer = readback,
                layout = GPUTexelCopyBufferLayout(bytesPerRow = bytesPerRow, rowsPerImage = size),
            ),
            GPUExtent3D(size, size),
        )
        gpu.queue.submit(arrayOf(encoder.finish()))

        var workDone = false
        gpu.queue.onSubmittedWorkDone(direct, object : GPURequestCallback<Unit> {
            override fun onResult(result: Unit) {
                workDone = true
            }

            override fun onError(exception: Exception) {
                failure = exception
            }
        })
        var mapped = false
        readback.mapAsync(MapMode.Read, 0, readback.size, direct, object : GPURequestCallback<Unit> {
            override fun onResult(result: Unit) {
                mapped = true
                note("mapAsync callback on thread=${Thread.currentThread().name}")
            }

            override fun onError(exception: Exception) {
                failure = exception
            }
        })
        note("after submit, no pump: workDone=$workDone mapped=$mapped")
        Thread.sleep(200)
        note("after 200ms with no pump: workDone=$workDone mapped=$mapped")
        assertTrue("mapAsync timed out ($failure)", pumpUntil(instance) { mapped || failure != null })
        note("after pumping: workDone=$workDone mapped=$mapped")

        val bytes = readback.getConstMappedRange(0, readback.size)
        fun pixel(x: Int, y: Int): List<Int> {
            val base = y * bytesPerRow + x * 4
            return (0 until 4).map { bytes.get(base + it).toInt() and 0xFF }
        }
        val center = pixel(size / 2, size / 2)
        val corner = pixel(1, 1)
        note("pixels: center=$center corner=$corner directBuffer=${bytes.isDirect} order=${bytes.order()}")
        readback.unmap()
        note("errors during the valid render: ${uncaptured.size} $uncaptured")

        assertEquals("the triangle covers the center", listOf(255, 0, 0, 255), center)
        assertEquals("the clear colour shows in the corner", listOf(0, 0, 255, 255), corner)
        assertTrue("a valid render raises no errors: $uncaptured", uncaptured.isEmpty())
    }
}
