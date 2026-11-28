package org.lynxwebgpu.core

/**
 * One command-stream op in **decoded form** — op name and arguments bound into a single case.
 *
 * ## Why a sealed class
 *
 * Parsing individual arguments is `WGPUCommands.kt`'s job, but the **dispatch table itself** —
 * which op name decodes into which class — must not live inside a backend. With that table inside a
 * backend, two things break down:
 *
 * 1. Anyone building another runtime rewrites all 51 branches from scratch — purely mechanical
 *    duplication.
 * 2. Adding an op and forgetting a branch goes unnoticed by the compiler (it leaks into `else`).
 *
 * Lifted here, a backend writes only an **exhaustive `when`** over this class — used as an
 * expression, with no `else` — so adding a case breaks every backend's compile, and an omission
 * cannot slip through quietly. The op list is specified in `docs/COMMAND-STREAM.md` §4.
 *
 * ## Two exceptional cases
 *
 * - `PushErrorScope` — the case is built **even when filter decoding fails** (`filter = null` plus
 *   `decodeFailure`), because the scope stack depth has to stay correct regardless of failure
 *   (see `WGPUErrorScopeStack.push`). A backend pushes first, then throws `decodeFailure`.
 * - `CreateRenderBundle` — carries the command list as readers (see
 *   `WGPUCreateRenderBundleCommand`). Replay decodes them again through `decode`.
 *
 * The Kotlin counterpart of iOS's `WGPUCommand` enum. Cases are the Swift case names with the first
 * letter capitalized; a case's single unnamed payload is its `command` property.
 */
sealed class WGPUCommand {
    // --- Resources ---
    class CreateBuffer(val command: WGPUCreateCommand<WGPUBufferDescriptor>) : WGPUCommand()
    class WriteBuffer(val command: WGPUWriteBufferCommand) : WGPUCommand()
    class UnmapBuffer(val command: WGPUUnmapBufferCommand) : WGPUCommand()
    class CreateTexture(val command: WGPUCreateCommand<WGPUTextureDescriptor>) : WGPUCommand()
    class WriteTexture(val command: WGPUWriteTextureCommand) : WGPUCommand()
    class CopyExternalImageToTexture(val command: WGPUCopyExternalImageCommand) : WGPUCommand()
    class CreateTextureView(val command: WGPUCreateTextureViewCommand) : WGPUCommand()
    class CreateSampler(val command: WGPUCreateCommand<WGPUSamplerDescriptor>) : WGPUCommand()
    class CreateShaderModule(val command: WGPUCreateCommand<WGPUShaderModuleDescriptor>) : WGPUCommand()
    class CreateBindGroupLayout(val command: WGPUCreateCommand<WGPUBindGroupLayoutDescriptor>) : WGPUCommand()
    class CreatePipelineLayout(val command: WGPUCreateCommand<WGPUPipelineLayoutDescriptor>) : WGPUCommand()
    class CreateBindGroup(val command: WGPUCreateCommand<WGPUBindGroupDescriptor>) : WGPUCommand()
    class CreateQuerySet(val command: WGPUCreateCommand<WGPUQuerySetDescriptor>) : WGPUCommand()
    class CreateRenderBundle(val command: WGPUCreateRenderBundleCommand) : WGPUCommand()
    class CreateRenderPipeline(val command: WGPUCreateCommand<WGPURenderPipelineDescriptor>) : WGPUCommand()
    class CreateComputePipeline(val command: WGPUCreateCommand<WGPUComputePipelineDescriptor>) : WGPUCommand()
    class GetBindGroupLayout(val command: WGPUGetBindGroupLayoutCommand) : WGPUCommand()
    class Destroy(val command: WGPUDestroyCommand) : WGPUCommand()

    // --- Error scopes ---
    class PushErrorScope(val filter: WGPUErrorFilter?, val decodeFailure: WGPUError?) : WGPUCommand()
    data object PopErrorScope : WGPUCommand()

    // --- Canvas ---
    class ConfigureCanvas(val command: WGPUCanvasConfiguration) : WGPUCommand()
    class GetCurrentTexture(val command: WGPUGetCurrentTextureCommand) : WGPUCommand()

    // --- Render pass ---
    class BeginRenderPass(val command: WGPURenderPassDescriptor) : WGPUCommand()
    class SetPipeline(val command: WGPUSetPipelineCommand) : WGPUCommand()
    class SetBindGroup(val command: WGPUSetBindGroupCommand) : WGPUCommand()
    class SetVertexBuffer(val command: WGPUSetVertexBufferCommand) : WGPUCommand()
    class SetIndexBuffer(val command: WGPUSetIndexBufferCommand) : WGPUCommand()
    class SetViewport(val command: WGPUSetViewportCommand) : WGPUCommand()
    class SetScissorRect(val command: WGPUSetScissorRectCommand) : WGPUCommand()
    class SetBlendConstant(val command: WGPUSetBlendConstantCommand) : WGPUCommand()
    class SetStencilReference(val command: WGPUSetStencilReferenceCommand) : WGPUCommand()
    class Draw(val command: WGPUDrawCommand) : WGPUCommand()
    class DrawIndexed(val command: WGPUDrawIndexedCommand) : WGPUCommand()
    class DrawIndirect(val command: WGPUIndirectCommand) : WGPUCommand()
    class DrawIndexedIndirect(val command: WGPUIndirectCommand) : WGPUCommand()
    class ExecuteBundles(val command: WGPUExecuteBundlesCommand) : WGPUCommand()
    class BeginOcclusionQuery(val command: WGPUBeginOcclusionQueryCommand) : WGPUCommand()
    data object EndOcclusionQuery : WGPUCommand()

    // --- Compute pass ---
    class BeginComputePass(val command: WGPUComputePassDescriptor) : WGPUCommand()
    class DispatchWorkgroups(val command: WGPUDispatchWorkgroupsCommand) : WGPUCommand()
    class DispatchWorkgroupsIndirect(val command: WGPUIndirectCommand) : WGPUCommand()

    // --- Shared by passes ---
    data object EndPass : WGPUCommand()

    // --- Copies ---
    class CopyBufferToBuffer(val command: WGPUCopyBufferToBufferCommand) : WGPUCommand()
    class ClearBuffer(val command: WGPUClearBufferCommand) : WGPUCommand()
    class CopyTextureToBuffer(val command: WGPUCopyTextureToBufferCommand) : WGPUCommand()
    class CopyBufferToTexture(val command: WGPUCopyBufferToTextureCommand) : WGPUCommand()
    class CopyTextureToTexture(val command: WGPUCopyTextureToTextureCommand) : WGPUCommand()

    // --- Queries ---
    class ResolveQuerySet(val command: WGPUResolveQuerySetCommand) : WGPUCommand()

    // --- Debug markers ---
    class PushDebugGroup(val command: WGPUPushDebugGroupCommand) : WGPUCommand()
    data object PopDebugGroup : WGPUCommand()
    class InsertDebugMarker(val command: WGPUInsertDebugMarkerCommand) : WGPUCommand()

    /**
     * Case → op name string (the wire spelling exactly).
     *
     * **Deliberately an exhaustive `when`** — add a case and forget this and the compile breaks.
     * (The decoder table below has no such guard — a gap there surfaces only at runtime, which is
     * what `WGPUCommandDecodeTests` closes.) Used for diagnostics, doc cross-checks and bundle
     * allow-lists.
     */
    val opName: String
        get() = when (this) {
            is CreateBuffer -> "createBuffer"
            is WriteBuffer -> "writeBuffer"
            is UnmapBuffer -> "unmapBuffer"
            is CreateTexture -> "createTexture"
            is WriteTexture -> "writeTexture"
            is CopyExternalImageToTexture -> "copyExternalImageToTexture"
            is CreateTextureView -> "createTextureView"
            is CreateSampler -> "createSampler"
            is CreateShaderModule -> "createShaderModule"
            is CreateBindGroupLayout -> "createBindGroupLayout"
            is CreatePipelineLayout -> "createPipelineLayout"
            is CreateBindGroup -> "createBindGroup"
            is CreateQuerySet -> "createQuerySet"
            is CreateRenderBundle -> "createRenderBundle"
            is CreateRenderPipeline -> "createRenderPipeline"
            is CreateComputePipeline -> "createComputePipeline"
            is GetBindGroupLayout -> "getBindGroupLayout"
            is Destroy -> "destroy"
            is PushErrorScope -> "pushErrorScope"
            PopErrorScope -> "popErrorScope"
            is ConfigureCanvas -> "configureCanvas"
            is GetCurrentTexture -> "getCurrentTexture"
            is BeginRenderPass -> "beginRenderPass"
            is SetPipeline -> "setPipeline"
            is SetBindGroup -> "setBindGroup"
            is SetVertexBuffer -> "setVertexBuffer"
            is SetIndexBuffer -> "setIndexBuffer"
            is SetViewport -> "setViewport"
            is SetScissorRect -> "setScissorRect"
            is SetBlendConstant -> "setBlendConstant"
            is SetStencilReference -> "setStencilReference"
            is Draw -> "draw"
            is DrawIndexed -> "drawIndexed"
            is DrawIndirect -> "drawIndirect"
            is DrawIndexedIndirect -> "drawIndexedIndirect"
            is ExecuteBundles -> "executeBundles"
            is BeginOcclusionQuery -> "beginOcclusionQuery"
            EndOcclusionQuery -> "endOcclusionQuery"
            is BeginComputePass -> "beginComputePass"
            is DispatchWorkgroups -> "dispatchWorkgroups"
            is DispatchWorkgroupsIndirect -> "dispatchWorkgroupsIndirect"
            EndPass -> "endPass"
            is CopyBufferToBuffer -> "copyBufferToBuffer"
            is ClearBuffer -> "clearBuffer"
            is CopyTextureToBuffer -> "copyTextureToBuffer"
            is CopyBufferToTexture -> "copyBufferToTexture"
            is CopyTextureToTexture -> "copyTextureToTexture"
            is ResolveQuerySet -> "resolveQuerySet"
            is PushDebugGroup -> "pushDebugGroup"
            PopDebugGroup -> "popDebugGroup"
            is InsertDebugMarker -> "insertDebugMarker"
        }

    companion object {
        /**
         * Op name string → case. An unknown op is `unsupported` — the code-side end of the contract
         * "an op absent from here is implemented by no other runtime" (`docs/COMMAND-STREAM.md` §7).
         *
         * iOS spells this `WGPUCommand(from:)`; a sealed class cannot be constructed directly.
         */
        fun decode(reader: WGPUValueReader): WGPUCommand {
            val op = reader.requiredString("op")
            return when (op) {
                // Resources
                "createBuffer" -> CreateBuffer(WGPUCreateCommand(reader, ::WGPUBufferDescriptor))
                "writeBuffer" -> WriteBuffer(WGPUWriteBufferCommand(reader))
                "unmapBuffer" -> UnmapBuffer(WGPUUnmapBufferCommand(reader))
                "createTexture" -> CreateTexture(WGPUCreateCommand(reader, ::WGPUTextureDescriptor))
                "writeTexture" -> WriteTexture(WGPUWriteTextureCommand(reader))
                "copyExternalImageToTexture" ->
                    CopyExternalImageToTexture(WGPUCopyExternalImageCommand(reader))
                "createTextureView" -> CreateTextureView(WGPUCreateTextureViewCommand(reader))
                "createSampler" -> CreateSampler(WGPUCreateCommand(reader, ::WGPUSamplerDescriptor))
                "createShaderModule" ->
                    CreateShaderModule(WGPUCreateCommand(reader, ::WGPUShaderModuleDescriptor))
                "createBindGroupLayout" ->
                    CreateBindGroupLayout(WGPUCreateCommand(reader, ::WGPUBindGroupLayoutDescriptor))
                "createPipelineLayout" ->
                    CreatePipelineLayout(WGPUCreateCommand(reader, ::WGPUPipelineLayoutDescriptor))
                "createBindGroup" -> CreateBindGroup(WGPUCreateCommand(reader, ::WGPUBindGroupDescriptor))
                "createQuerySet" -> CreateQuerySet(WGPUCreateCommand(reader, ::WGPUQuerySetDescriptor))
                "createRenderBundle" -> CreateRenderBundle(WGPUCreateRenderBundleCommand(reader))
                "createRenderPipeline" ->
                    CreateRenderPipeline(WGPUCreateCommand(reader, ::WGPURenderPipelineDescriptor))
                "createComputePipeline" ->
                    CreateComputePipeline(WGPUCreateCommand(reader, ::WGPUComputePipelineDescriptor))
                "getBindGroupLayout" -> GetBindGroupLayout(WGPUGetBindGroupLayoutCommand(reader))
                "destroy" -> Destroy(WGPUDestroyCommand(reader))

                // Error scopes
                "pushErrorScope" ->
                    // Build the case even on failure — the depth-keeping contract (see the type docs).
                    try {
                        PushErrorScope(filter = WGPUPushErrorScopeCommand(reader).filter, decodeFailure = null)
                    } catch (error: WGPUError) {
                        PushErrorScope(filter = null, decodeFailure = error)
                    } catch (error: Exception) {
                        PushErrorScope(filter = null, decodeFailure = WGPUError.backend("$error"))
                    }
                "popErrorScope" -> PopErrorScope

                // Canvas
                "configureCanvas" -> ConfigureCanvas(WGPUCanvasConfiguration(reader))
                "getCurrentTexture" -> GetCurrentTexture(WGPUGetCurrentTextureCommand(reader))

                // Render pass
                "beginRenderPass" -> BeginRenderPass(WGPURenderPassDescriptor(reader))
                "setPipeline" -> SetPipeline(WGPUSetPipelineCommand(reader))
                "setBindGroup" -> SetBindGroup(WGPUSetBindGroupCommand(reader))
                "setVertexBuffer" -> SetVertexBuffer(WGPUSetVertexBufferCommand(reader))
                "setIndexBuffer" -> SetIndexBuffer(WGPUSetIndexBufferCommand(reader))
                "setViewport" -> SetViewport(WGPUSetViewportCommand(reader))
                "setScissorRect" -> SetScissorRect(WGPUSetScissorRectCommand(reader))
                "setBlendConstant" -> SetBlendConstant(WGPUSetBlendConstantCommand(reader))
                "setStencilReference" -> SetStencilReference(WGPUSetStencilReferenceCommand(reader))
                "draw" -> Draw(WGPUDrawCommand(reader))
                "drawIndexed" -> DrawIndexed(WGPUDrawIndexedCommand(reader))
                "drawIndirect" -> DrawIndirect(WGPUIndirectCommand(reader))
                "drawIndexedIndirect" -> DrawIndexedIndirect(WGPUIndirectCommand(reader))
                "executeBundles" -> ExecuteBundles(WGPUExecuteBundlesCommand(reader))
                "beginOcclusionQuery" -> BeginOcclusionQuery(WGPUBeginOcclusionQueryCommand(reader))
                "endOcclusionQuery" -> EndOcclusionQuery

                // Compute pass
                "beginComputePass" -> BeginComputePass(WGPUComputePassDescriptor(reader))
                "dispatchWorkgroups" -> DispatchWorkgroups(WGPUDispatchWorkgroupsCommand(reader))
                "dispatchWorkgroupsIndirect" -> DispatchWorkgroupsIndirect(WGPUIndirectCommand(reader))

                "endPass" -> EndPass

                // Copies
                "copyBufferToBuffer" -> CopyBufferToBuffer(WGPUCopyBufferToBufferCommand(reader))
                "clearBuffer" -> ClearBuffer(WGPUClearBufferCommand(reader))
                "copyTextureToBuffer" -> CopyTextureToBuffer(WGPUCopyTextureToBufferCommand(reader))
                "copyBufferToTexture" -> CopyBufferToTexture(WGPUCopyBufferToTextureCommand(reader))
                "copyTextureToTexture" -> CopyTextureToTexture(WGPUCopyTextureToTextureCommand(reader))

                // Queries
                "resolveQuerySet" -> ResolveQuerySet(WGPUResolveQuerySetCommand(reader))

                // Debug markers
                "pushDebugGroup" -> PushDebugGroup(WGPUPushDebugGroupCommand(reader))
                "popDebugGroup" -> PopDebugGroup
                "insertDebugMarker" -> InsertDebugMarker(WGPUInsertDebugMarkerCommand(reader))

                else -> throw WGPUError.unsupported("unknown command '$op'", reader.fieldPath("op"))
            }
        }
    }
}
