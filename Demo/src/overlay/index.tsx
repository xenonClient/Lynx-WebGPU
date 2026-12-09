import { root, useEffect, useInitData, useRef, useState } from '@lynx-js/react'
import gpu, { GPUBufferUsage, startFrameLoop } from '../webgpu.js'
import '../demo.css'
import './overlay.css'
import '../elements.d.ts'

/**
 * A transparent overlay — a full-screen canvas configured `alphaMode: 'premultiplied'`, laid **over**
 * ordinary Lynx views. It clears to transparent black every frame and draws a few glowing spots and a
 * translucent band; everything else must let the tiles beneath show through.
 *
 * The toggle reconfigures the same canvas between the two alpha modes, so both directions of the
 * compositing switch are checked on one screen:
 *   - **premultiplied** → the tiles are visible around the spots, and tinted under the band.
 *   - **opaque**        → black around the spots. The spec ignores the canvas alpha in this mode, so
 *                         what was cleared to transparent shows as black — this is correct, not a bug.
 *
 * On Android the compositing is the canvas view's job (`TextureView.isOpaque`), which the runtime
 * cannot reach — before the fix for xenonClient/Lynx-WebGPU#19 both modes looked like "opaque".
 * `-altMode 1` (`--ez altMode true` on Android) starts in opaque, for screenshots without a finger.
 */

const SHADER = /* wgsl */ `
struct Uniforms {
  time: f32,
  aspect: f32,
  _pad0: f32,
  _pad1: f32,
};
@group(0) @binding(0) var<uniform> u: Uniforms;

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
  );
  let corner = corners[index];
  var out: VertexOutput;
  out.position = vec4f(corner, 0.0, 1.0);
  out.uv = corner * 0.5 + vec2f(0.5, 0.5);
  return out;
}

/// Coverage of one glowing spot — 1 at its middle, fading to 0 at radius.
fn glow(p: vec2f, middle: vec2f, radius: f32) -> f32 {
  let d = length(p - middle) / radius;
  return clamp(1.0 - d * d, 0.0, 1.0);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
  // x in units of the height, so the spots stay round on any aspect ratio.
  let p = vec2f(in.uv.x * u.aspect, in.uv.y);

  // Premultiplied colour and coverage, layered with "over": each new layer on top of what is there.
  var rgb = vec3f(0.0, 0.0, 0.0);
  var cover = 0.0;

  // A translucent band across the lower part — the tiles under it must stay visible, tinted.
  let band = smoothstep(0.20, 0.22, in.uv.y) * (1.0 - smoothstep(0.30, 0.32, in.uv.y)) * 0.4;
  rgb = vec3f(0.2, 0.6, 1.0) * band;
  cover = band;

  for (var i = 0; i < 5; i = i + 1) {
    let k = f32(i);
    let middle = vec2f(
      (0.5 + 0.36 * sin(u.time * (0.5 + 0.13 * k) + k * 1.7)) * u.aspect,
      0.55 + 0.3 * cos(u.time * (0.4 + 0.11 * k) + k * 2.3),
    );
    let a = glow(p, middle, 0.14) * 0.9;
    let tint = vec3f(0.5, 0.5, 0.5) + 0.5 * cos(vec3f(0.0, 2.1, 4.2) + vec3f(k * 1.3, k * 1.3, k * 1.3));
    rgb = tint * a + rgb * (1.0 - a);
    cover = a + cover * (1.0 - a);
  }
  return vec4f(rgb, cover);
}
`

type AlphaMode = 'premultiplied' | 'opaque'

const TILES = [
  { label: 'Lynx view 1', color: '#ffd166' },
  { label: 'Lynx view 2', color: '#06d6a0' },
  { label: 'Lynx view 3', color: '#ef476f' },
  { label: 'Lynx view 4', color: '#8ecae6' },
  { label: 'Lynx view 5', color: '#f4a261' },
  { label: 'Lynx view 6', color: '#c77dff' },
  { label: 'Lynx view 7', color: '#90be6d' },
  { label: 'Lynx view 8', color: '#ffffff' },
]

function OverlayScene() {
  // Lynx may move a boolean across as a number, so it is read as truthy rather than ===.
  const startOpaque = !!(useInitData() as { altMode?: unknown } | undefined)?.altMode
  const [alphaMode, setAlphaMode] = useState<AlphaMode>(startOpaque ? 'opaque' : 'premultiplied')
  const [status, setStatus] = useState('')
  const alphaModeRef = useRef<AlphaMode>(alphaMode)
  /** Set once the device exists — reconfigures the canvas with another alpha mode. */
  const reconfigure = useRef<((mode: AlphaMode) => void) | null>(null)

  function choose(mode: AlphaMode) {
    alphaModeRef.current = mode
    setAlphaMode(mode)
    if (reconfigure.current) reconfigure.current(mode)
  }

  useEffect(() => {
    let stop: (() => void) | null = null
    let disposed = false
    let device: any = null

    async function boot() {
      const adapter = await gpu.requestAdapter()
      if (!adapter) throw new Error('no WebGPU adapter')
      device = await adapter.requestDevice()
      device.onError((_error: any, text: string) => setStatus(text))

      const context = gpu.getCanvasContext('main')
      const format = gpu.getPreferredCanvasFormat()
      reconfigure.current = (mode: AlphaMode) => context.configure({ device, format, alphaMode: mode })
      reconfigure.current(alphaModeRef.current)

      const module = device.createShaderModule({ code: SHADER, label: 'overlay' })
      // No blend state: the shader writes every pixel's final premultiplied value itself.
      const pipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module, entryPoint: 'vs_main' },
        fragment: { module, entryPoint: 'fs_main', targets: [{ format }] },
      })
      const uniformBuffer = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      })
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: uniformBuffer } }],
      })

      const uniforms = new Float32Array(4)
      let time = 0

      stop = startFrameLoop(({ delta }: { delta: number }) => {
        if (disposed) return
        // A cache read, so every frame — a resize must reach this frame, not one thirty frames on.
        const size = context.getSize()
        if (size.width === 0 || size.height === 0) return

        time += delta / 1000
        uniforms[0] = time
        uniforms[1] = size.width / Math.max(size.height, 1)
        device.queue.writeBuffer(uniformBuffer, 0, uniforms)

        const encoder = device.createCommandEncoder()
        const pass = encoder.beginRenderPass({
          colorAttachments: [{
            view: context.getCurrentTexture().createView(),
            loadOp: 'clear',
            storeOp: 'store',
            // Transparent black — what must show the tiles through in premultiplied mode.
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
          }],
        })
        pass.setPipeline(pipeline)
        pass.setBindGroup(0, bindGroup)
        pass.draw(6)
        pass.end()
        device.queue.submit([encoder.finish()])
      })
    }

    boot().catch((error) => setStatus(String(error && error.message ? error.message : error)))

    return () => {
      disposed = true
      reconfigure.current = null
      if (stop) stop()
      if (device) device.destroy()
    }
  }, [])

  const expectation = alphaMode === 'premultiplied'
    ? 'expected: the tiles show through around the spots'
    : 'expected: black around the spots (the spec ignores alpha)'

  return (
    <view className="page">
      <view className="overlay-grid">
        {TILES.map((tile) => (
          <view className="overlay-tile" key={tile.label} style={{ backgroundColor: tile.color }}>
            <text className="overlay-tile-text">{tile.label}</text>
          </view>
        ))}
      </view>

      <webgpu-canvas canvas-id="main" className="canvas" />

      <view className="hud">
        <text className="title">Transparent overlay</text>
        <text className="subtitle">A premultiplied canvas laid over Lynx views</text>
        <text className="note">{`alphaMode: '${alphaMode}'`}</text>
        <text className="note">{expectation}</text>
        {status ? <text className="status">{status}</text> : null}
      </view>
      <text className="badge">WebGPU on Lynx</text>

      <view className="controls">
        {(['premultiplied', 'opaque'] as AlphaMode[]).map((mode) => (
          <view
            key={mode}
            className={alphaMode === mode ? 'control-button control-button-on' : 'control-button'}
            bindtap={() => choose(mode)}
          >
            <text>{mode}</text>
          </view>
        ))}
      </view>
    </view>
  )
}

root.render(<OverlayScene />)
