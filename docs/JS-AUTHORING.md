# Lynx 번들(JS)에서 WebGPU 쓰기

## 1. 설치

`JS/` 아래 세 파일을 rspeedy 프로젝트의 `src/`로 복사한다:

```
src/
├── webgpu.js       — 클라이언트 shim (런타임)
├── webgpu.d.ts     — 타입 선언 (shim의 JSDoc에서 생성된다 — 손으로 고치지 말 것)
└── elements.d.ts   — <webgpu-canvas> TSX 선언
```

`JS/lynx-env.d.ts`와 `JS/tsconfig.json`은 **복사하지 않는다.** 이 라이브러리 자신의 타입 검사에만
쓰는 파일이고, 번들 쪽 프로젝트에 넣으면 `@lynx-js/types`의 전역 선언과 겹칠 수 있다.

```tsx
import gpu, { GPUBufferUsage, GPUTextureUsage, GPUShaderStage, startFrameLoop } from './webgpu.js'
import './elements.d.ts'
```

호스트 앱이 `LynxWebGPU.register(in:host:)` + `host.attach(to:)`를 해 두어야 한다
(`docs/LYNX-INTEGRATION.md`). 안 되어 있으면 첫 호출에서
`NativeModules.WebGPU 를 찾을 수 없다` 오류가 난다.

## 2. 최소 골격

```tsx
<webgpu-canvas canvas-id="main" style={{ width: '100%', height: '100%' }} />
```

```js
const adapter = await gpu.requestAdapter()
const device  = await adapter.requestDevice()
device.onError((e, text) => console.error(text))     // 켜 두면 디버깅이 훨씬 빠르다

const context = gpu.getCanvasContext('main')
const format  = gpu.getPreferredCanvasFormat()
context.configure({ device, format })
```

**캔버스 포맷을 직접 적지 않는다.** `getPreferredCanvasFormat()`이 준 값을 `configure()`와 캔버스에
그리는 파이프라인의 `targets`에 그대로 쓴다. 이 값은 플랫폼마다 다르고(iOS `bgra8unorm`, Android
`rgba8unorm`), 다른 쪽 포맷으로 configure하면 캔버스가 통째로 거부된다 — 브라우저와 같은 사정이다.

이후는 브라우저 WebGPU와 같다. 전체 예제는 `Examples/HelloTriangle.tsx`.

## 3. 브라우저 WebGPU와 다른 점

| 항목 | 브라우저 | 여기 |
|---|---|---|
| 캔버스 얻기 | `canvas.getContext('webgpu')` | `gpu.getCanvasContext('main')` — `<webgpu-canvas canvas-id>` 이름 |
| 프레임 루프 | `requestAnimationFrame` | `startFrameLoop(handler)` (§4) |
| 버퍼 읽기 | `mapAsync` + `getMappedRange` | `await buffer.mapAsync()` 가 ArrayBuffer를 바로 돌려준다. **다 읽었으면 `unmap()`** — 매핑 중인 버퍼는 브라우저와 마찬가지로 큐 작업에서 거부된다 |
| 오류 | `pushErrorScope` / `uncapturederror` | 같다 + `device.onError()`. **`submit()` 뒤에 늦게 온다** (배치가 큐에서 실행된 뒤) |
| 캔버스 크기 | `canvas.width/height` | `context.getSize()` — **매 프레임 읽는다** (캐시 읽기라 왕복이 없다, §6) |
| 애셋 가져오기 | `fetch()` / `<img>` | `await loadAsset(name)` → `ArrayBuffer` (등록 이름·파일 경로·번들 상대 경로 — 해석은 호스트의 `assetProvider`가 정한다) |
| 이미지 → 텍스처 | `createImageBitmap(blob)` + `copyExternalImageToTexture` | **같은 모양이다.** 소스는 이미지 바이트나 애셋 이름이고, 디코딩은 네이티브가 한다 (`docs/WEBGPU-API.md` §3) |
| HDR 출력 | `toneMapping: { mode }` | 같음 — `configure`에 넘긴다 (`docs/WEBGPU-API.md` §2) |
| 미지원 기능 | — | `docs/WEBGPU-API.md` §8 |

셰이더(WGSL)는 `docs/WGSL.md`의 서브셋 안이면 그대로 옮겨진다.

## 4. 프레임 루프

`setInterval`은 화면 갱신과 어긋나 프레임이 뭉치거나 버려진다. 네이티브 `CADisplayLink`가
몰아 주는 `startFrameLoop`를 쓴다.

```js
const stop = startFrameLoop(({ timestamp, delta }) => {
  // delta: 이 핸들러가 직전에 불린 뒤로 지난 시간(ms). 첫 호출은 0
  render(delta)
}, { fps: 60 })

// 페이지를 떠날 때 반드시
stop()
```

`stop()`을 부르지 않으면 디스플레이 링크가 계속 돌며 배터리를 먹는다.
ReactLynx라면 `useEffect`의 정리 함수에서 부를 것.

한 뷰에서 여러 번 불러도 된다. **구독자마다 자기 `fps`를 지킨다**:

- 디스플레이 링크는 뷰에 하나라, 구독자 `fps`의 **최댓값**으로 돈다. 최댓값이 바뀔 때만 다시 건다.
  30fps 배경 옆에서 60fps 버스트가 돌면 링크는 60이고, 버스트가 `stop()`하면 30으로 돌아간다.
- 링크보다 느린 구독자는 자기 간격(`1000 / fps` ms)이 지난 틱에만 불린다. 틱 시각은 간격의 정확한
  배수가 아니어서 1ms 일찍 온 틱도 친다 (브라우저 프리뷰와 같다). 60fps 링크 위의 45fps는 30fps가 된다.
- `delta`는 **그 구독자가** 직전에 불린 틱부터 잰다. fps로 거른 틱, GPU·JS가 밀려 네이티브가
  보내지 않은 틱의 시간도 들어간다. 그래서 `delta`를 더해 만든 시간이 실제 시간과 어긋나지 않는다.
- 한 틱에 구독자가 몇이든 present와 네이티브 ack(`frameHandled`)는 **한 번**이다.
- 한 핸들러가 던져도 나머지는 불리고, 첫 오류는 틱을 마무리한 뒤 다시 던져진다.
- 핸들러 안에서 자기나 다른 구독을 `stop()`하면 그 틱에서 아직 안 불린 쪽은 불리지 않는다.
  핸들러 안에서 새로 구독하면 다음 틱부터 불린다 (rAF와 같다).

## 5. 성능 — 프레임당 브리지 횡단을 줄인다

이 구현의 핵심 계약은 **`queue.submit()`이 쌓인 명령을 한 번에 넘긴다**는 것이다. 넘긴 배치는
네이티브의 GPU 스레드에서 실행되고 **JS는 그것을 기다리지 않는다** (`docs/ARCHITECTURE.md` §3) —
그래서 `submit()`은 아무것도 돌려주지 않고, 오류는 나중에 `uncapturederror`/`onError`로 온다.
JS 스레드가 치르는 것은 명령을 네이티브로 옮기는 변환 비용이고, 그것은 명령 수에 비례한다.
**프레임 루프 안에서는 `submit()`을 여러 번 불러도 브리지를 한 번만 건넌다** — shim이 틱의 배치를
모아 틱 끝에 한 번에 넘긴다 (three.js처럼 패스마다 제출하는 라이브러리가 그 덕을 본다). 그 묶음을
깨는 것이 결과를 기다려야 하는 호출이다. 프레임 안에서 피한다:

| 프레임 안에서 피할 것 | 이유 | 대안 |
|---|---|---|
| `buffer.mapAsync()` | GPU 완료를 기다린다 | 결과가 필요한 프레임에만 |
| `device.popErrorScope()` | 결과를 받으려고 즉시 제출하고(모아 둔 배치도 그 자리에서 나간다), 네이티브가 결과 이벤트를 하나 보낸다 | 초기화·진단에서. **여는 쪽(`pushErrorScope`)은 기록만 하므로 프레임 안에서 써도 된다** |
| ↳ | 횡단이 느는 것뿐이고 **프레임을 깨지는 않는다** — `popErrorScope`·`mapAsync`의 중간 제출은 `present: false`로 표시되어 스왑체인 텍스처를 present하지 않고 프레임 핸들도 만료시키지 않는다. present는 `queue.submit()`에서만 일어나므로, 중간 제출 뒤에도 `getCurrentTexture()`로 얻은 뷰를 계속 쓸 수 있다 (**중간 배치가 `writeBuffer` 등으로 GPU 작업을 만들어도** 그렇다) | |
| `gpu.requestAdapter()` | 동기 네이티브 호출 | 초기화에서 1회 |
| `device.createRenderPipeline()` | 셰이더 컴파일이 붙는다 | 초기화에서 1회 |

매 프레임 **같은 드로우 묶음**을 다시 기록하고 있다면 렌더 번들로 묶는다 — 커맨드 배열을
다시 만들고 브리지로 실어 보내는 비용이 핸들 하나로 줄어든다 (`docs/WEBGPU-API.md` §6).

반대로 **얼마든지 해도 되는 것**: `setPipeline`, `setBindGroup`, `draw`, `writeBuffer`,
`drawIndirect`/`drawIndexedIndirect`/`dispatchWorkgroupsIndirect`(핸들과 오프셋만 싣는다 —
드로우 인자는 GPU 버퍼 안에 있으므로 CPU가 읽지 않는다),
그리고 `context.getSize()`/`getCurrentTexture()` — 앞의 것들은 JS 배열에 push만 하고
submit에서 한 번에 나가고, 크기는 **캐시**를 읽는다 (캔버스가 바뀌면 네이티브가 알려 비운다).
동기 조회는 캐시가 비었을 때만 한다 — `configure` 직후 한 번, 그리고 캔버스가 바뀔 때마다 한 번이다
(§6).

### 바이트열 올리기·내리기

바이트열은 **`ArrayBuffer`로 그대로** 브리지를 건넌다 (Lynx가 `NSData`로 바꿔 준다).
문자열 인코딩이 없으므로 팽창도 인코딩 루프도 없다 — `writeBuffer`/`writeTexture`/`mapAsync`
모두 같다. `writeTexture`/`writeBuffer`는 GPU 완주를 기다리지 않고 큐 순서를 탄다.

데모 `bench` 씬으로 잰 업로드 비용 (Apple Silicon, 페이로드를 만드는 비용 + 브리지 호출. **배치를
큐에 넣기 전, 동기 `execute` 시절에 잰 값이다** — 지금 이 씬의 "제출"은 JS 스레드 몫(브리지 횡단)만
잰다. 다시 재지 않았다):

| 페이로드 | 비용 | 60fps 프레임 예산(16.7ms) 대비 |
|---|---|---|
| 유니폼 1KB | 0.112 ms | 0.7% |
| 동적 텍스처 128×128 RGBA (64KB) | 0.148 ms | 0.9% |
| 텍스처 256×256 RGBA (256KB) | 0.188 ms | 1.1% |
| 정점 스트림 1MB | 0.250 ms | 1.5% |

**크기에 거의 비례하지 않는다** — 1KB와 1MB의 차이가 두 배 남짓이다. 브리지 왕복 자체가
비용의 대부분이고 바이트 전송은 memcpy라서다. 그래서 업로드 크기보다 **왕복 횟수**를
줄이는 것이 여전히 중요하다 (그래서 프레임당 1회 계약이 있다).

수 MB를 매 프레임 올리는 것도 이제 프레임 예산 안에 들어오지만, 그 정도라면 애초에
스토리지 버퍼 + 컴퓨트 셰이더로 GPU 안에서 갱신하는 편이 낫다 — 브리지를 아예 안 건넌다.

`TypedArray`를 손으로 커맨드에 실으면 안 된다 — Lynx는 진짜 `ArrayBuffer`만 알아보고 뷰는
평범한 객체로 바꿔 **오류 없이 조용히** 깨진다. 셰임의 `writeBuffer`/`writeTexture`에 넘기면
알아서 풀어 주므로 신경 쓸 일은 없다.

## 6. 캔버스 크기 다루기

드로어블 크기는 **화면 배율이 곱해진 픽셀 값**이다 (CSS px이 아니다).

```tsx
<webgpu-canvas
  canvas-id="main"
  pixel-ratio={1}                 /* 부하가 크면 1로 낮춘다 (3배 → 1배면 픽셀 수 1/9) */
  bindcanvasresize={(e) => {
    const { width, height, pixelRatio } = e.detail
    aspect = width / height        // 투영행렬 갱신
  }}
/>
```

크기가 0인 동안(레이아웃 전, 또는 표면이 잠깐 없는 동안) `getCurrentTexture()`는 오류를 낸다 —
`getSize()`가 0을 주면 그 프레임은 그냥 건너뛰는 것이 맞다.

### 크기는 실행 중에 바뀐다 — `getSize()`를 매 프레임 읽는다

웹에서는 페이지가 `canvas.width`를 직접 정하지만, 여기서는 **네이티브 레이아웃이 드로어블 크기를
정한다.** 화면 회전, 폴더블의 접기·펴기, 분할 화면에서 페이지가 살아 있는 채로 크기가 바뀐다.

그래서 캔버스 크기에 맞춰 만든 것(깊이·스텐실 텍스처, 중간 렌더 타깃, 투영 행렬)은 **프레임마다
`context.getSize()`와 비교해서** 다르면 다시 만든다.

```js
startFrameLoop(() => {
  const { width, height } = context.getSize()     // 캐시 읽기 — 브리지를 건너지 않는다
  if (width === 0 || height === 0) return          // 지금은 그릴 표면이 없다
  if (width !== depthWidth || height !== depthHeight) rebuildDepth(width, height)
  // … 그린다
})
```

크기를 부팅 때 한 번만 읽어 두면, 크기가 바뀐 뒤 깊이 텍스처와 캔버스 텍스처의 크기가 어긋난다.
그러면 백엔드가 렌더 패스를 거부해서 **캔버스에 아무것도 그려지지 않는다** (오류 문구는 "attachment
size … does not match"). 몇 프레임에 한 번만 읽어도 그 사이 프레임들이 같은 이유로 버려진다.

네이티브는 캔버스가 바뀌면 shim에 알리고(`webgpu:canvaschange`), shim은 캐시를 비운다. 그래서
바뀐 뒤 **첫 프레임**의 `getSize()`가 이미 새 크기다. 프레임 루프가 도는 동안에는 네이티브가
리사이즈를 프레임과 프레임 사이에만 적용하므로, 한 프레임 안에서 크기가 달라지는 일도 없다.

three.js처럼 `canvas.width`를 믿는 라이브러리는 이 일을 대신 해 줘야 한다 — 프레임마다
`getSize()`를 보고 달라졌으면 `renderer.setSize(width, height, false)`와 카메라 종횡비 갱신을
부른다 (`Demo/src/three/index.tsx`).

`bindcanvasresize`는 CSS 크기(`width / pixelRatio`)가 필요할 때 쓴다. 드로어블 픽셀 크기는
`getSize()`가 기준이다.

## 7. 유니폼 패킹

WGSL 배치 규칙대로 채우면 된다. 네이티브가 MSL 구조체를 WGSL 오프셋에 맞춰 패딩하므로,
브라우저에서 쓰던 패킹 코드가 그대로 동작한다 (`docs/WGSL.md` §3).

주의할 것은 WGSL 자체의 규칙이다:

```wgsl
struct Uniforms {
  mvp: mat4x4<f32>,   // offset 0,  size 64
  tint: vec4f,        // offset 64, size 16
  time: f32,          // offset 80
};                    // size 96 (16 정렬)
```

```js
const data = new Float32Array(24)   // 96 / 4
data.set(mvp, 0)
data.set(tint, 16)
data[20] = time
device.queue.writeBuffer(uniformBuffer, 0, data)
```

- `vec3f`는 정렬 16이다. `vec3f` 다음 `f32`는 offset 12에 붙지만, `vec3f` 다음 `vec3f`는 16으로 밀린다.
- uniform 주소 공간의 배열 원소는 스트라이드가 **16의 배수**여야 한다 — `array<f32, N>` 대신 `array<vec4f, N>`을 쓸 것.

## 8. 리소스 수명

핸들은 정수라 **JS GC가 네이티브 객체의 수명을 모른다.** 브라우저에서는 GC가 처리해 주던
"버리면 알아서 사라진다"가 여기서는 성립하지 않으므로, 규칙은 두 가지다:

- **초기화에서 만든 것은 페이지를 떠날 때** — `device.destroy()`가 전부 정리한다.
- **프레임마다 만드는 것은 만들지 말 것.** 매 프레임 `createView`/`createBindGroup`을 새로
  만드는 웹 관용구를 그대로 옮기면 네이티브 레지스트리가 무한히 자란다. 초기화 때 한 번
  만들어 재사용하거나, 정말 필요하면 프레임 끝에 `destroy()`를 부른다.
  (예외: `getCurrentTexture()`와 그 뷰는 프레임 스코프라 네이티브가 알아서 회수한다.)

새는지 감시하는 장치가 둘 있다:

- `device.liveObjectCount` — 네이티브에 살아 있는 객체 수다 (이 구현의 확장). 프레임을 거듭해도
  일정해야 정상이고, 계속 늘면 어딘가에서 destroy를 빼먹은 것이다. **마지막으로 온 배치 결과**의
  값이고 깨끗한 배치는 결과를 보내지 않으므로, 새 값을 보려면 `await device.queue.onSubmittedWorkDone()`
  뒤에 읽는다 (데모 `dynamic` 씬이 120프레임마다 그렇게 한다).
- 네이티브 로그 — 4096개를 넘으면 (이후 두 배마다) `Registry` 카테고리로 경고를 남긴다.

엔진이 `FinalizationRegistry`를 지원하면 GC로 사라진 래퍼의 destroy를 자동으로 끼워 넣는
안전망이 켜진다. 단 PrimJS 지원 여부에 기대지 말 것 — **명시적 destroy가 정답**이고,
자동 해제는 놓친 것을 주워 담는 보조 장치다.

### 큰 이미지 — 페이지 사이에서 나눠 쓰기

배경처럼 큰 이미지를 여러 페이지가 함께 그리면 `createImageBitmap` 경로는 페이지마다 따로 올린다.
`importSharedTexture(device, {key, url, resizeWidth?, resizeHeight?})`는 네이티브가 키마다 한 번
디코드·업로드하고 페이지끼리 나눠 쓴다 (`docs/WEBGPU-API.md` §3). 쓸 때 지킬 것은 셋이다:

- **키에 픽셀을 바꾸는 것을 전부 넣는다** — 원본의 식별자·버전, 리사이즈. 같은 키는 처음 만든
  텍스처를 돌려준다.
- **읽기 전용이다.** 이 텍스처에 그리거나 복사해 넣고 싶으면 일반 텍스처를 따로 만들어
  `copyTextureToTexture`로 옮긴다(`COPY_SRC`가 있다).
- **알파는 premultiplied다.** 블렌드는 `one`, `one-minus-src-alpha`로 건다.

해제는 다른 텍스처와 같다. `destroy()`나 `device.destroy()`는 이 페이지의 참조만 놓으므로,
다른 페이지가 쓰는 중이어도 안심하고 부르면 된다.

Android에서는 한 페이지 안에서만 나눠 쓴다 — 같은 키를 여러 번 요청해도 한 번만 올리지만, 페이지가
다르면 각자 올린다 (`docs/ANDROID.md` §2-7). 번들은 고칠 것이 없다.

### 렌더 번들이 참조하는 리소스

번들은 **기록한 명령이 래퍼보다 오래 사는 유일한 구조**다. 그래서 번들 인코더는 기록 중
만난 파이프라인·바인드 그룹·버퍼 래퍼를 모아 두었다가 `finish()`가 만든 번들에 붙인다
(명세의 `[[used_bind_groups]]`와 같은 소유 관계다). 초기화 함수가 번들만 반환하고 나머지를
지역 변수로 버려도 안전하다.

```js
function buildBundle(device, format) {
  const pipeline = device.createRenderPipeline(/* … */)
  const vertices  = device.createBuffer(/* … */)
  const encoder = device.createRenderBundleEncoder({ colorFormats: [format] })
  encoder.setPipeline(pipeline)
  encoder.setVertexBuffer(0, vertices)
  encoder.draw(3)
  return encoder.finish()      // ← pipeline·vertices 를 번들이 붙잡는다
}
```

**명시적 `destroy()`는 여전히 별개다.** 번들이 붙잡는 것은 JS 래퍼의 수명일 뿐이라,
번들이 살아 있는 동안 그 리소스를 직접 `destroy()`하면 `executeBundles`가
*"GPUBuffer #N does not exist (already destroyed, or never created)"*로 거부된다 (브라우저도 같다).

## 9. 디버깅

```js
device.onError((error, text) => {
  console.error(text)      // "[WebGPU:validation] commands[3].vertex.buffers[0].format — unknown value …"
})
```

- `path`가 커맨드 스트림 상 위치를 정확히 짚어 준다.
- 셰이더 컴파일 실패(`kind: 'backend'`)는 **생성된 MSL 전문**이 메시지에 들어 있다.
  WGSL이 어떻게 번역됐는지 그대로 볼 수 있다.
- 화면이 검게만 나오면: (1) `getSize()`가 0인지, (2) `configure` 했는지,
  (3) `submit()`을 불렀는지 순서로 확인한다.

## 10. 웹 라이브러리 이식 (Three.js 등) — PrimJS 전역 브리지

브라우저 전역을 기대하는 라이브러리는 PrimJS에서 세 가지 벽에 부딪힌다:

| 문제 | 증상 (Three.js 기준) |
|---|---|
| `self`가 없다 | `Animation`이 `typeof self !== 'undefined' ? self : null`로 컨텍스트를 잡아 `null` → `renderer.init()`이 오류 없이 영구 정지 |
| `performance`가 없다 | `NodeFrame.update()`의 `performance.now()`에서 같은 정지 |
| `globalThis.X = v` 대입이 **bare 식별자 `X`로 안 보인다** | 부트스트랩으로 `globalThis.navigator = …`를 넣어도 `navigator` → *undefined is not an object* |

세 번째가 핵심이다 — 런타임 대입으로는 해결할 수 없고, **번들러가 컴파일 타임에 식별자를
바꿔치기**해야 한다. shim(`webgpu.js`)이 로드 시점에 네임스페이스가 붙은 전역을 얹어 두므로
(`lynxNavigator`, `lynxPerformance`, `lynxGPUBufferUsage` …), `lynx.config.ts`에서 그 이름으로
연결하면 된다:

```ts
// lynx.config.ts
export default defineConfig({
  source: {
    entry: { /* … */ },
    define: {
      self: 'globalThis',
      performance: 'globalThis.lynxPerformance',
      navigator: 'globalThis.lynxNavigator',
      GPUBufferUsage: 'globalThis.lynxGPUBufferUsage',
      GPUTextureUsage: 'globalThis.lynxGPUTextureUsage',
      GPUShaderStage: 'globalThis.lynxGPUShaderStage',
      GPUColorWrite: 'globalThis.lynxGPUColorWrite',
      GPUMapMode: 'globalThis.lynxGPUMapMode',
    },
  },
  // …
})
```

- `define`은 **자유 식별자만** 치환한다. shim 자신의 `export const GPUBufferUsage`나
  `import { GPUBufferUsage } from './webgpu.js'` 같은 선언된 바인딩은 건드리지 않는다 —
  두 방식을 섞어 써도 안전하다.
- 전역이 실제로 깔리는 시점은 `webgpu.js` 모듈 로드다. `define` 결과는 호출 시점에
  평가되므로(`performance.now()` → `globalThis.lynxPerformance.now()`) import 순서에
  민감하지 않지만, 라이브러리가 모듈 초기화에서 전역을 **캡처**한다면 shim을 먼저 import한다.
- Three.js가 다시 읽는 디바이스 표면(`device.features`, `device.lost`)은 shim이 명세대로
  제공한다 — `requestDevice({ requiredFeatures })`로 요청한 것만 `features`에 들어가므로,
  어댑터에서 고른 기능을 **요청에 실어 넘길 것**.
- **`requestAnimationFrame`은 `installAnimationFrame()`으로 깐다.** three는 `setAnimationLoop`을
  주더라도 내부 `Animation` 루프가 rAF를 부르므로, 없으면 `renderer.init()`이 **오류 없이 영구
  정지**한다. shim의 헬퍼는 `startFrameLoop` 위에 얹혀 있어 프레임이 고르고, 예약이 비면
  디스플레이 링크를 스스로 놓는다. 되돌리는 함수를 페이지 이탈 때 부를 것:

  ```js
  import { installAnimationFrame } from './webgpu.js'
  const uninstallAnimationFrame = installAnimationFrame()   // three import 전에
  // …
  uninstallAnimationFrame()                                 // 정리
  ```

  직접 쓰는 코드에는 필요 없다 — `startFrameLoop`(§4)가 더 정확하고 정지 시점도 분명하다.
  이 헬퍼는 **남의 코드가 rAF를 부를 때만** 쓴다. 이미 rAF가 있는 환경은 덮지 않는다.
- Three.js는 파이프라인을 **지연 생성**하며 그 경로에 `popErrorScope()`가 섞여 있다.
  §5의 규칙대로 이 호출은 프레임 중간 제출을 만들지만 `present: false`로 표시되어
  프레임을 깨지 않는다 — 획득해 둔 캔버스 텍스처와 출력 패스가 그대로 살아남는다.
  (데모의 `three` 씬이 이 경로 전체를 시뮬레이터에서 재현·검증한다.)
