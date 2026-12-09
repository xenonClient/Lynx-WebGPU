# Lynx-WebGPU 아키텍처

Lynx 렌더 엔진 위에 W3C WebGPU 모델을 얹어, Lynx 번들의 JS가 Metal GPU에 직접 접근하게 하는 SPM 라이브러리의 설계 문서.

참고 명세:
- [W3C WebGPU](https://www.w3.org/TR/webgpu/) · [WGSL](https://www.w3.org/TR/WGSL/)
- [Metal Shading Language Specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)
- [Lynx — Integrate with Existing Apps (iOS)](https://lynxjs.org/guide/start/integrate-with-existing-apps?platform=ios)

## 1. 문제 정의

Lynx는 `<view>`/`<text>`/`<image>` 같은 선언적 엘리먼트를 렌더한다. Lynx로 만든 화면에서
파티클, 3D, 이미지 필터, GPGPU처럼 **픽셀·연산 단위로 GPU를 직접 몰아야 하는 일**을 하려면
이 모델로는 부족하다.

브라우저는 같은 문제를 WebGPU로 푼다. 그래서 이 라이브러리는 **브라우저 WebGPU와 같은 API 모양**을
Lynx 위에 제공한다 — 웹에서 쓰던 셰이더와 렌더 코드를 거의 그대로 옮길 수 있게.

## 2. 개념 매핑 (WebGPU → Metal)

| WebGPU | 이 구현 | Metal |
|---|---|---|
| `GPUAdapter` / `GPUDevice` | `LynxWebGPUContext` | `MTLDevice` |
| `GPUQueue` | 컨텍스트가 소유 | `MTLCommandQueue` |
| `GPUBuffer` | `WGPUBufferObject` | `MTLBuffer` (`.storageModeShared`) |
| `GPUTexture` / `GPUTextureView` | `WGPUTextureObject` / `WGPUTextureViewObject` | `MTLTexture` (+ `makeTextureView`) |
| `GPUSampler` | `WGPUSamplerObject` | `MTLSamplerState` |
| `GPUShaderModule` | `WGPUShaderModuleObject` | `MTLLibrary` (파이프라인마다 방출) |
| `GPUBindGroupLayout` / `GPUPipelineLayout` | `WGPUBindGroupLayoutObject` / `WGPUPipelineLayoutObject` | 인자 인덱스 배정표 |
| `GPUBindGroup` | `WGPUBindGroupObject` | `setVertexBuffer`/`setFragmentTexture` … 묶음 |
| `GPURenderPipeline` | `WGPURenderPipelineObject` | `MTLRenderPipelineState` + `MTLDepthStencilState` |
| `GPUComputePipeline` | `WGPUComputePipelineObject` | `MTLComputePipelineState` |
| `GPUCommandEncoder` | 커맨드 스트림 (JS 측) | `MTLCommandBuffer` |
| `GPURenderPassEncoder` | 스트림 명령들 | `MTLRenderCommandEncoder` |
| `GPUCanvasContext` | `WGPUSurface` | `CAMetalLayer` / 오프스크린 `MTLTexture` |
| WGSL | `LynxWebGPUShader` | MSL |

이 표는 **이 저장소가 주는 기본 구현**(`LynxWebGPUContext`)의 것이다. 오른쪽 열이 Metal이
아닌 다른 것이 될 수 있다 — 커맨드 스트림의 반대편은 `WebGPURuntime` 프로토콜이고, 구현체는
앱이 넣는다 (§3-1).

## 3. 커맨드 스트림 — 이 설계의 중심

### 문제

WebGPU는 객체 지향 API다. 한 프레임에 `setPipeline`, `setBindGroup`, `setVertexBuffer`, `draw`가
수십~수백 번 불린다. 이걸 Lynx NativeModule 호출로 1:1 매핑하면 **프레임당 브리지 왕복이 수백 번**이 되어
GPU가 아니라 브리지가 병목이 된다.

데모 `bench` 씬으로 재 보면 **왕복 비용이 페이로드 크기에 거의 비례하지 않는다** — 1KB 업로드가
0.112ms, 1MB 업로드가 0.250ms로 두 배 남짓이다. 비용의 대부분이 왕복 자체에 있다는 뜻이고,
그래서 **크기를 줄이는 것보다 횟수를 줄이는 것**이 설계의 중심이 된다.

### 해법

JS 쪽에 **WebGPU 객체 그래프를 그대로 두되, 호출을 명령으로 기록만** 한다. `queue.submit()` 시점에
쌓인 명령 배열을 **한 번의 네이티브 호출**로 넘긴다. 네이티브는 그 배열을 순서대로 해석해 Metal로 인코딩한다.

```
JS                                             Native
──────────────────────────────────────────────────────────────────
device.createBuffer(…)      → [createBuffer id=1]
pass.setPipeline(p)         → [setPipeline …]        (아직 안 보냄)
pass.draw(3)                → [draw …]
queue.submit([cb])          배치 하나가 된다 (프레임 틱 안에서는 아직 안 보냄)
(틱의 끝)                   ── executeAsync({batches}) ──▶ GPU 스레드 큐에 넣고 바로 반환
                                                         … 배치마다: 해석 → Metal 인코딩 → commit
                            ◀─ webgpu:batchresult ─────── (알릴 것이 있는 배치만)
```

### 배치는 큐에 넣는다 — JS 스레드는 기다리지 않는다

브리지는 배치를 받은 자리에서 실행하지 않는다. **전용 GPU 스레드 하나**(iOS는 직렬 디스패치 큐,
Android는 단일 스레드 실행기)에 넣고 JS로 바로 돌아온다. 디코딩·검증·인코딩·GPU 제출이 전부
`runtime.execute` 안에 있는데, 이것을 JS 스레드에서 돌리면 그 시간만큼 페이지의 JS가 멈춘다.
Chrome이 JS 스레드에서는 직렬화만 하고 나머지를 GPU 프로세스에 맡기는 것과 같은 분담이다.

Android 실기기(Snapdragon 695, three.js 후처리 씬, 프레임당 배치 18개·명령 약 227개, 디버그 빌드)에서
잰 값이다. 동기 실행에서는 JS 스레드 시간의 약 34%(프레임 53ms 중 18ms)가 `execute` 안쪽이었다.

| JS 쪽 벽시계 (프레임당) | 동기 실행 | 큐 실행 | 큐 실행 + 틱 단위로 넘기기 |
|---|---|---|---|
| 해상도 절반 | 50.1ms · 19.9fps | 33.8ms · 23.6~28.2fps | 24.4ms · 30.2fps (티커가 놓친 틱을 다음 vsync에 다시 보내면 36.0fps) |
| 원래 해상도 (GPU가 한계) | 52.3ms · 18.4fps | 32.9ms · 18.6fps | 24.9ms · 18.6fps |

fps는 **JS가 병목일 때만** 오른다 — 원래 해상도에서는 JS가 풀려도 GPU가 프레임을 정한다.
그리고 fps는 **틱 칸 단위로만 움직인다**: 이 기기(120Hz)에서 60fps를 요청하면 프레임 간격은 16.7 ·
25 · 33.3ms 중 하나라, JS 쪽 시간이 칸 경계 근처면 1ms 차이로 fps가 갈린다. Android 티커가 놓친 틱을
다음 vsync에 다시 보내기 전에는 25ms 칸이 아예 없었다 (`WebGPUFrameTicker`).

- **순서는 그대로다.** 스레드가 하나이고 받은 순서대로 실행하므로, 커맨드 스트림의 순서 계약
  (배치 = 큐 작업들 + 끝의 제출 하나, 배치는 차례로 — `docs/COMMAND-STREAM.md` §3-5)이
  스트림을 바꾸지 않고 유지된다. 배치에 기대는 다른 호출(`readBuffer` · `shaderCompilationInfo` ·
  `reset`)도 같은 큐를 탄다.
- **한 프레임 틱의 배치는 브리지를 한 번에 건넌다.** shim은 틱 안에서 배치를 모으기만 하고 틱 끝에
  `executeAsync` 한 번으로 넘긴다. 배치를 **합치지 않는다** — 목록으로 넘길 뿐이고 네이티브는 하나씩
  차례로 실행하므로 순서 계약은 그대로다. 브리지 호출에는 실어 나르는 양과 무관한 고정 비용이 있고
  (호출 자체, 그리고 GPU 스레드를 깨우는 일 — 빠른 코어가 둘뿐인 기기에서는 깨어난 스레드가 JS의
  코어를 가져간다), 위 표의 씬에서 18번의 호출이 프레임당 10.1ms였다. 한 번으로 넘기니 4.5ms가 됐고,
  호출 사이사이 JS가 코어를 잃던 시간도 약 4ms 줄었다. 결과를 기다리는 배치(`popErrorScope` ·
  `onSubmittedWorkDone()`)와 `mapAsync`는 모아 둔 것을 그 자리에서 내보낸다. **대가**: GPU 스레드가 그
  프레임을 JS 기록이 끝난 뒤에 시작하므로 화면 반영이 최대 한 프레임 늦는다 (체감은 재지 않았다).
- **결과는 늦게, 있을 때만 온다.** 스코프에 잡히지 않은 오류, pop한 오류 스코프의 결과, 크기가
  바뀐 캔버스가 `webgpu:batchresult` 전역 이벤트로 돌아온다. 알릴 것이 없는 배치(프레임 루프의
  평상시)는 아무것도 보내지 않는다 — 결과 통로가 브리지를 다시 건너지 않는다.
- **JS는 GPU 스레드보다 한 프레임까지만 앞서 간다** (`WGPUFrameQueueGate`). 제한이 없으면 실행
  안 된 프레임이 쌓여 입력 지연이 자라고, 프레임이 실행된 뒤에만 ack하면 다음 틱을 놓쳐 프레임
  간격이 두 배가 된다 (가벼운 씬에서 50 → 34fps로 실측). 대가는 최악의 경우 한 프레임의 지연이다.
- **리사이즈는 큐가 빈 프레임 경계에서 적용한다.** JS가 ack한 프레임이 아직 실행 중일 수 있으므로,
  보류된 리사이즈가 있으면 기록된 프레임이 전부 실행될 때까지 다음 틱을 미룬다.
- JS 스레드에 남는 것은 페이지의 JS와 **Lynx의 값 변환**(JS 객체 → 네이티브 컨테이너)이다. 변환은
  큐로 옮길 수 없다 (호출이 반환되기 전에 끝나야 한다). 배치를 MessagePack 바이트 하나로 실어 변환을
  줄이는 구현을 만들어 재 봤는데, 변환에서 번 2.5ms를 JIT 없는 PrimJS의 인코딩이 1.8ms 썼다 —
  순이득 0.6ms라 넣지 않았다.

핵심은 **핸들을 JS가 발급한다**는 것이다. `createBuffer`가 네이티브 왕복을 기다리지 않으므로
생성과 사용을 한 배치에 이어서 기록할 수 있다. Chrome의 WebGPU가 Dawn wire로 GPU 프로세스와
통신하는 구조와 같은 아이디어다.

그래서 **핸들 발급기는 shim 모듈 전체에 하나**다 (`allocateHandle`). 네이티브 레지스트리는
컨텍스트당 하나이고 핸들 정수만으로 객체를 찾으므로 — 디바이스별 칸이 없다 — 카운터를
디바이스마다 두면 두 번째 디바이스가 1번부터 다시 발급해 **첫 디바이스의 객체를 조용히
덮어쓴다.** 오류가 나지 않고 "내 버퍼에 남이 그리는" 증상만 남는 종류다. 레지스트리 쪽에도
겹침을 세는 카운터(`displacedHandleCount`)를 두어, 그런 일이 생기면 로그에 원인이 남는다.

부수 효과로 얻는 것:
- **오류 누적** — 명령 하나가 실패해도 나머지를 계속 실행하고, 오류를 배열로 모아 돌려준다.
  WebGPU가 잘못된 호출로 컨텍스트를 죽이지 않는 것과 같은 계약이다.
- **경로 진단** — 오류에 `commands[3].vertex.buffers[0].format` 같은 위치가 붙는다.
- **결정적 재현** — 커맨드 배열은 순수 데이터라 로그로 남기고 그대로 재생할 수 있다.

명령에 실리는 인자는 **기록 시점에 값으로 고정된다** (`snapshotValue`). 브라우저가 호출 시점에
직렬화하는 것과 같은 계약이다 — 호출 뒤 디스크립터 객체를 재사용·리셋하는 코드(three.js의
싱글턴 디스크립터 패턴)가 flush를 기다리는 명령을 오염시키지 못한다. 이 고정이 없으면
`copySize`가 flush 전에 0으로 리셋되어 **폭 0짜리 복사가 오류 없이** 나가는 식으로 조용히 깨진다.

### 3-1. 커맨드 스트림은 곧 백엔드 경계다

스트림이 **순수 데이터**라는 것에는 따라오는 성질이 하나 더 있다: 반대편에서 무엇이 도는지가
계약에 없다. 그래서 그 자리를 프로토콜로 열어 두었다 — `WebGPURuntime`(`LynxWebGPUCore`).

```
JS/webgpu.js  ──{op:…}──▶  LynxWebGPUBridge  ──▶  WebGPURuntime  ──▶  ?
                            (프로토콜만 안다)         │
                                          ┌──────────┴──────────┐
                                  LynxWebGPUContext        앱이 넣는 다른 구현
                                  (Metal — 이 저장소)      (예: Dawn 위의 런타임)
```

**런타임 구현체는 앱이 만들어 넣는다** (`LynxWebGPUHost(runtime:)`) — Lynx SDK를 이 패키지가
가져오지 않는 것과 같은 이유다(§1과 `docs/LYNX-INTEGRATION.md` §1): 버전·배포처·바이너리
크기를 앱이 정하게 한다. 브리지는 `LynxWebGPUCore`만 의존하므로 **GPU 백엔드를 링크하지 않고도
컴파일된다.**

두 구현이 지켜야 할 계약은 `docs/COMMAND-STREAM.md`에 있다. 그 계약의 **실행 자체도
`LynxWebGPUCore`가 공유한다**: `WGPUBackendEngine`이 디코딩·디스패치(51케이스 exhaustive
switch)·명세 검증·오류 스코프·프레임 수명·매핑 게이트·직렬화 락을 전부 이행하고, 백엔드는
**`WGPUBackend` 동사 프로토콜**(해석이 끝난 값으로 GPU API를 부르는 좁은 함수들)만 구현한다.
`LynxWebGPUContext`는 그 엔진에 Metal 백엔드(`WGPUMetalBackend`)를 얹은 조합이고, Dawn
백엔드(`iOS/Projects/DawnCheck`의 `DawnBackend`)도 같은 엔진 위에서 돈다 — 백엔드가 다시 쓰는
것은 정말로 "인코딩"뿐이고, op을 더하면 프로토콜 요구가 늘어 컴파일러가 모든 백엔드의
누락을 잡는다. 같은 그림을 그리는지는 적합성 스위트
(`iOS/Sources/LynxWebGPUConformance` — 라이브러리 product)가 픽셀로 확인하고, 외부에서 이
경계로 런타임을 만들 수 있다는 사실은 `iOS/Examples/ExternalRuntime`이 컴파일로 증명한다.
대체 가능 범위와 경계 재설계 경위는 `docs/extra/DAWN-BACKEND-REVIEW.md`.

### 스레딩

Lynx는 NativeModule 메서드를 **JS 백그라운드 스레드**에서 부른다. 커맨드 해석과 Metal 인코딩은
그 스레드에서 그대로 한다 — Metal은 메인 스레드를 요구하지 않고, 메인으로 넘기면 UI 작업과 경쟁해
프레임만 늦어진다.

예외는 `CAMetalLayer` 프로퍼티(포맷·크기·불투명도)로, 메인 스레드 전용이다. JS 스레드에서
`DispatchQueue.main.sync`를 걸면 메인이 Lynx 런타임을 기다리는 순간 교착이 나므로 **비동기로** 넘기고,
`getCurrentTexture`는 캐시된 설정 대신 **실제 드로어블 텍스처의 포맷**을 보고한다.

JS가 넘긴 페이로드는 배치를 시작하기 전에 **네이티브 컨테이너로 실체화한다**
(`WGPUPayload`). Lynx가 준 `NSDictionary`를 그대로 들고 있으면 중첩 디스크립터가 배치가 끝날
때까지 호스트 소유 메모리를 가리키는 창으로 남는다 — 선택이 아니라 정정된 크래시다
(`docs/COMMAND-STREAM.md` §5-1-1).

## 4. 셰이더 파이프라인 (WGSL → MSL)

```
WGSL 소스
   │  WGSLLexer            토큰
   │  WGSLParser           구문 트리 (타입 추론기가 아니라 구문 번역기다)
   │  WGSLReflectionBuilder 진입점 / 바인딩 / 전역 사용 관계(호출 그래프 고정점)
   ▼
WGSLShaderModule           ← createShaderModule 이 만드는 것 (여기까지가 Metal-free)
   │
   │  파이프라인 생성 시점: 레이아웃 → WGSLBindingAssignment
   │  MSLEmitter
   ▼
MSL 소스 → MTLLibrary → MTLFunction
```

### 왜 MSL 방출을 파이프라인 생성까지 미루나

WGSL은 `@group(g) @binding(b)`라는 2차원 좌표를 쓰고, Metal은 스테이지별 1차원 인덱스
(`[[buffer(n)]]`, `[[texture(n)]]`, `[[sampler(n)]]`)를 쓴다. 좌표 → 인덱스 변환은 **파이프라인 레이아웃**이
정해져야 결정된다. 그래서 셰이더 모듈은 파싱 결과만 들고 있다가, 파이프라인이 만들어질 때
그 레이아웃으로 MSL을 방출하고 결과를 캐시한다 (`(진입점 조합, 배정 서명)` 키).

인덱스 배정 규칙 (`WGSLMetalLimits`):
- 바인드 그룹 리소스: 그룹 → 바인딩 오름차순으로 종류별 카운터를 0부터 올린다.
- **정점 버퍼는 테이블 위쪽(30번)부터 역순.** 둘이 만나기 전까지 충돌하지 않는다 (Dawn과 같은 규칙).

### 두 가지 구조적 변환

**(1) 리소스 스레딩** — MSL에는 가변 전역이 없다. WGSL의 모듈 스코프 변수(유니폼/스토리지/텍스처/
샘플러/`var<workgroup>`/`var<private>`)를 진입점 인자로 받아 **호출 그래프를 따라 함수 인자로 내려보낸다.**
어느 함수가 무엇을 쓰는지는 호출 그래프 고정점 계산으로 구하되, 수집이 **스코프를 따진다** —
매개변수·지역 선언에 가려진 이름은 전역 사용이 아니다 (Three.js처럼 같은 이름을 모듈과 지역에
기계 생성하는 코드가 흔하다). 전역이 정당하게 주입된 함수 안에서 같은 이름의 지역 선언이 나오면
(WGSL은 합법, C++에서는 매개변수 재정의) 방출기가 지역을 `wgpu_shadow_*`로 리네임한다.

```wgsl
@group(0) @binding(0) var<uniform> u: Uniforms;
fn tint(c: vec3f) -> vec3f { return c * u.color.rgb; }   // 헬퍼가 유니폼을 읽는다
```
```metal
float3 tint(float3 c, constant Uniforms& u) { return c * u.color.rgb; }
vertex … vs_main(…, constant Uniforms& u [[buffer(0)]]) { … tint(color, u) … }
```

**(2) 진입점 래핑** — WGSL 진입점의 시그니처를 그대로 둔 `…_inner` 함수를 만들고, 스테이지 I/O 속성
(`[[attribute]]`/`[[user(locn0)]]`/`[[position]]`/`[[color(0)]]`)은 **전용 래퍼 구조체**에만 붙인다.
같은 구조체를 유니폼 버퍼와 정점 I/O에 동시에 쓰는 셰이더에서 속성이 버퍼 레이아웃을 오염시키지 않게 하기 위해서다.

### vec3 배치 문제

WGSL `vec3<f32>`는 정렬 16 / **크기 12**, MSL `float3`는 크기 **16**이다. 그래서

```wgsl
struct Light { direction: vec3f, intensity: f32 }   // WGSL: 16바이트
```
를 그대로 `struct { float3 direction; float intensity; }`로 옮기면 32바이트가 되어, JS가 WGSL 규칙으로
채운 유니폼 버퍼를 잘못 읽는다.

`WGSLLayout`이 WGSL 명세대로 오프셋을 계산하고, 방출기가
- 뒤 멤버가 12~15바이트 구간을 쓰면 → `packed_float3`(크기 12)
- 아니면 → `float3` + 명시적 `char` 패딩

으로 **WGSL 배치를 정확히 재현**한다. uniform 주소 공간에서 구조체/배열 정렬이 16으로 올라가는 규칙도 반영한다.

## 5. 캔버스 표면

`WGPUSurface` 프로토콜 하나로 두 구현을 감춘다:

- `WGPUMetalLayerSurface` — `<webgpu-canvas>` 엘리먼트의 `CAMetalLayer`. 화면 출력.
- `WGPUOffscreenSurface` — 텍스처. **테스트 하네스가 렌더 결과를 픽셀로 읽는 용도.**

JS는 문자열 id(`canvas-id` prop)로 표면을 지목한다. 엘리먼트가 화면에 붙을 때 컨텍스트에 등록하고,
사라질 때 해제한다.

`present`는 명시적 명령이 아니다. WebGPU와 마찬가지로, `getCurrentTexture()`로 얻은 드로어블은
**프레임 제출 배치가 끝날 때 자동으로 present** 되고, 드로어블 텍스처와 그 뷰의 핸들도 그때
회수된다 (브라우저와 같은 규칙 — 프레임 밖에서는 유효하지 않다).

어느 배치가 프레임 제출인지는 shim이 정한다 — `execute({commands, present})`의 `present`가
false면 `popErrorScope`·`mapAsync`가 결과를 받으려고 흘려보낸 **프레임 중간의 내부 제출**이라,
커밋만 하고 present와 핸들 회수를 뒤따라올 `queue.submit()` 배치로 미룬다. 이 구분이 없으면
내부 배치가 `writeBuffer` 하나로라도 커맨드 버퍼를 만든 순간, 획득해 둔 드로어블이 그리기도
전에 present되어 그 프레임의 남은 패스가 통째로 거부된다 (Three.js의 지연 파이프라인 생성이
정확히 이 모양이었다 — `WGPUBackendEngine.finish(_:)` 참고).

present 없이 끝난 프레임(첫 인코더 전에 검증 오류로 죽은 프레임 등)의 드로어블은 **그 캔버스가
다음에 다시 획득할 때** 회수된다 — 배치 끝마다 회수하면 위의 "프레임 진행 중" 상태를 부수기
때문이다. 이 회수는 **캔버스 단위**다: 다른 캔버스가 프레임 중간이어도 그쪽 드로어블과 핸들은
건드리지 않는다. 캔버스가 프레임 도중 사라지면(`detachCanvas` — 엘리먼트 deinit) 다시 획득할
기회 자체가 없으므로, **해제 시점에 그 캔버스의 획득분을 즉시 회수한다** — 남겨 두면 드로어블이
영영 풀로 돌아가지 못하고, 다음 present가 그리지도 않은 프레임을 죽은 레이어에 내보낸다.

## 6. 프레임 루프

JS `setInterval`로 프레임을 돌리면 화면 갱신과 어긋나 프레임이 뭉치거나 버려진다.
네이티브가 `CADisplayLink`로 몰아 주고 `webgpu:frame` 전역 이벤트로 JS를 깨우는 편이 훨씬 고르다.
`startFrameLoop(handler)`가 이 경로를 쓰고, `GlobalEventEmitter`가 없는 환경에서는 타이머로 폴백한다.

### 백프레셔 — in-flight 프레임 제한

GPU가 프레임을 소화하지 못하고 밀리면 `CAMetalLayer`의 드로어블 풀(3개)이 고갈되고,
`nextDrawable()`이 **JS 스레드 전체를 최대 1초까지 세운다** — 캔버스뿐 아니라 그 페이지의
터치 핸들러·타이머·네트워크 콜백까지 함께 멈추는 최악의 백프레셔다.

그래서 캔버스마다 in-flight 카운터를 둔다. 드로어블을 실은 커맨드 버퍼가 커밋될 때 올리고
완료 핸들러에서 내린다 (`WGPUFrameCoordinator.defaultMaxFramesInFlight = 3`). 카운터가 상한에
닿은 캔버스가 있으면 **프레임 티커가 그 틱을 통째로 건너뛴다** — JS는 깨어나지도 않으므로
블록될 일이 없고, GPU가 완료를 돌려주면 다음 틱부터 자연히 재개된다. 화면에는 프레임 드랍으로
보인다 (밀린 프레임을 기다렸다 몰아서 그리는 것보다 낫다).

티커 없이 직접 프레임을 만드는 코드는 이 게이트를 지나지 않는다 — 그 경우의 백프레셔는
이전과 같이 `nextDrawable()` 블로킹이다.

**이 회계와 present 시점은 백엔드 밖(`LynxWebGPUCore`)에 있다.** `WGPUFrameCoordinator`(캔버스별
in-flight)와 `WGPUFrameBoundary`(이 배치가 present하는가)에는 GPU 타입이 하나도 없다 — Dawn을
쓰든 Metal을 쓰든 **같은 정책이 필요한데 Dawn이 대신해 주지 않기** 때문이다
(`wgpuSurfacePresent`에는 "지금 내보내면 블록되는가"를 묻는 통로가 없다). 새 런타임은 커밋할 때
`noteCommitted(canvas:)`, 완료 핸들러에서 `noteCompleted(canvas:)`만 부르면 된다.
정책 자체는 GPU 없이 `WGPUFrameCoordinatorTests`가 검증한다.

## 7. 동시성

Swift 5 언어 모드를 쓴다. GPU 객체 그래프(`MTLBuffer`, `LynxUI` 등)는 Sendable이 아닌 참조 타입을
JS 스레드와 메인 스레드가 공유하므로, 컴파일러 격리 대신 **명시적 락**으로 보장한다:

| 자원 | 보호 | 접근 스레드 |
|---|---|---|
| `WGPUObjectRegistry` (핸들 → 객체) | `NSLock` | JS(생성/조회), 메인(해제) |
| `LynxWebGPUContext.surfaces` | `NSLock` | JS(조회), 메인(등록/해제) |
| 커맨드 실행 | `executionLock` — 한 번에 하나 | GPU 스레드 (브리지의 직렬 큐 — §3). 브리지 없이 `runtime.execute`를 직접 부르면 부른 스레드 |
| `WGPUFrameQueueGate` (JS가 앞서 간 프레임 수) | `NSLock` | JS(프레임 기록 끝), GPU 스레드(프레임 실행 끝), 메인(프레임 경계 판단) |
| 표면 동사 (`attachCanvas` · `attachOffscreenCanvas` · `resizeCanvas` · `detachCanvas` · `readCanvasPixels`) | 같은 `executionLock` — `WGPUBackend`의 "모든 동사는 실행 락 아래" 계약. 메인이 JS 배치 하나를 기다릴 수 있다 (`processEvents`만 `try()`로 건너뛴다) | 메인(등록·레이아웃·해제), JS·테스트(픽셀 읽기) |
| `WGPUMetalLayerSurface.cachedSize` | `NSLock` | 메인(쓰기), JS(읽기) |
| `WGPUFrameCoordinator` (캔버스별 in-flight) | `NSLock` | JS(커밋), GPU 완료 핸들러(완료), 메인(조회) |
| `WGPUShaderModuleObject.libraryCache` | `NSLock` | JS |

락 구간에서는 딕셔너리 조작만 하고 GPU 작업은 하지 않는다.

## 8. 의도적으로 하지 않은 것

- **런타임 검증 전부** — WebGPU 명세의 사용 플래그·포맷 호환성 검사를 다 하지는 않는다.
  **Metal 검증 레이어가 단언(abort)으로 답하는 것은 전부 엔진이 먼저 막는다** — 핸들, 복사
  영역, 드로우 인자, 뷰포트·시저, 서브리소스 범위, 패스 구조, 파이프라인↔패스 호환성, limits.
  검증 레이어가 오류로 보고하는 나머지(사용 플래그 조합 등)는 거기에 맡긴다.
- **WGSL 타입 추론기** — 구문 번역기다. MSL이 C++ 기반이라 대부분의 연산자·생성자 의미가 그대로 옮겨진다.
  옮길 수 없는 것은 조용히 틀리게 만들지 않고 명시적으로 거부한다 (`docs/WGSL.md` §4).
- **GPU 완료 통지** — 스트림에 완료 콜백 통로가 없다. `onSubmittedWorkDone()`은 네이티브가 그
  배치를 **실행한 뒤**(GPU가 끝낸 뒤가 아니다) resolve되고, 실제로 GPU를 기다리는 것은
  `mapAsync()`뿐이다 (`docs/WEBGPU-API.md` §8).
