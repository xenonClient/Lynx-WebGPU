# 테스트 가이드

## 1. 전략

GPU 코드는 "돌려 보고 눈으로 확인"에 기대기 쉽다. 이 저장소는 그 반대로 간다 —
**모든 계층을 시뮬레이터·기기 없이 검증**하고, 눈으로 볼 것은 디버깅 보조로만 남긴다.

| 계층 | 어떻게 검증하나 | 도구 |
|---|---|---|
| Core (디스크립터·커맨드 디코딩·핸들) | 순수 단위 테스트 | XCTest |
| Shader (WGSL → MSL) | 문자열 단언 **+ 실제 Metal 컴파일러 통과** | `MetalCompilerHarness` |
| **커맨드 스트림 계약** (런타임 무관) | 오프스크린 렌더 후 **픽셀 값 단언** — 어느 `WebGPURuntime`에든 건다 | `LynxWebGPUConformance` |
| Metal 백엔드 | 오프스크린 렌더 후 **픽셀 값 단언** | `RenderHarness` |
| 커맨드 해석기 | 오류 누적·경로·핸들 수명 계약 | `RenderHarness` |
| Lynx 브리지 | 컴파일 검증 + 호스트 앱 수동 확인 (**데모 앱 빌드로만** — SPM 타깃이 아니다) | `xcodebuild` |
| JS 클라이언트 | Swift 상수와의 값 일치 + 동작 검증(바이너리 경로·캐시·수명) | `JSConstantParityTests`, `JS/tests` (node:test) |

브리지는 Lynx 런타임이 있어야 의미가 있으므로 단위 테스트 대상이 아니다 —
로직이 생기면 `LynxWebGPU`로 내리는 것이 원칙이다.

## 2. 실행

```zsh
swift test                                      # 전체 (554개, 약 25초 — 셰이더 테스트가 Metal 컴파일러를 부른다)
swift test --filter LynxWebGPUCoreTests         # 디스크립터/핸들
swift test --filter LynxWebGPUShaderTests       # 트랜스파일러 (+ Metal 컴파일 검증)
swift test --filter LynxWebGPUTests             # GPU 렌더 + 해석기
swift test --filter test_theTriangleIsDrawn      # 개별 테스트
```

JS 클라이언트(shim) 테스트 — 의존성 없이 node 내장 러너로 돈다.
`NativeModules.WebGPU`를 목으로 바꿔 커맨드 페이로드·왕복 횟수를 단언한다:

```zsh
cd JS && npm test            # NODE_OPTIONS=--expose-gc node --test 'tests/*.test.mjs' — 파일 30개 · 케이스 202개
cd JS && npm run typecheck   # JSDoc 기준 타입 검사
```

`--expose-gc`는 **`NODE_OPTIONS`로 넘겨야 한다.** `node --expose-gc --test`로 주면 러너가
테스트 파일을 도는 자식 프로세스에 그 플래그를 물려주지 않아 `globalThis.gc`가 없고,
GC 수명 테스트 3개가 **조용히 스킵된다** (실패가 아니라 스킵이라 통과처럼 보인다).

바이너리 경로는 커맨드에 실린 `data`가 **진짜 `ArrayBuffer`인지**까지 단언한다. 뷰(TypedArray)가
새어 나가면 Lynx가 `{"0":1,…}` 객체로 바꿔 **오류 없이 조용히** 깨지므로, 바이트 비교만으로는
부족하고 `instanceof ArrayBuffer`를 함께 봐야 한다.

타입 검사는 `JS/tsconfig.json`(`checkJs`)이 JSDoc을 읽어 돌린다. 브라우저 전역을 실수로 쓰는 것을
막으려고 **DOM lib을 켜지 않고**, 호스트가 실제로 주는 것만 `JS/lynx-env.d.ts`에 적어 둔다.

iOS 컴파일 확인 — **엔진만** 본다. `--scratch-path`를 꼭 준다 (기본 `.build`에 iOS 산출물이
섞이면 이후 macOS `swift test`가 깨진다):

```zsh
swift build --scratch-path .build-ios --sdk "$(xcrun --sdk iphonesimulator --show-sdk-path)" \
  --triple arm64-apple-ios17.0-simulator
```

**Lynx 브리지는 이 명령에 들어오지 않는다.** 이 패키지는 Lynx를 의존성으로 갖지 않으므로
(`docs/LYNX-INTEGRATION.md` §1) 브리지의 `#if canImport(Lynx)`가 꺼진 채 지나간다 —
**브리지를 고쳤으면 데모 앱 빌드가 유일한 컴파일 검증**이다:

```zsh
mise exec -- tuist generate --path iOS --no-open
arch -arm64 xcodebuild -workspace iOS/LynxWebGPUDemo.xcworkspace -scheme WebGPUDemo \
  -configuration Debug -sdk iphonesimulator \
  -destination 'platform=iOS Simulator,name=iPhone 17,OS=26.2' -derivedDataPath .derivedData-cli build
```

## 2-1. 적합성 스위트 — 런타임을 갈아끼워도 도는 검사

`iOS/Sources/LynxWebGPUConformance`는 **테스트 타깃이 아니라 라이브러리**다. SPM의 테스트 타깃은
다른 패키지가 가져다 쓸 수 없으므로, 저장소 밖에서 만든 런타임(예: Dawn 위에 얹은 구현)이
같은 스위트로 자신을 증명할 수 있게 하려면 라이브러리여야 한다.

```swift
let outcomes = WebGPUConformance.run(on: myRuntime)
print(WebGPUConformance.summary(outcomes))     // "conformance 31/31 passed"
```

검사는 **커맨드 스트림 · `readCanvasPixels` · `readBuffer` · `adapterInfo`만** 쓴다.
백엔드 내부를 들여다보는 검사는 여기 들어올 수 없다 — 그러면 다른 런타임에서 돌지 않는다.

기존 GPU 테스트는 이 기준으로 두 종류로 갈린다:

| 종류 | 파일 | 다른 런타임에서 |
|---|---|---|
| **계약** — 커맨드 스트림 수준 | `CommandInterpreterTests` `RenderPipelineTests` `ErrorScopeTests` `StencilTests` `QuerySetTests` `RenderBundleTests` `IndirectDrawTests` `CompressedTextureTests` `ExternalImageTests` `OffscreenReadbackTests` | 그대로 옮길 수 있다. 스위트가 그중 **핵심을 추려** 라이브러리로 옮겨 둔 것이다 |
| **Metal 내부** | `MetalMappingTests` `StagingPoolTests` `SurfaceInFlightTests` `RenderHarnessTests` | 옮겨지지 않는다 — 인자 테이블 배정·스테이징 풀·드로어블 회계는 이 백엔드에만 있다 |

검사는 렌더 기초·동치성·오류 모델(20개 — `Checks.swift`)에 더해 **경계 계약**(11개 —
`LifecycleChecks.swift`)을 본다 — present:false의 프레임 스코프 핸들 생존(Three.js 회귀)·
present 후 만료·빈 present 배치의 프레임 닫기, `readBuffer`(매핑 재진입 거부 포함)·
**`MAP_WRITE` 쓰기 매핑**(현재 내용으로 시작·`unmapBuffer`의 `data`가 버퍼 오프셋에 써지는지 —
Dawn은 `COPY_DST` 없는 버퍼라 큐 쓰기로는 통과할 수 없다)·
`resizeCanvas`·`shaderCompilationInfo`의 6키·msl-optional(성공 또는 깨끗한 `unsupported`)·
내장 PNG로 `decodeImage`→업로드 픽셀 왕복·`isReadyForNextFrame`·**펌프 동시성**
(`processEvents`가 `execute`와 동시에 불려도 견디는가).
단순한 씬에서는 어긋나도 티가 안 나는 자리들이라 스위트가 직접 몬다.

`ConformanceTests`가 기본 런타임을 스위트에 걸고, **스위트가 실제로 걸러 내는지도 함께 잰다** —
응답·페이로드·콜백을 일부러 망가뜨린 런타임(`MisbehavingRuntime`)을 걸어 실패가 나오는지 본다.
항상 통과하는 적합성 스위트는 "31/31"이라는 문장이 아무것도 보증하지 못하게 만든다.

### 스위트를 거는 자리 셋 — 백엔드 × 플랫폼

같은 31검사를 **세 곳**에서 돌린다. 빠진 칸이 생기면 그 조합만 검증 없이 배포된다:

| 자리 | 백엔드 | 플랫폼 | 실행 |
|---|---|---|---|
| `iOS/Tests/LynxWebGPUTests/ConformanceTests` | Metal | **macOS** | `swift test` (회귀 스크립트에 포함) |
| `iOS/Projects/WebGPUDemo/Tests` (스킴 `WebGPUCheck`) | Metal | **iOS** | 아래 xcodebuild |
| `iOS/Projects/DawnCheck/Tests` (스킴 `DawnCheck`) | Dawn | **iOS** | 아래 xcodebuild |

`swift test`는 macOS다 — 드라이버도 GPU 패밀리도 iOS와 다르다. **정작 실려 나가는 곳은
iOS**이므로 기본 백엔드(Metal)도 거기서 재야 한다. 이 칸이 비어 있던 동안에는 실험
백엔드(Dawn)만 iOS 검증을 받는 뒤집힌 모양이었다.

두 iOS 검증은 적합성 외에 **크래시 하드닝**(`*HardeningTests`)도 같은 적대 입력으로 돌린다 —
음수·거대값·NaN이 트랩이 아니라 validation 오류가 되는지 본다. Metal 쪽이 특히 중요하다:
Metal 검증 레이어는 잘못된 인자에 `assert`로 프로세스를 죽이지만 Dawn은 오류를 돌려준다.

```zsh
mise exec -- tuist generate --path iOS --no-open   # 스킴: WebGPUDemo · WebGPUCheck · DawnCheck · DawnDemo
arch -arm64 xcodebuild -workspace iOS/LynxWebGPUDemo.xcworkspace -scheme WebGPUCheck \
  -destination 'platform=iOS Simulator,name=iPhone 17,OS=26.2' -derivedDataPath .derivedData-cli test
```

기준선 (2026-10-19, 시뮬레이터): **적합성 30/31 통과 · 1 건너뜀 · 0 실패.** 건너뜀은 Dawn과 같은
`indirect-draw-equivalence`다 (시뮬레이터는 간접 인자를 지원하지 않아 런타임이 기능을 광고하지 않는다).
macOS의 `swift test`에서는 같은 스위트가 31/31이다.

### 외부 주입 검증 픽스처

`iOS/Examples/ExternalRuntime`은 저장소 **밖** 백엔드의 시야 — `LynxWebGPUCore`와
`LynxWebGPUConformance` product만 링크하고 Metal 엔진은 못 보는 — 를 흉내 내는 중첩
패키지다. **Core의 public 표면을 바꾼 뒤에는 이것도 돌려 본다** (회귀 스크립트에는 없다 — 빌드
비용 때문). 여기서 깨지면 외부 구현자가 깨진다:

```zsh
swift build --package-path iOS/Examples/ExternalRuntime                      # 컴파일 검증
swift run --package-path iOS/Examples/ExternalRuntime external-runtime-check # 31검사 전수 판정 검증
```

### Dawn 연동 검증 — `iOS/Projects/DawnCheck`

**진짜 Dawn 위의 `WebGPURuntime` 구현**을 같은 스위트에 거는, **`iOS/` 워크스페이스의 별도
프로젝트**다 (`Workspace.swift` — 데모 로직과는 완전히 분리, 스킴만 추가된다).
[Dawn-xcFramework](https://github.com/xenonClient/Dawn-xcFramework) 프리빌트 바이너리를 쓰고,
iOS 전용이라 실행은 시뮬레이터 유닛테스트다:

```zsh
mise exec -- tuist generate --path iOS --no-open        # 스킴 셋: WebGPUDemo · DawnCheck · DawnDemo
arch -arm64 xcodebuild -workspace iOS/LynxWebGPUDemo.xcworkspace \
  -scheme DawnCheck -destination 'platform=iOS Simulator,name=iPhone 17,OS=26.2' \
  -derivedDataPath .derivedData-cli test
```

기준선 (2026-10-19, 시뮬레이터): **적합성 30/31 통과 · 1 건너뜀 · 0 실패.** 건너뜀은
`indirect-draw-equivalence` — 시뮬레이터의 간접 드로우가 Metal 단언으로 죽는 경로라
런타임이 기능을 광고하지 않는다 (실기기에서는 광고해도 된다). 렌더 번들 동치성은
Metal 백엔드의 엔진 record/replay와 달리 **진짜 Dawn 렌더 번들**로 통과한다.
Dawn 쪽은 `DawnBackend`(인코딩 동사)만 있고 오케스트레이션은 Metal과 같은
`WGPUBackendEngine`(Core)이라, 와이어 정책·프레임 수명·펌프 직렬화는 검증할 것도
공유된다 — 이 스위트가 재는 것은 인코딩 차이뿐이다.

**화면 연동은 같은 프로젝트의 DawnDemo 앱**이 실증한다 — 데모의 씬 목록·런처·`.lynx.bundle`을
그대로 쓰고, 다른 것은 런타임 주입 한 줄뿐이다 (`LynxWebGPUHost(runtime: try
DawnWebGPURuntime())` — Metal 백엔드 `LynxWebGPU`는 링크하지 않는다). 화면 표면은
`WGPUSurfaceSourceMetalLayer`, in-flight 페이싱은 Core의 `WGPUFrameCoordinator` 그대로다:

```zsh
arch -arm64 xcodebuild -workspace iOS/LynxWebGPUDemo.xcworkspace \
  -scheme DawnDemo -configuration Debug -sdk iphonesimulator \
  -destination 'platform=iOS Simulator,name=iPhone 17,OS=26.2' \
  -derivedDataPath .derivedData-cli build
xcrun simctl install <device> .derivedData-cli/Build/Products/Debug-iphonesimulator/DawnDemo.app
xcrun simctl launch <device> org.lynxwebgpu.dawndemo -demo triangle
```

**전체 씬 스위프 (2026-08-08, 시뮬레이터 · 24씬)** — 씬마다 8초 구동해 런타임 오류 로그와
화면을 수집한 결과다. 씬·브리지·JS는 전부 무변경이다:

| 분류 | 씬 |
|---|---|
| 무오류 구동 (21) | arraybuffer · bench · blending · bundle · constants · **contracts(10/10)** · cube · dynamic · **fog** · **hdr** · **images** · interactive · particles · readback · scrollpass · **stencil** · **query** · texture · triangle · **wgsl** · **three** (three.js WebGPURenderer r185 — 자체 검증 16/16 · 60fps). 굵은 씬들은 명세 위반을 고쳐 합류했다 (2026-08-09, fog는 2026-09-03 — WGSL 예약어 `active`·`patch`를 식별자로 써서 Tint가 모듈을 거부했다; 자체 트랜스파일러는 통과시킨다): stencil·query는 auto 파생 레이아웃 공유 → **명시적 공유 레이아웃**으로, wgsl·hdr은 varying 분기 안 `textureSample` → **균일 흐름으로 끌어올려 select**로, images·contracts는 리드백 `bytesPerRow` 32 → **256**으로. contracts의 번들·역방향 검사는 백엔드 무관 판정으로 바꿨다 (Metal은 실행 시점에 `setIndexBuffer` 문구, Dawn은 명세대로 finish 시점에 `Index buffer` 문구 — 둘 다 격리 성립) |
| 의도된 오류 수신 (1) | spec — 씬 자체가 validation 오류를 유발해 수신 경로를 검증한다 (3건 수신, 정상) |
| 의도된 거부 (2) | gpudriven — 간접 드로우를 시뮬레이터 가드가 `unsupported`로 막는다 (실기기 대상 씬) · msl — 선택 기능 거부 (`docs/COMMAND-STREAM.md` §4-1 계약) |

> **정적 씬의 mapAsync 굶주림 (2026-08-09 발견·해소).** 처음 스위프에서 contracts는
> "무오류 구동"으로 분류됐지만, 실제로는 **통과 0/10인 채 조용히 멈춰** 있었다 — 오류가
> 아니라 영원한 대기라서 오류 로그 기준 분류가 놓쳤다. 원인: 호스트 프레임 티커는 JS가
> 프레임 루프를 켠 씬에서만 돌므로, 애니메이션 없는 씬에서 `mapAsync` 완료를 실어 나를
> `processEvents` 펌프를 아무도 밟지 않았다 (Metal은 완료 핸들러가 스스로 도착해 무관).
> 해소: 엔진이 **미결 리드백이 있는 동안 자가 펌프**를 돌린다
> (`WGPUBackendCapabilities.needsEventPump` — `WGPUBackendEngine` 참고). 이 수정과
> 씬 명세 위반 수정을 거쳐 contracts는 양쪽 백엔드에서 10/10이다.
| **시뮬레이터에서 실패 (1)** | threelab (three.js 고난도 조합) — **캔버스 출력이 아예 없다.** 뿌리 하나: Dawn이 비교 샘플러를 거부하고("Compare functions are disabled with the Metal backend" — Dawn은 Metal family 3 미만에서 비교 샘플러를 끄는데 시뮬레이터가 family 2로 보고된다), three.js의 객체 바인드 그룹이 그림자용 비교 샘플러를 포함해 통째로 무효 → 모든 드로우 실패 → 합성까지 빈 화면 (오프스크린 검증 항목만 ✓). **Metal 런타임은 같은 시뮬레이터에서 씬 전체(그림자 포함 11/11)를 그린다.** 간접 드로우와 같은 계열의 시뮬레이터 family 가드로 보이며 실기기(A12+)에서 동작할 것으로 추정 — 확인 전까지 미해결로 둔다 |

발산 4건은 전부 **브라우저에서도 같은 이유로 깨질 코드**다 — Dawn의 엄격 검증이 데모의
이식성 버그를 찾아 준 것이고, 오류는 와이어 경로를 타고 씬 오버레이에 그대로 표시된다.
씬 수정 여부는 별도 결정으로 남겨 두었다.

스위프가 잡아 준 런타임 쪽 교훈 셋 (전부 반영됨): **광고와 실제가 어긋나면 안 된다** —
adapterInfo가 광고한 한계·기능을 `requestDevice`에서 **그대로 요구**해야 하고(안 하면
디바이스는 명세 기본값에 묶인다 — threelab의 256KB 유니폼이 실제로 밟았다), 기능을
광고하면 그 기능이 여는 경로(압축 텍스처 포맷 전체)까지 매핑이 닫혀 있어야 한다.

### Android — 같은 스위트를 Kotlin 런타임에

Android 런타임(`LynxWebGPUContext` — 엔진 + Dawn)도 **같은 31검사**로 잰다. 스위트는 Kotlin으로
옮겨져 있고(`Android/LynxWebGPUConformance`), 검사의 이름·순서·보내는 명령이 iOS 것과 같다 — 옮길 때
Swift 스위트를 Metal 런타임에 돌린 호출 기록을 Kotlin 스위트에 재생해 382개 호출이 일치하는 것을 확인했다.

```zsh
cd Android && ./gradlew :LynxWebGPUCore:test                    # 계약 계층 262개 (호스트 JVM)
cd Android && ./gradlew :LynxWebGPU:connectedDebugAndroidTest   # 적합성 31검사 + 백엔드 스모크 + 캔버스 합성 + 공유 텍스처 (에뮬레이터/기기)
adb logcat -d -s WebGPUConformance
```

명령과 검증된 범위는 `docs/ANDROID.md` §4에 있다.

## 3. Metal 컴파일러 하네스

트랜스파일러 테스트에서 **문자열 단언만으로는 부족하다.** 기대한 조각이 다 들어 있어도
컴파일되지 않는 MSL이 나올 수 있기 때문이다. `MetalCompilerHarness.assertCompiles(msl)`이
생성된 MSL을 `xcrun -sdk macosx metal -c`로 실제 컴파일하고, 실패하면 **진단 + 줄 번호가 붙은 MSL 전문**을 낸다.

```swift
private func translate(_ source: String, entryPoints: [String]) throws -> String {
    let module = try WGSLShaderModule(source: source)
    let bindings = try WGSLBindingAssigner.assign(groups: module.autoBindGroupLayouts(entryPoints: entryPoints))
    let msl = try module.translateToMSL(entryPoints: entryPoints, bindings: bindings)
    MetalCompilerHarness.assertCompiles(msl)     // ← 반드시 함께
    return msl
}
```

Metal 툴체인이 없는 환경에서는 조용히 건너뛴다 (문자열 단언은 그대로 돈다).

## 4. 오프스크린 렌더 하네스

`RenderHarness`는 `WGPUOffscreenSurface`(화면 없는 `MTLTexture`)를 캔버스로 등록해,
JS가 보낼 것과 **완전히 같은 커맨드 스트림**을 실행하고 결과 픽셀을 읽는다.

```swift
let harness = try XCTUnwrap(RenderHarness.make(width: 64, height: 64))

harness.executeExpectingSuccess([
    ["op": "configureCanvas", "canvas": "test", "format": "rgba8unorm"],
    ["op": "createShaderModule", "id": 1, "code": shader],
    // …
    ["op": "draw", "vertexCount": 3],
    ["op": "endPass"],
])

try harness.assertPixel(x: 32, y: 32, equals: (255, 0, 0, 255), "inside the triangle")
try harness.assertPixel(x: 1, y: 1, equals: (0, 0, 255, 255), "outside the triangle (the clear color)")
```

- `executeExpectingSuccess`는 실패 시 오류를 **경로와 함께** 그대로 보여 준다.
- `assertPixel`의 기본 허용 오차는 2 (래스터화·색공간 오차 흡수).
- 눈으로 봐야 할 때는 `harness.dumpPNG(named: "triangle")` → `.tmp/triangle.png`.
  의존성 없는 PNG 인코더가 들어 있어 별도 설치가 필요 없다. float 표면은 0~1로 잘라서 굽는다.

테스트를 짤 때는 **두 점 이상**을 단언한다 — 클리어 색만 나와도 통과하는 테스트가 되기 쉽다.
"안쪽 한 점 + 바깥쪽 한 점"이 최소 조합이다.

### 4-1. 8비트가 아닌 표면 되읽기

`WGPUOffscreenSurface.readPixels(queue:)`는 `Data`가 아니라 **`WGPUPixelReadback`**을 돌려준다.
바이트와 함께 `format` · `width` · `height` · `bytesPerRow`를 들고 있어, 호출 측이 픽셀 크기를
가정할 필요가 없다. 행 간격은 표면 포맷의 `bytesPerPixel`에서 나온다.

```swift
harness.executeExpectingSuccess([
    ["op": "configureCanvas", "canvas": "test", "format": "rgba16float"],
    // …
])

let readback = try harness.readback()
XCTAssertEqual(readback.format, .rgba16float)
XCTAssertEqual(readback.bytesPerRow, 64 * 8)          // 픽셀당 8바이트

// 1.0 초과·음수가 그대로 살아 있는지 — half-float을 쓰는 이유가 이것이다.
try harness.assertPixelFloat(x: 32, y: 32, equals: SIMD4<Float>(2.5, 0.5, -0.25, 1))
```

- `harness.pixel(x:y:)`(0~255 정수)는 **8비트 표면용**이다. float 표면에는
  `pixelFloat(x:y:)` / `assertPixelFloat(...)`을 쓴다 (기본 허용 오차 0.01).
- `readback.rgba(x:y:)`는 채널이 균일하게 늘어선 포맷만 편다 — unorm8/snorm8 계열,
  f16 계열, f32 계열. `bgra8unorm`은 RGBA 순서로 바꿔 준다. **색공간 변환은 하지 않는다**
  (`-srgb` 포맷도 저장된 값을 그대로 정규화할 뿐이다).
- `rgb10a2unorm`·`rg11b10ufloat`처럼 비트가 채널 경계를 넘어 팩된 포맷과 정수 포맷은
  **던진다** — `data`를 직접 해석해야 한다.
- **depth/stencil 표면은 `readPixels` 자체가 던진다.** Metal blit이 aspect 지정 없이
  한 덩어리로 복사할 수 없고, `depth32float-stencil8`은 픽셀당 바이트가 연속된 블록으로
  존재하지도 않는다.

이 계약은 `OffscreenReadbackTests`(표면 쪽)와 `WGPUPixelReadbackTests`(해석 쪽, GPU 불필요)가
못 박는다. 예전 구현은 픽셀당 4바이트를 가정해서 `rgba16float` 표면에서 **오류 없이** 길이도
해석도 틀린 바이트를 돌려줬다 — 그 회귀를 막는 것이 이 두 파일의 목적이다.

`Data`를 돌려주던 시절의 코드를 옮기는 법은
[`docs/extra/260801-readpixel-migration-guide.md`](extra/260801-readpixel-migration-guide.md)에 있다.

### 4-2. 동치성 단언 — "같은 결과를 내야 하는 두 경로"

점 단언으로는 약한 기능이 있다. 간접 드로우·렌더 번들처럼 **계약 자체가 "직접 경로와 결과가
같다"**인 것은 고른 두 점만 우연히 맞아도 통과하기 때문이다. 그럴 때는 프레임 전체를 비교한다:

```swift
harness.executeExpectingSuccess(직접경로)
let reference = try harness.frameBytes()

harness.executeExpectingSuccess(간접경로)
try harness.assertFrameEquals(reference, "an indirect draw must match a direct draw")
```

실패하면 **처음 어긋난 픽셀의 좌표와 두 값**이 나온다 ("N바이트 다름"만으로는 못 고친다).
이 단언이 다름을 실제로 잡는지는 `RenderHarnessTests`가 못 박는다 — 토대가 되는 단언이라
"항상 통과"가 되면 그 위의 모든 동치성 테스트가 조용히 무의미해진다.

버퍼 리드백은 동기 헬퍼를 쓴다 (`XCTestExpectation` 보일러플레이트가 리드백 테스트마다
반복되던 것을 없앤다):

```swift
let values = try harness.readBufferSync(handle: 3, as: Float.self, size: 32)
```

기기마다 갈리는 기능은 `supports(_:)`로 나눠 건너뛴다 — GPU 유무만 보던 조건의 확장이다:

```swift
try XCTSkipUnless(harness.supports(.timestampQuery), "this device does not support timestamp counters")
try XCTSkipUnless(harness.supports(.indirectArguments), "this device does not support indirect arguments")
```

## 5. 컨벤션

- 테스트 파일은 대상 타입/영역당 1개, 각 모듈 `iOS/Tests/` 아래.
- 메서드 명명: `test_<대상동작>_<조건>_<기대결과>` — **영문 lowerCamelCase**.
  예: `test_aScalarAfterVec3UsesAPackedVectorAndPaddingToMatchTheWGSLLayout`
- GPU가 필요한 테스트는 `setUpWithError`에서 `XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, …)`.
- 비동기 경로(`readBuffer`)는 `XCTestExpectation`으로 검증한다.
- 테스트 더블은 손으로 만든다 (모킹 라이브러리 없음).

## 6. 커버리지 대상 (Swift 563 + JS 202 — 테스트 **케이스** 수다)

| 영역 | 파일 | 주요 케이스 |
|---|---|---|
| 값 디코딩 | `WGPUValueReaderTests` | 기본값, NSNull, 열거형 후보 안내, 색/크기 두 표기, **바이너리 세 표현(Data·base64·바이트배열)**, 경로 누적 |
| 호스트 페이로드 | `WGPUPayloadTests` + `HostPayloadTests` | 실체화한 페이로드가 **원본을 비워도** 같은 값을 읽는지, **중첩 컨테이너까지** 옮겨졌는지(실체화를 건너뛰면 원본을 그대로 본다는 대조군), 구조·잎 타입 보존, **`Data`는 참조로만 옮김**(프레임마다 딥카피 금지), 빈 컨테이너 통과, **ObjC 트리로 들어온 페이로드가 프레임을 그려 내는지** |
| 디스크립터 | `WGPUDescriptorTests` | 크기 유추, 범위 검증, 명세 기본값, auto/명시 레이아웃, 블렌드 기본값 |
| 핸들 레지스트리 | `WGPUObjectRegistryTests` | 등록/조회/해제, 타입 불일치 진단, **증식 경고 임계(4096 → 두 배씩)**, **살아 있는 핸들 덮어쓰기 감지**(해제 뒤 재사용은 겹침이 아니다) |
| 커맨드 디코딩 | `WGPUCommandDecodeTests` | **51개 op 전수 디코딩과 op 이름 왕복**, 알 수 없는 op은 경로 달린 `unsupported`, 깨진 filter의 `pushErrorScope`도 케이스는 만들어짐, 번들의 커맨드 리더 보존, **정수 EnforceRange**(동적 오프셋·그 밖의 op 전반), `dispatchWorkgroups`의 0 유지·생략 시 1·음수 거부, `unmapBuffer`의 write-back 필드(offset+data · data 없음 · 깨진 data 거부), `copyExternalImageToTexture` destination의 `premultipliedAlpha`·`colorSpace`(기본값 · 디코드 · 모르는 색 공간 거부) |
| 오류 스코프 스택 · 배치 응답 | `WGPUErrorScopeStackTests` | 빈 스택 pop은 unmatched, 필터 매칭/비매칭, 안쪽 우선, 잡은 첫 오류 하나만, placeholder는 깊이만, 네 오류 종류 → 세 필터, discardAll, pop 응답 모양, **깨끗한 배치의 필수 키 셋**, 잡힌 오류는 `errorScopes`로만, pop 순서 유지, `canvases`의 크기, 지연 오류 큐 drain과 스레드 안전 |
| 프레임 회계 | `WGPUFrameCoordinatorTests` | in-flight 한도 도달 시 차단·완료로 해제, 커밋보다 많은 완료에도 음수 금지, 미추적 캔버스는 항상 ready, 포화 캔버스 하나가 전체를 막음, 잊힌 캔버스 해제, 한도 변경(0 이하는 1로), 동시 통지의 일관성, `present:false`는 프레임 중간 제출, 빈 present 배치가 틱을 닫음 |
| 프레임 틱 게이트 | `WGPUFrameTickGateTests` | 두 번째 틱은 ack를 기다림, 매 틱 ack면 건너뜀 없음, 잃어버린 ack는 타임아웃으로 만료(루프를 죽이지 않음), 늦은 ack는 한 번만 염, reset, 대기 없는 ack는 무동작 |
| 캔버스 리사이즈 시점 | `WGPUCanvasResizeGateTests` | 루프가 없으면 바로 적용, **루프가 도는 동안은 프레임 경계까지 보류**, 같은 크기는 변화가 아님, 경계 전 마지막 크기만 적용, 적용된 크기로 되돌아가면 보류 취소, 루프 정지 시 보류분 반환, 캔버스별 독립·순서 유지, 새 표면은 제 크기를 가져오고 보류를 취소, 잊힌 캔버스는 다음 크기를 그대로 받음 |
| 픽셀 되읽기 해석 | `WGPUPixelReadbackTests` | half→float(서브노멀·Inf·NaN), **1.0 초과·음수 보존**, BGRA 순서, 없는 채널 기본값, 행 패딩, 팩된/정수 포맷 거부 |
| 공유 텍스처 요청 | `SharedTextureRequestTests` | `{key, url, resizeWidth?, resizeHeight?, label?}` 파싱, 빈 키·url과 1 미만 리사이즈 거부(경로 포함), **리사이즈 규칙**(둘 다 그대로 · 하나는 비율로 올림(HTML과 같다) · 나누어떨어지면 그대로 · 0이 되지 않음 · 없으면 원본), 같은 픽셀 판정(키·라벨 무관), 브리지 진입점의 **콜백 1회**, 공유 텍스처가 없는 런타임은 `unsupported` |
| JS↔Swift 상수 | `JSConstantParityTests` | `JS/webgpu.js`의 사용 플래그·스테이지·컬러마스크가 Swift OptionSet과 같은 값인지 |
| in-flight 프레임 | `SurfaceInFlightTests` | 카운터 계약(3에서 포화·완료로 해제), 컨텍스트 집계, 해석기 커밋/완료 통지(표면당 1회), CAMetalLayer 헤드리스 왕복 |
| 캔버스 변화 알림 | `JS/tests/canvas-change.test.mjs` | `webgpu:canvaschange` 뒤 첫 `getSize()`가 제출 없이 새 크기 · **바뀐 뒤 첫 프레임의 캔버스 크기와 텍스처 크기가 일치** · 현재 텍스처 만료 · 표면이 사라지면 0, 돌아오면 새 크기 · 다른 캔버스는 건드리지 않음 · 깨진 페이로드 무시 · 에미터가 없어도 응답으로 따라감 |
| 프레임 경계 | `JS/tests/frame-boundary.test.mjs` | present는 **틱의 끝**에 한 번(명세 "updating the rendering") · 마무리 배치는 명령이 없어도 나감 · 작업 없는 틱은 브리지 미통과 · 루프 밖 submit은 그 자리에서 present · 콜백이 던져도 present는 나가고 오류는 안 삼킴 · **티커 참조 계수**(남의 stop에 안 끌려감) · `getCurrentTexture`는 만료 전까지 **같은 텍스처**(present·configure·리사이즈에서 만료, 설정 전엔 `InvalidStateError`) |
| JS 클라이언트 | `JS/tests` (node:test) | **바이너리 경로(ArrayBuffer 타입·뷰 오프셋 반영·불필요한 복사 없음·양방향)**, 캔버스 크기 캐시(프레임당 왕복 1회·리사이즈 반영), GC 자동 해제(중복 방지·프레임 스코프 제외), **큐에 넣은 배치의 결과(`webgpu:batchresult` — 늦게 와도 배치 번호로 짝·디바이스별 오류 전달·깨끗한 배치는 `reply` 없음·캔버스 크기·`submit()`은 반환값 없음·`onSubmittedWorkDone`은 결과를 기다림·`liveObjectCount`·이미터가 없으면 기다리지 않음)**, **틱 단위 넘기기(한 틱의 배치는 브리지 호출 한 번·순서 유지·틱 밖은 매번·기다리는 배치와 리드백은 즉시·호출 실패 시 묶음 전체 정리)**, **짝 없는 pop의 `OperationError` reject**, **알 수 없는 filter의 동기 `TypeError`**, **브리지 호출 실패 시 대기 스코프 정리**, **번들 `finish()` 재호출 거부·리소스 retain**, **`device.features`(요청한 것만·미지원 요구 거부)·영원히 pending인 `device.lost`**, **flush의 `present` 표시(submit=프레임 / popErrorScope·mapAsync=내부)**, **기록 시점 스냅샷(호출 뒤 copySize·origin·clearValue 재사용/리셋이 스트림에 안 샘)**, **비동기 파이프라인 생성(스코프 두 겹을 한 배치에·`GPUPipelineError` reason 매핑·실패 핸들 회수)**, **`uncapturederror`(GPUError 하위 클래스 매핑·`onError`와 병행·리스너 예외 격리·스코프에 잡힌 오류는 제외)**, **명세 읽기 전용 속성**(GPUTexture 7종·기본값·`textureBindingViewDimension` 유도, `GPUBuffer.mapState` 3상태), **`installAnimationFrame`(틱 경계·예약 비면 링크 해제·기존 rAF 미침범)**, **`copyBufferToBuffer` 오버로드 4형태·`clearBuffer` 인자 전달**, **캔버스 컨텍스트 동일성**(같은 id면 같은 객체 — 갈리면 설정 상태가 핸들마다 달라진다), **디버그 마커가 인코더 4종에 다 있는지**(클래스 계층이 갈려 한쪽만 넣기 쉽다), **`getCompilationInfo`(먼저 flush·실패해도 안 던짐)**, **`getMappedRange` 부분 매핑**(**버퍼 오프셋** 기준·쓴 내용 되돌리기·정렬/겹침/범위 거부·4의 배수 아닌 매핑 전체 읽기), **`mapAsync(GPUMapMode.WRITE)`**(`unmap()`이 `offset`+`data`를 싣는지·mode/usage 불일치와 정렬 위반은 네이티브 전에 reject) |
| WGSL 트랜스파일 | `WGSLTranspilerTests` | 삼각형(정점속성+유니폼+헬퍼), 리소스 스레딩, 리플렉션, vec3 배치(**정수 vec3의 `packed_int3`/`packed_uint3` 포함**), 컴퓨트/스토리지, 텍스처/샘플러/스토리지텍스처, 제어흐름, workgroup 변수, 오류 보고, 바인딩 배정, **MSL 예약어 맹글링**, **부동소수 `%`**, **벡터 성분 추론**, **추상 정수 벡터(문맥으로 굳는 `vec3(1)`)**, **파이프라인 상수**, **확장 선언**, **`arrayLength()` 크기 표**, **외부 텍스처**, **함수 지역 `const` 배열 크기**, **전역 섀도잉**(가려진 전역은 주입 안 함 — 매개변수·지역·전이 전달, 주입과 겹친 지역 선언 리네임, 중첩 블록 복원), **도달 가능성**(안 부르는 함수 미방출·전이적 도달·진입점별로 다름) |
| 셰이더 안전성 | `ShaderSafetyTests` (방출 + Metal 컴파일) | 고정 배열·벡터 성분·행렬 열 인덱스 클램프(읽기·쓰기·복합 대입), 런타임 배열의 버퍼 크기 클램프(단독·`let` 포인터·별칭 구조체·구조체 포인터), **포인터 매개변수를 거친 인덱스 거부**, 원소 0개 바인딩의 쓰기 폐기, 지역 섀도잉은 표에 안 묶임, 0 나눗셈 필터, 시프트 마스킹, float→int 포화, workgroup 변수·atomic 0 초기화와 배리어, discard 뒤 스토리지 쓰기 마스킹, 무한 루프의 탈출 조건, **내장 함수 인자 개수 검사**(부족·초과·경계값 통과) |
| 외부 코퍼스 | `SampleCorpusTests` | 공식 webgpu-samples 셰이더 통과율 리포트 (§7, 기본 스킵) |
| GPU 렌더 | `RenderPipelineTests` | 삼각형, 유니폼(**정수 vec3 배치를 GPU가 읽은 값으로** — `packed_int3`/`packed_uint3`가 12바이트로 서지 않으면 뒤 필드가 밀린다), 인덱스 드로우, 알파 블렌딩, 컴퓨트+readback, 텍스처 샘플링, **`arrayLength()`가 바인딩된 크기를 돌려주는지**, **가장자리 클램프 샘플링**, 깊이 테스트, **rgba16float 표면이 SDR 범위 밖 값을 보존하는지**, **전역 섀도잉의 스코프 해석이 런타임 값까지 옳은지** |
| 셰이더 안전성 (GPU 값) | `ShaderSafetyRenderTests` | 범위 밖 읽기는 마지막 원소로·쓰기는 버퍼 안으로 클램프(직접·`let` 포인터·별칭 구조체 멤버), 배열 시작보다 작은 바인딩은 `minBindingSize`로 바인드 그룹 생성에서 거부, workgroup 메모리 0 시작, discard된 프래그먼트의 스토리지 미기록, 0 나눗셈의 명세 동작 |
| 오프스크린 되읽기 | `OffscreenReadbackTests` | 포맷별 행 간격·길이(1~16B/픽셀), **depth/stencil 거부**, configure 전 거부 |
| 커맨드 해석기 | `CommandInterpreterTests` | 알 수 없는 명령, 없는 핸들, 오류 누적, 패스 상태, 캔버스 진단, 셰이더 실패 시 MSL 첨부, 드로어블 핸들 수명, **프레임 경계가 배치가 아니라 present인지**, 복사/읽기, 범위 검증, reset, 어댑터 정보, **큐 쓰기의 큐 타임라인 순서(앞선 제출 뒤·같은 배치 인코더 작업 앞·열린 패스 안에서도 수락)**, **배열 레이어 업로드**, **버퍼 매핑 상태(매핑 중 큐 작업 거부·중복 매핑 거부·unmap 후 복귀)**, **`MAP_WRITE` 쓰기 매핑의 write-back**(unmap → copy → 읽기 왕복·부분 매핑·매핑 밖/읽기 매핑의 `data` 거부), **`MAP_READ`/`MAP_WRITE` usage 조합**, **파이프라인 없는 간접 드로우/디스패치의 op별 메시지**, **`present: false` 내부 제출은 커맨드 버퍼가 있어도 드로어블·프레임 핸들을 유지**, **진입점 해석(생략 시 그 스테이지의 유일한 것·후보 둘 이상이면 거부·스테이지 불일치 거부)**, **limits 명세 적합성(전 항목 존재·명세 기본값 이상·정렬은 256 이하)**, **빈 배치의 present**(틱의 마무리 — 드로어블이 없으면 무동작), **한 프레임의 여러 제출이 드로어블 뷰를 공유**, **`clearBuffer`(구간·size 생략·COPY_DST/4의 배수/범위 검증)**, **`copyBufferToBuffer`(size 생략 = 남은 전부·범위/음수 거부·0바이트 no-op)**, **디버그 마커**(패스 안팎 스코프·짝 없는 pop·열린 채 끝난 그룹을 프로세스를 죽이지 않고 오류로), **셰이더 진단**(파싱 실패해도 모듈은 생성·줄 번호가 숫자로·깨진 모듈로 만든 파이프라인이 원인을 다시 알리는지·MSL 모듈은 비어 있고 유효), **마커만 있는 배치**, **명세 `GPUAdapterInfo`**(모르는 자리는 빈 문자열) |
| 블록 압축 포맷 | `WGPUCompressedFormatTests` (GPU 불필요) + `CompressedTextureTests` | 블록 크기를 이름에서 읽는지(ASTC 전수), 블록당 바이트 8/16, **올림으로 세는 행 계산**, 손으로 인코딩한 BC1·ASTC 블록을 올려 **픽셀 단언**, 렌더 타깃/블록 경계 거부, `adapter.features`가 실제 기기 능력과 일치 |
| 외부 이미지 | `ExternalImageTests` | PNG 디코딩(채널 순서·상하 방향·flipY·premultiply·resize), 깨진 데이터 거부, `copyExternalImageToTexture`(전체·부분·copySize 생략), **복사 시점 `flipY`**(디코딩 시점과 다른 층 — 둘 다 켜면 제자리, 부분 복사에서는 영역 안에서만), 4바이트 아닌 포맷과 압축 텍스처 거부, `destroy` 후 참조, **알파 상태 변환**(비트맵 premul/straight × destination `premultipliedAlpha` 네 조합의 텍셀 값), `colorSpace: 'display-p3'` 거부 |
| 공유 텍스처 캐시 | `SharedTextureCacheTests` | 재요청은 같은 `MTLTexture`·make 1회, **동시 요청 합치기**(두 번째가 첫 make를 기다림), 실패는 모든 대기자에게 같은 오류·항목 없음·다음 요청이 재시도, **마지막 소유자와 함께 사라지는 항목**, 키 충돌 경고(라벨만 다르면 경고 없음 · 첫 내용 유지), 장치가 다르면 별개(장치가 둘 이상일 때만) |
| 공유 텍스처 | `SharedTextureTests` | 컨텍스트 둘(= 뷰 둘)이 **디코드 1번·텍스처 1개**를 나눠 쓰고 둘 다 그린다, **한쪽 reset 뒤에도 다른 쪽이 샘플링**, 모두 놓으면 항목이 사라짐, 남은 뷰가 항목을 지킴, **쓰기 6가지 거부**(writeTexture · 복사 대상 둘 · 색 어태치먼트 · write-only 스토리지 · 포맷 바꾸는 뷰)와 read-only 스토리지 허용 · 거부 뒤에도 픽셀 그대로, 리사이즈(정확한 크기 · 비율 · 축소 후 방향), **premultiplied 텍셀**, 없는 애셋·깨진 바이트·장치 한계 초과(**요청 축을 파생 전에 검사** — `Int`를 넘을 한 축 리사이즈 · Swift 호출자의 0·음수·초과 축), 캐시 히트에도 provider 범위 적용 |
| 애셋 제공자 | `AssetProviderTests` | 이름 등록·해제·파일보다 우선, 절대 경로·file URL, 없는 파일은 backend 오류, 허용 디렉토리 안/밖·상위로 오르는 경로·접두사만 같은 형제 디렉토리 차단, 번들 이름·하위 디렉토리, 번들 이름의 상위 경로·빈 이름 거부, 기본 제공자의 https 거부와 교체 제공자의 허용/차단, 오류 종류가 JS 페이로드까지 유지, 이름 없는 요청은 제공자 전에 거부 |
| 스테이징 풀 | `StagingPoolTests` | 크기 클래스 반올림, 같은 인스턴스 재사용, 최적합 선택, 총량 상한, 프레임 반복 시 풀 크기 불변 |
| 하네스 자신 | `RenderHarnessTests` | **동치성 단언이 다름을 실제로 잡는지**(§4-2), 동기 리드백의 실패 보고 |
| Metal 매핑 | `MetalMappingTests` | 스텐실 연산·비교 함수 **전수**(CaseIterable), 네 연산이 제 슬롯에 들어가는지, 마스크, **모든 텍스처 포맷의 Metal 대응**(케이스를 늘리고 매핑을 빠뜨리면 걸린다)·**역방향도 전수**(캔버스에 쓰이는 몇 개만 있던 자리)·접히는 깊이 포맷의 이름 선택·팩된 32비트 픽셀 크기. GPU 불필요 |
| 스텐실 | `StencilTests` | 마스킹(안/밖) + **같은 영역의 시저와 프레임 전체 비교**, `setStencilReference`가 쓰기와 비교 양쪽에, read/writeMask, `depthFailOp`(섀도 볼륨 경로), `stencil8` 단독 포맷 회귀, **스텐실 성분 없는 포맷 + 비기본 상태 거부**, **`depthReadOnly`/`stencilReadOnly` 강제**(읽기만 하는 파이프라인은 통과), **음수 참조값이 프로세스를 죽이지 않는지** |
| 간접 드로우 | `IndirectDrawTests` (미지원 기기 skip) | **직접 호출과 프레임 전체 동치성**(인자 칸 순서), `firstVertex`, 인덱스 바인딩 오프셋 + `firstIndex` 이중 적용 회귀, 간접 디스패치, **컴퓨트가 인자를 쓰는 GPU-driven 경로** |
| 오류 스코프 | `ErrorScopeTests` | 가로채기(전역으로 안 샘), 필터 매칭, 중첩에서 안쪽 우선 + 안 맞으면 바깥으로, **배치를 넘는 수명**, 처음 잡힌 하나만, **짝 없는 pop은 오류 대신 reject 상태**(인덱스도 안 민다), **필터를 못 읽어도 스택 깊이 유지**, reset, **두 겹(validation+internal)이 파이프라인의 두 실패를 모두 가져가는지** — 비동기 생성이 기대는 계약 |
| 렌더 번들 | `RenderBundleTests` | **직접 인코딩과 프레임 전체 동치성**, 재사용(두 프레임 연속), 실행 순서, **상태 격리 양방향**(파이프라인·바인드 그룹·정점 버퍼·인덱스 버퍼 네 가지 다), **실행 중 오류가 나도 격리가 성립하는지**, 포맷·어태치먼트 수 불일치, **후행 `null` 무시**, **어태치먼트 최소 하나**, **깊이 전용 MSAA 패스의 `sampleCount`**, **`depthReadOnly` 패스에는 readOnly 번들만**, 번들에 금지된 명령, **하나만 비호환이어도 앞의 호환 번들까지 미실행**, **디버그 마커는 담을 수 있다**(명세가 `GPUDebugCommandsMixin`을 포함한다 — 빠뜨리면 마커 하나로 번들 전체가 거부된다) |
| 쿼리셋 | `QuerySetTests` | occlusion은 **값 단언**(전체 통과 = 64×64, 완전히 잘린 드로우 = 정확히 0), 구간 resolve, 타임스탬프는 **구조만**(길이·단조·초기값 아님, 절대 시간 임계 금지), 기기 지원과 `adapter.features` 일치, 중첩·범위·usage·256 정렬 계약, **개수 상한(4096)**, **`timestampWrites` 인덱스 최소 하나·중복 금지**, **occlusion 미종료·인덱스 재사용 거부** |

새 기능을 넣으면 위 표에 행을 추가하고 같은 컨벤션으로 테스트를 쓴다.

## 6-1. 회귀 스크립트 (직접 돌린다)

작업을 마치기 전에 `.claude/hooks/regression.sh`를 직접 돌린다. 변경이 없으면 건너뛴다.
(예전에는 Stop 훅으로 자동 실행했으나, 에이전트 여럿이 동시에 일할 때 턴이 끝날 때마다
`swift test`가 겹쳐 뺐다.)

| 검사 | 왜 |
|---|---|
| `npm run typecheck` | JSDoc 누락은 여기서만 걸린다 |
| `webgpu.d.ts` 드리프트 | 공개 선언은 **JSDoc에서 뽑는 산출물**이다 — 실제로 반복된 드리프트 |
| 데모 사본 드리프트 | `Demo/src/webgpu.js`가 원본과 다르면 데모만 옛 동작을 한다 |
| `npm test` · `swift test` | — |

데모 앱 빌드·시뮬레이터 실행은 **일부러 뺐다** (몇 분). 브리지나 씬을 고쳤으면 §8을 직접 돌린다.
`LYNXWEBGPU_SKIP_REGRESSION=1`로 끌 수 있다.

## 7. 외부 WGSL 코퍼스 리포트

직접 쓴 테스트만으로는 "우리가 생각한 문법"만 검증하게 된다. 실제 세상의 셰이더가 얼마나 그대로
통과하는지 재려면 **남의 코퍼스**가 필요하다.

```zsh
git clone --depth 1 https://github.com/webgpu/webgpu-samples.git /tmp/webgpu-samples
LYNXWEBGPU_WGSL_CORPUS=/tmp/webgpu-samples/sample swift test --filter SampleCorpus
```

디렉토리의 모든 `.wgsl`을 진입점별로 번역하고 **실제 Metal 컴파일러에 통과시킨 뒤**,
통과율과 실패 원인을 한 화면에 출력한다. 리포트가 목적이므로 실패해도 테스트를 깨지 않는다.

```
│ 파일 69개 → 완성 모듈 67개
│ 통과: 61/67  (91%)  — 그대로 60 + 조립 1
├─ 같은 폴더 조각을 붙여 통과 1건 ──────────
│ ✓ cornell/rasterizer.wgsl (+common.wgsl)
├─ 분모에서 뺀 것 ───────────────────────────────
│ 조각 파일(진입점 없음) 1개: cornell/common.wgsl
│ 템플릿(호스트 치환 전) 1개: cornell/tonemapper.wgsl {OUTPUT_FORMAT}
│ constants를 줘야 하는 것 4개: …
├─ 실패 2건 ───────────────────────────────
│ ✗ skinnedMesh/gltf.wgsl
│     translate[vertexMain]: could not find type 'VertexInput' of entry point parameter 'input' …
│ ✗ wireframe/wireframeBufferView.wgsl
│     parse: WGSL parse failed (line 31)
```

**분모는 "완성된 모듈"이다.** 코퍼스의 `.wgsl`이 모두 그대로 컴파일되는 것은 아니다 —
`rasterizerWGSL + common.wgsl`처럼 이어 붙여 쓰거나(`조립`), `{OUTPUT_FORMAT}`처럼 호스트가
치환해 쓰는 템플릿이 섞여 있다. 그것들을 실패로 세면 **"우리가 못 한 것"과 "애초에 완성본이
아닌 것"이 섞여** 수치가 호환성을 말하지 않게 된다. 그래서 하네스가

- 자리표시자(`{대문자}`)가 든 파일은 **템플릿**으로 빼고,
- 실패한 파일은 **같은 폴더의 조각 파일**(진입점이 없는 `.wgsl`)을 하나씩 붙여 다시 해 본다
  — 실제 앱이 하는 조립과 같다.

분모에서 뺀 것은 **전부 이름까지 찍는다**. 숫자를 좋게 만들려고 조용히 뺄 수 없게 하기 위해서다.

남은 실패 2건 중 `skinnedMesh/gltf.wgsl`은 호스트가 glTF 접근자를 보고 `VertexInput` 구조체를
**런타임에 만들어 붙이는** 셰이더다 — 파일만으로는 완성될 수 없다.
`wireframe/wireframeBufferView.wgsl`은 파서의 빈틈이다 (코퍼스에 나중에 들어온 샘플).

> **트랜스파일러를 고쳤으면 이 수치를 반드시 다시 잰다.** 로컬 테스트는 통과하는데 코퍼스가
> 내려간 변경이 실제로 있었다 — 안전 변환(`docs/WGSL.md` §3-2)을 넣을 때도 벡터 인덱싱과
> 벡터 변환에서 4건이 깨졌다가 되돌렸다. **고치기 전 수치를 먼저 재 두는 것**이 요령이다.

번역 결과를 눈으로 보려면 덤프를 켠다:

```zsh
LYNXWEBGPU_WGSL_CORPUS=… LYNXWEBGPU_WGSL_DUMP=/tmp/msl swift test --filter SampleCorpus
```

**트랜스파일러를 크게 고친 뒤에는 이 수치를 다시 재고, 떨어졌으면 원인을 찾는다.**
로컬 테스트는 통과하는데 코퍼스 통과율이 내려가는 변경이 실제로 있었다
(WGSL의 AbstractInt 리터럴 규칙 — `docs/WGSL.md` §4).

## 8. 데모 호스트 앱

눈으로 확인해야 할 때는 Tuist로 만든 데모 앱을 쓴다 (`iOS/Projects/WebGPUDemo`).
앱을 켜면 **씬 목록**이 뜨고, 각 행이 오프스크린 하네스가 자동 검증하는 기능과 1:1로 대응한다:

| 씬 | 밟는 경로 |
|---|---|
| `triangle` | 정점 버퍼 + 유니폼 + 매 프레임 writeBuffer |
| `cube` | 인덱스 드로우 + 깊이 테스트 + 백페이스 컬링 + MVP |
| `particles` | 컴퓨트 + 스토리지 버퍼 + 인스턴싱 + 가산 블렌딩 |
| `texture` | createTexture + writeTexture + repeat 샘플러 + textureSample |
| `dynamic` | CPU 플라스마를 **매 프레임 writeTexture**로 — 큐 순서 업로드 + 스테이징 풀 + 업로드 처리량. HUD의 live 객체 수(`device.liveObjectCount` — 120프레임마다 `onSubmittedWorkDone()` 뒤에 읽는다)가 일정해야 정상 |
| `blending` | 미리 곱해진 알파 합성 + discard + 유니폼 구조체 배열 |
| `stencil` | **스텐실 마스크** — `stencil8` 단독 포맷(깊이 없음)에 같은 풀스크린 삼각형을 3번 그린다. 갈리는 이유가 스텐실뿐이라, 안 먹으면 화면이 한 색으로 덮인다. 마킹 패스는 `writeMask: 0`, 채우기 두 번은 `equal`/`not-equal`. 버튼이 `setStencilReference`로 마스크를 뒤집는다 |
| `gpudriven` | **간접 드로우/디스패치** — 컴퓨트가 이번 프레임의 개수를 정해 인자 버퍼에 쓰고, `dispatchWorkgroupsIndirect` + `drawIndexedIndirect`가 그 버퍼를 읽는다. HUD는 인자 버퍼를 되짚어 GPU가 정한 수를 띄운다. 직접 모드는 개수를 모르니 늘 최대치를 그린다 |
| `bundle` | **렌더 번들** — 드로우 120개를 한 번만 기록해 매 프레임 되돌린다. HUD의 커맨드 수는 스트림에 싣는 명령을 기록한 자리에서 센 값이다 (직접 128개 → 번들 6개) |
| `query` | **occlusion 쿼리 · 타임스탬프 · 오류 스코프** — 막대가 원을 가릴수록 살아남은 샘플 수가 줄고 완전히 가려지면 0이 된다. 타임스탬프는 `adapter.features.has('timestamp-query')`인 기기에서만 (시뮬레이터는 미지원으로 표시). 버튼 둘이 같은 잘못된 호출을 스코프 **안/밖**에서 실행해, 노란 줄과 빨간 줄로 갈리는 것을 보여 준다 |
| `readback` | 컴퓨트 결과를 `mapAsync`로 CPU가 읽어 화면에 표시 |
| `constants` | 같은 셰이더 모듈 + 다른 `override` 값 → 파이프라인 3개 |
| `msl` | `language: 'msl'` 직접 주입 + 명시적 파이프라인 레이아웃 |
| `interactive` | 홀로그래픽 카드 — Lynx 표준 터치 → 3D 자세 → 포일/정반사/반짝임. **위아래로 겹친 Lynx 컴포넌트의 입력 라우팅**도 함께 확인 |
| `wgsl` | `arrayLength()`로 센 칸 수 + 외부 텍스처(왼쪽만 가장자리 클램프) + 타입 없는 상수식. 셰이더가 센 길이를 CPU가 리드백으로 되짚어 HUD에 ✓/✗로 띄운다 |
| `bench` | **브리지 비용 측정** — 같은 커맨드의 `data`만 base64 문자열/`ArrayBuffer`로 바꿔 인코딩·제출 비용을 잰다. 네이티브가 두 표현을 다 받으므로 그 아래(스테이징·blit)는 완전히 같다. 캔버스를 쓰지 않는다 |
| `arraybuffer` | **Lynx 값 변환기 스모크** — 바이트열이 `ArrayBuffer`로 **양방향** 오가는지 본다. 올릴 때는 커맨드의 중첩 위치(`commands[i].data`), 내릴 때는 `mapAsync`. 페이로드 타입까지 단언한다. 화면이 초록이면 통과, 빨강이면 실패 |
| `hdr` | **HDR 게인맵 재구성** — `loadAsset`으로 받은 애셋을 컴퓨트로 `rgba16float`에 되살리고, 좌우로 갈라 8비트 원본과 같은 조건으로 비교한다. 드래그로 경계 이동. 버튼 셋: 노출 ±, **클리핑**(원본 선형값이 1.0을 넘는 픽셀만 표시 — 오른쪽에만 떠야 정상), **EDR**(캔버스를 `rgba16float` + `toneMapping: extended`로 재configure). **EDR은 실기기에서만 확인된다** |
| `scrollpass` | **스크롤 통과** — `<scroll-view>` 리스트 **위에** 캔버스 밴드가 형제로 겹친다. 밴드를 세로로 드래그: `passthrough-touches` ON이면 리스트가 스크롤되고 캔버스는 `touchcancel`을 받는다, OFF면 웹 기본처럼 스크롤이 막히고 `touchmove`가 계속 온다. HUD의 스크롤 오프셋·터치 로그로 판정한다. **터치 주입 수단이 없어 손으로 만져야 한다** |
| `fog` | **김 서린 유리** — 알록달록한 자판기 선반 위에 김·이슬·흘러내림이 낀다. **전부 WebGPU 명세 안**이라 Dawn에서도 그대로 돈다: 캔버스는 자기 뒤를 읽을 수 없으므로 선반을 **씬이 직접 텍스처에 그리고**(SDF + 글자 아틀라스 `fog-labels.png`, `Tools/make-fog-labels.py`가 만든다) 그것을 흐려 김을 합성한다. 진입하면 맑은 유리에서 5초쯤에 걸쳐 서리고, 스와이프로 닦으면 그 자리에 선명한 선반이 보이며, 일정 시간(4초 유지 + 7초 회복) 뒤 얼룩덜룩 다시 서린다. 물방울은 열마다 주기적으로 맺혀 커진 뒤 흘러내려 화면 밖으로 나가고 자국이 잠시 남는다 (닦으면 김과 함께 사라진다). 터치는 표준 Lynx 이벤트 + JS 히트테스트다 — **김 위를 누르면 닦이고, 닦인 곳을 탭하면 병이 눌린다** (같은 닦기 필드로 판정). `r32float` 필드는 명시적 레이아웃의 `unfilterable-float`로 묶는다 (auto 레이아웃이면 Dawn이 거부). HUD의 `last input`이 어느 쪽이 받았는지, `clear glass %`가 맑은 비율을 말한다. AXe로 검증한다: `axe swipe`로 띠를 닦고 `axe tap`을 띠 안/밖에 넣어 `fog-input` 라벨을 읽는다 (`ios-platform-accessibility-id`: `fog-clock` · `fog-input` · `fog-state` · `fog-button-fog/wipe`; 병은 GPU가 그리므로 좌표로 탭한다). `-altMode 1`은 미리 닦인 획을 오래(40초) 유지해 스크린샷용이다 |
| `threelab` | **three.js 고난도 조합 10종** — three가 던질 수 있는 가장 무거운 것들을 한 화면에: TSL 절차적 머티리얼(노이즈→색·정점 변형) · **그림자 맵**(`textureSampleCompare`, 한 줄을 훑어 명암 차로 단언) · **GPU 컴퓨트 → 스토리지 버퍼**(TSL `Fn`이 만든 컴퓨트가 값을 채우고 되읽어 확인) · 컴퓨트 결과를 인스턴스가 읽는 되먹임 · 인스턴싱 4096개 · **bloom 포스트프로세싱**. 합성 화면은 절차적 토러스 노트 + 그림자 + 입자 4096개가 60fps로 돈다. **`copyExternalImageToTexture`의 `flipY` 누락과 프레임 경계 버그를 찾아낸 화면**이다 — present가 `submit()`마다 일어나 한 프레임의 여러 패스가 드로어블을 공유하지 못하던 것 (`docs/WEBGPU-API.md` §8) |
| `contracts` | **계약 점검 10종** — 검토에서 지적된 자리들을 실기에서 확인한다. `copyBufferToBuffer`의 기본값·범위·0바이트, **정수 vec3 유니폼 배치를 셰이더가 읽은 값으로**(`packed_int3`/`packed_uint3`), 번들의 인덱스 버퍼 격리 양방향, occlusion 쿼리 차단(shim 미노출 + 네이티브 거부 두 겹), **드로어블 포맷 역방향 매핑**(일부러 어긋난 번들의 거부 메시지가 패스의 실제 포맷 이름을 실어 준다 — 네이티브 안에만 있는 표를 밖에서 보는 유일한 통로다), **디바이스 둘의 핸들이 겹치지 않는지** |
| `images` | **이미지 경로 체크리스트 13종** — ASTC 4x4·6x5와 BC1 블록을 손으로 인코딩해 올리고 **되읽은 픽셀 색으로** 확인한다. 블록 경계·렌더 타깃 거부, `createImageBitmap`의 색·방향·`flipY`·부분 복사까지. 기기가 못 하는 압축 계열은 실패가 아니라 `–`로 표시한다 (시뮬레이터에는 BC가 없다) |
| `spec` | **명세 표면 체크리스트 14종** — 이번에 채운 기능(디버그 마커·`getCompilationInfo`·`adapter.info`·부분 매핑·`clearBuffer`·비동기 파이프라인·`uncapturederror`·core 포맷·`unconfigure`)을 **진짜 GPU와 진짜 브리지**를 지나 값으로 확인한다. 단위 테스트가 목으로 맞춘 계약이 실기에서도 맞는지 보는 자리다 |
| `three` | **three.js WebGPURenderer 기능 체크리스트 16종** — 렌더러가 자기 부트스트랩(navigator.gpu → adapter.features → requiredFeatures → device.lost → rAF 루프)을 그대로 밟은 뒤, 렌더 타깃에 그려 `readRenderTargetPixelsAsync`로 **픽셀 값을 단언**한다: shim 직접 프로브 2종(버퍼/텍스처 왕복 — three 실패 시 층 가르기용) → 클리어색 → 단색 쿼드(노드 셰이더→WGSL) → DataTexture 샘플링 → **압축 텍스처**(`CompressedTexture` + ASTC — three가 스스로 `_copyCompressedBufferToTexture`로 가서 블록 단위 `bytesPerRow`를 계산한다) → **외부 이미지**(`createImageBitmap` → three가 스스로 `queue.copyExternalImageToTexture`를 부른다) → Standard+Directional 조명. HUD에 ✓/✗와 실제 (r,g,b), 스트림 통계(P/I 배치·오류 수)가 뜨고, **ASTC 압축 데이터를 입은 큐브**가 네이티브로 디코딩한 PNG 배경 앞에서 회전한다 — 새 경로가 화면을 실제로 만드는지 보는 자리다. **기록 시점 스냅샷 버그를 잡아낸 화면**이고 (copySize가 flush 전에 reset되어 폭 0 복사가 나가던 것), **복사 시점 `flipY` 누락도 여기서 드러났다** (three의 `Texture.flipY` 기본값이 true라 이미지가 조용히 뒤집혀 있었다) |

| `overlay` | **투명 오버레이** — 화면 전체 캔버스를 `alphaMode: 'premultiplied'`로 Lynx 타일 **위에** 얹는다. 매 프레임 투명 검정으로 지우고 빛 덩어리와 반투명 띠만 그린다. 타일이 그 사이로 비쳐 보이면 정상이다. 버튼이 같은 캔버스를 `opaque`로 재configure한다. 그때 덩어리 주변이 검게 되는 것은 명세대로다(알파 무시). 두 방향 전환이 다 맞아야 한다. Android에서 합성을 정하는 뷰 쪽 연결(`WebGPUCanvasCompositing`)을 보는 자리다. `-altMode 1`(Android `--ez altMode true`)은 `opaque`로 시작한다. **iOS에서는 아직 띄워 보지 않았다** |

`interactive` · `hdr` · `scrollpass` · `fog`는 **모달 전체 화면**으로 올라온다 (닫기 버튼은 화면 왼쪽 위).
밀어서 뒤로 가기 제스처가 캔버스를 끄는 드래그를 가로채기 때문이다 — `DemoScene.coversFullScreen`.

목록 ↔ 씬을 오갈 때마다 LynxView와 WebGPU 런타임이 새로 만들어지고 해제되므로,
**생성/해제 경로까지 함께 확인된다.**

```zsh
mise exec -- tuist generate --path iOS --no-open
arch -arm64 xcodebuild -workspace iOS/LynxWebGPUDemo.xcworkspace -scheme WebGPUDemo \
  -configuration Debug -sdk iphonesimulator \
  -destination 'platform=iOS Simulator,name=iPhone 17,OS=26.2' -derivedDataPath .derivedData-cli build

xcrun simctl install <device> .derivedData-cli/Build/Products/Debug-iphonesimulator/WebGPUDemo.app
xcrun simctl launch <device> org.lynxwebgpu.demo                # 씬 목록
xcrun simctl launch <device> org.lynxwebgpu.demo -demo cube      # 목록을 건너뛰고 바로 진입

# 시뮬레이터에는 터치를 주입할 방법이 없다. 손으로 눌러야 보이는 상태는 런치 인자로 고정한다:
xcrun simctl launch <device> org.lynxwebgpu.demo -demo interactive -cardTilt 0.42
# -altMode 1 은 토글이 있는 씬(stencil·gpudriven·bundle)을 **기본이 아닌 쪽**으로 시작시킨다.
xcrun simctl launch <device> org.lynxwebgpu.demo -demo bundle -altMode 1
# fog 씬에서는 미리 닦인 획을 오래 유지한다 — 손가락 없이 닦인 상태를 찍을 때.
xcrun simctl launch <device> org.lynxwebgpu.demo -demo fog -altMode 1
# 터치가 정말 필요한 씬은 AXe로 넣는다 (`axe swipe` · `axe tap` · `axe describe-ui`, fog 씬 행 참고).
xcrun simctl io <device> screenshot .tmp/demo-cube.png
```

번들 소스(JS/TSX)는 `Demo`이며, 고친 뒤에는 번들을 다시 만들어 넣는다:

```zsh
cd Demo && mise exec -- npm run sync   # build + iOS/Projects/WebGPUDemo/Resources/ 로 복사
```
