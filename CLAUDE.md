# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Lynx-WebGPU — [Lynx](https://lynxjs.org) 렌더 엔진 위에서, Lynx 번들의 JS가 **WebGPU 모양으로 GPU에 접근**하게 해 주는 SPM 라이브러리.
[W3C WebGPU 명세](https://www.w3.org/TR/webgpu/)의 객체 모델과 [WGSL](https://www.w3.org/TR/WGSL/)을 Metal로 옮긴다.
Swift 6.2 / iOS 17.0+ / macOS 14.0+. **이 패키지는 외부 의존성이 0이다** — Lynx SDK의 버전·배포처는
앱이 정한다 (`docs/LYNX-INTEGRATION.md` §1). 데모 앱은 [xenonClient/Lynx-XCFramework](https://github.com/xenonClient/Lynx-XCFramework)를 직접 물고 있다.

**Android 구현이 `Android/`에 따로 있다** — 같은 JS 번들, 같은 커맨드 스트림 계약을 Kotlin으로 받는다.
GPU 백엔드는 Dawn(`androidx.webgpu`) 하나다. iOS와 갈라진 자리와 그 이유는 `docs/ANDROID.md`.

설계: `docs/ARCHITECTURE.md` · 지원 API: `docs/WEBGPU-API.md` · WGSL 서브셋: `docs/WGSL.md` ·
Lynx 연동: `docs/LYNX-INTEGRATION.md` · 커맨드 스트림 명세: `docs/COMMAND-STREAM.md` ·
번들(JS) 작성: `docs/JS-AUTHORING.md` ·
테스트: `docs/TESTING.md` · 로드맵: `docs/ROADMAP.md` · Android: `docs/ANDROID.md`

## Build & Test

```zsh
# macOS 개발 루프 — Lynx 없이 엔진/트랜스파일러만 빌드·테스트 (가장 빠르다)
swift build
swift test                                   # 563개 테스트, ~25초 (셰이더 테스트가 Metal 컴파일러를 부른다)
swift test --filter LynxWebGPUShaderTests    # WGSL → MSL 트랜스파일러만
swift test --filter RenderPipelineTests      # GPU 오프스크린 렌더 검증
swift test --filter ConformanceTests         # 적합성 스위트(31검사) — 런타임 무관 계약

# 외부 백엔드 주입 검증 — Core의 public 표면을 바꿨으면 반드시 (회귀 스크립트에는 없다)
swift build --package-path iOS/Examples/ExternalRuntime
swift run --package-path iOS/Examples/ExternalRuntime external-runtime-check

# iOS 적합성 — **같은 31검사를 두 백엔드 모두** 시뮬레이터에서 돌린다 (docs/TESTING.md §2-1).
# `swift test`는 macOS라 드라이버·GPU 패밀리가 다르다. 실려 나가는 곳은 iOS이므로 여기서도 잰다.
# 데모와 **같은 워크스페이스**다 — 위의 tuist generate가 스킴 넷(WebGPUDemo·WebGPUCheck·DawnCheck·DawnDemo)을 다 만든다.
arch -arm64 xcodebuild -workspace iOS/LynxWebGPUDemo.xcworkspace -scheme WebGPUCheck \
  -destination 'platform=iOS Simulator,name=iPhone 17,OS=26.2' -derivedDataPath .derivedData-cli test  # Metal
arch -arm64 xcodebuild -workspace iOS/LynxWebGPUDemo.xcworkspace -scheme DawnCheck \
  -destination 'platform=iOS Simulator,name=iPhone 17,OS=26.2' -derivedDataPath .derivedData-cli test  # Dawn
xcrun simctl launch <device> org.lynxwebgpu.dawndemo -demo triangle   # DawnDemo 스킴 빌드 후 화면 확인

# JS 클라이언트(shim) — 런타임 의존성 0. TypeScript는 **검사·선언 생성 전용**이다 (빌드 산출물 없음)
cd JS && npm test            # node 내장 러너, 202개
cd JS && npm run typecheck   # JSDoc 기준 타입 검사 (tsc --noEmit)
cd JS && npm run types       # webgpu.d.ts 를 JSDoc에서 다시 생성

# iOS 컴파일 확인 — **엔진만**이다 (브리지는 여기 안 들어온다, 아래 참고)
# --scratch-path 필수: 기본 .build를 같이 쓰면 이후 macOS `swift test`가 깨진다.
swift build --scratch-path .build-ios --sdk "$(xcrun --sdk iphonesimulator --show-sdk-path)" \
  --triple arm64-apple-ios17.0-simulator
swift build --scratch-path .build-ios-device --sdk "$(xcrun --sdk iphoneos --show-sdk-path)" \
  --triple arm64-apple-ios17.0   # 실기기

# **Lynx 브리지 컴파일 확인은 데모 앱 빌드가 유일하다.**
# 브리지는 SPM 타깃이 아니라 데모의 Tuist 타깃이 컴파일한다 (거기서만 Lynx가 보인다) —
# 브리지를 고쳤으면 반드시 아래 xcodebuild까지 돌릴 것.

# 데모 호스트 앱 (Tuist) — 브리지 검증 + 눈으로 확인
mise exec -- tuist generate --path iOS --no-open
arch -arm64 xcodebuild -workspace iOS/LynxWebGPUDemo.xcworkspace -scheme WebGPUDemo \
  -configuration Debug -sdk iphonesimulator \
  -destination 'platform=iOS Simulator,name=iPhone 17,OS=26.2' -derivedDataPath .derivedData-cli build
xcrun simctl launch <device> org.lynxwebgpu.demo               # 씬 목록 화면
xcrun simctl launch <device> org.lynxwebgpu.demo -demo wgsl    # 바로 진입 (스크린샷 자동화용)
xcrun simctl launch <device> org.lynxwebgpu.demo -demo interactive -cardTilt 0.42  # 카드를 고정 각도로

# 데모 Lynx 번들 다시 만들기
cd Demo && mise exec -- npm run sync

# 외부 WGSL 코퍼스 호환성 리포트 (트랜스파일러를 크게 고친 뒤 반드시)
LYNXWEBGPU_WGSL_CORPUS=/path/to/webgpu-samples/sample swift test --filter SampleCorpus

# Android (docs/ANDROID.md §4) — 명령은 Android/ 에서 돌린다
cd Android && ./gradlew :LynxWebGPUCore:test                    # 계약 계층 262개 — 호스트 JVM, 에뮬레이터 불필요
cd Android && ./gradlew :LynxWebGPU:connectedDebugAndroidTest   # 실제 런타임 40개 (적합성 31검사 포함) — 에뮬레이터/기기 필요
adb logcat -d -s WebGPUConformance                              # 검사별 결과
cd Android && ./gradlew :app:assembleDebug && adb install -r app/build/outputs/apk/debug/app-debug.apk
adb shell am start -n org.lynxwebgpu.android.demo/.DemoActivity --es demo triangle   # 씬 바로 진입
adb exec-out screencap -p > .tmp/shot.png
```

## Architecture

의존성 그래프 (화살표 = "depends on"):

```
LynxWebGPUCore    ← (없음)                    WebGPU 열거형·디스크립터·**커맨드 디코딩**·오류·
                                              핸들 레지스트리 + **`WebGPURuntime` 프로토콜**.
                                              Metal을 import하지 않는다 (GPU 없이 테스트된다).
LynxWebGPUShader  ← Core                      WGSL 렉서/파서/리플렉션/MSL 방출기. 순수 Swift.
LynxWebGPU        ← Core, Shader              `WebGPURuntime`의 **기본 구현** — Metal 백엔드
                                              (리소스·파이프라인·인코더), 캔버스 표면, 해석기.
LynxWebGPUConformance ← Core                  런타임 무관 **적합성 스위트**(31검사). 테스트 타깃이
                                              아니라 **라이브러리**다 — 저장소 밖 백엔드가 같은
                                              계약을 지키는지 스스로 재려면 그래야 한다.
LynxWebGPUBridge  ← Core, Lynx                NativeModule(`NativeModules.WebGPU`) +
  (SPM 타깃 아님 — 소스)                        `<webgpu-canvas>` 엘리먼트. iOS 전용.
                                              **GPU 백엔드를 모른다** — 프로토콜만 본다.
```

핵심 원칙:
- **Core와 Shader는 Metal-free.** GPU 없이도 단위 테스트가 돌아야 한다. Metal 타입이 필요한 코드는 LynxWebGPU에만 둔다.
  (Core가 이름을 아는 유일한 그래픽 타입은 `CAMetalLayer`다 — `WebGPURuntime.attachCanvas`가 받는
  **불투명 핸들**이고, Dawn도 Apple 플랫폼에서 같은 레이어를 받는다. GPU 객체는 만들지 않는다.)
- **런타임(GPU 백엔드)은 앱이 주입한다.** 브리지는 `WebGPURuntime` 프로토콜만 보고,
  `LynxWebGPUHost(runtime:)`에 구현체가 들어온다 — Lynx SDK를 가져오지 않는 것과 같은 이유다.
  다른 백엔드(Dawn 등)를 붙일 때 **브리지도 JS 번들도 바뀌지 않는다** (`docs/extra/DAWN-BACKEND-REVIEW.md`).
- **커맨드 스트림의 디코딩·디스패치·검증·와이어 정책은 전부 Core에서 끝난다** (`WGPUDescriptors.swift` =
  명세 디스크립터, `WGPUCommands.swift` = op 인자, `WGPUCommand.swift` = op 이름 → 케이스 디스패치 표,
  `WGPUErrorScopeStack`/`WGPUBatchResult`/`WGPUDeferredErrorQueue` = 오류 스코프·응답 조립·지연 오류).
  디스패치(51케이스 exhaustive switch)와 명세 검증·프레임 수명·매핑 게이트·직렬화는
  **`WGPUBackendEngine`(Core) 한 곳**이 실행하고, 백엔드는 **`WGPUBackend` 동사 프로토콜**만
  구현한다 — op을 더하면 프로토콜 요구가 늘어 컴파일러가 모든 백엔드의 누락을 잡고,
  백엔드를 갈아끼울 때 다시 쓸 것이 "인코딩"으로만 좁혀진다 (Metal `WGPUMetalBackend`과
  Dawn `DawnBackend`가 같은 엔진 위에서 실제로 그렇게 돈다).
- **Lynx 심볼(`LynxModule`, `LynxUI` 등)은 LynxWebGPUBridge 안에서만** 참조하고 반드시 `#if canImport(Lynx)` 가드 안에 둔다.
  **이 패키지는 Lynx를 의존성으로 가져오지 않는다** — 버전·배포처를 앱이 정하게 하기 위해서다
  (`docs/LYNX-INTEGRATION.md` §1). 그래서 `iOS/Sources/LynxWebGPUBridge/`는 **SPM 타깃이 아니고**,
  Lynx가 보이는 앱 쪽 타깃(데모의 Tuist 타깃 · 앱 타깃 직접)에서 컴파일된다. `swift build`로는 가드가 꺼진 채 지나가므로 **브리지 수정은 데모 앱 빌드로 확인**할 것.
- **MSL 방출은 셰이더 모듈 생성 시점이 아니라 파이프라인 생성 시점에** 한다. `@group/@binding` → Metal 인덱스 배정이
  파이프라인 레이아웃에 달려 있기 때문이다 (Dawn이 셰이더를 레이아웃마다 다시 컴파일하는 것과 같은 이유).
- WebGPU 열거형의 raw value는 **명세 철자 그대로**다 (`"rgba8unorm"`, `"triangle-list"`). 바꾸면 JS 코드가 깨진다.

## Directory Structure

**루트에는 플랫폼 공용 자산만 둔다** (`JS/` · `Demo/` · `docs/` · `Examples/HelloTriangle.tsx`).
Swift로 쓴 것(엔진·브리지·테스트·데모 호스트 앱·Tuist 설정)은 전부 `iOS/` 아래다 — macOS 개발 루프용
코드도 여기 들어 있다. Kotlin으로 쓴 것은 전부 `Android/` 아래다. iOS 명령은 **저장소 루트에서**
(`swift build` · `tuist generate --path iOS`), Android 명령은 **`Android/`에서**(`./gradlew …`) 돌린다.

```
Package.swift            — **루트에 남는다.** SPM은 패키지 URL의 루트에서만 매니페스트를 읽으므로 소스와 함께
                          `iOS/`로 내릴 수 없다 (제약에 따른 타협이다). 타깃마다 `path:`로 `iOS/` 아래를 가리킨다.
iOS/Sources/
├── LynxWebGPUCore/     — WGPUEnums / WGPUDescriptors / WGPUCommands(op 인자) /
│                         WGPUCommand(op → 케이스 디스패치 표) / WGPUValueReader
│                         WGPUHandle / WGPUError / WGPUAssetProvider
│                         WGPUErrorScopeStack · WGPUBatchResult · WGPUDeferredErrorQueue(와이어 정책)
│                         WebGPURuntime(런타임 프로토콜 — 앱이 구현체를 넣는다. processEvents 펌프 포함)
│                         WGPUBackend(백엔드 동사 프로토콜) · WGPUBackendEngine(오케스트레이션 —
│                         디스패치·검증·오류 스코프·프레임 수명·매핑 게이트·직렬화 락) ·
│                         WGPUEngineObjects(핸들 메타데이터 래퍼) · WGPUImageDecoder(ImageIO)
│                         WGPUFrameCoordinator(present 시점·in-flight 회계 — 백엔드 무관)
│                         WGPUFrameTickGate(JS 역압) · WGPUCanvasResizeGate(리사이즈를 프레임 경계까지 보류)
│                         WGPUFrameQueueGate(JS가 GPU 스레드보다 앞서 가는 프레임 수 — 한 프레임)
│                         WGPUSharedTexture(공유 텍스처 요청·리사이즈 규칙·브리지 진입점)
├── LynxWebGPUShader/   — WGSLLexer → WGSLParser → WGSLReflection → MSLEmitter
│                         WGSLLayout(vec3 배치 보정) · WGSLBindings(Metal 인덱스 배정)
│                         MSLPrelude(타입 추론을 C++ 템플릿에 위임하는 셰이더 프렐류드)
├── LynxWebGPU/         — WGPUMetalMapping / WGPUResources / WGPUPipeline / WGPUSurface
│                         WGPUMetalBackend(= WGPUBackend의 Metal 구현 — 인코딩 동사만)
│                         LynxWebGPUContext(= 엔진 + Metal 백엔드 조합 — WebGPURuntime 기본 구현)
│                         WGPUSharedTextureCache(프로세스 전역 · (장치, 키)마다 하나 · 약한 참조) ·
│                         WGPUSharedTextureUpload(썸네일 디코드 → 공유 버퍼 → 전용 큐 blit)
├── LynxWebGPUConformance/ — WebGPUConformance(스위트 입구) · ConformanceHarness ·
│                         Checks(렌더·동치성·오류 19) · LifecycleChecks(경계 계약 10)
│                         **커맨드 스트림과 `WebGPURuntime`만 쓴다** — 백엔드 내부를 보는
│                         검사는 여기 들어올 수 없다 (다른 런타임에서 안 돈다)
├── LynxWebGPUBridge/   — LynxWebGPUHost / WebGPUNativeModule / WebGPUCanvasUI / WebGPUFrameTicker
└── (다른 백엔드)        — 이 저장소 밖. `WGPUBackend` 동사를 구현해 `WGPUBackendEngine`에
                          얹으면 오케스트레이션 없이 런타임이 된다 (iOS/Projects/DawnCheck가 실물)
iOS/Tests/
├── LynxWebGPUCoreTests/    — 디스크립터·커맨드 디코딩, 핸들 레지스트리, 와이어 정책, 프레임 회계
├── LynxWebGPUShaderTests/  — 트랜스파일 + **실제 Metal 컴파일러 통과 검증**(MetalCompilerHarness)
└── LynxWebGPUTests/        — 오프스크린 GPU 렌더 검증(RenderHarness) + 커맨드 해석기 계약
JS/                     — webgpu.js(클라이언트 shim) / webgpu.d.ts(**JSDoc에서 생성**) / elements.d.ts
                          lynx-env.d.ts(호스트 전역·네이티브 모듈 선언) · tsconfig.json(검사·선언 생성 전용)
                          tests/(node:test — 코덱·캔버스 크기·수명)
Examples/HelloTriangle.tsx  — ReactLynx 최소 예제
iOS/Examples/ExternalRuntime/   — 외부 백엔드 주입 검증 픽스처 (Core+Conformance만 링크하는 중첩 SPM)
Demo/                   — 데모 번들 rspeedy 소스. **플랫폼 공용**이라 루트에 둔다 — 같은 번들을 모든
                          호스트 앱이 그대로 싣는다. `npm run sync`가 iOS 데모의 Resources/로 복사한다.
iOS/Projects/WebGPUDemo/    — Tuist 데모 호스트 앱 (Sources/) + 번들 사본 (Resources/ — `Demo/`의 빌드 산출물)
                          Tools/ — 빌드 시점 애셋 변환 (HDR HEIC → GPU가 바로 먹는 바이너리)
                          Tests/ — **Metal 런타임의 iOS 적합성·하드닝** (스킴 WebGPUCheck).
                          DawnCheck와 같은 스위트를 같은 목적지에서 돌린다 — 기본 백엔드가
                          실험 백엔드보다 검증이 얇아지지 않게.
iOS/Projects/DawnCheck/     — 진짜 Dawn 위의 백엔드 (`iOS/` 워크스페이스의 별도 프로젝트, 시뮬레이터
                          전용). DawnBackend가 `WGPUBackend`를 구현하고 공유 엔진에 얹힌다.
                          스킴 둘: DawnCheck(오프스크린 적합성 31검사) ·
                          DawnDemo(화면 실증 앱 — 데모 씬·브리지·JS 무변경, 런타임만 Dawn)
iOS/Tuist.swift · iOS/Workspace.swift — 데모 앱 전용. 라이브러리 자체는 SPM만으로 완결된다
Android/                — Gradle 프로젝트 (모듈 넷 — docs/ANDROID.md §1). iOS의 같은 이름 타깃과 대응한다
├── LynxWebGPUCore/     — 계약: 디코딩 · 와이어 정책 · WGPUBackend(동사) · WGPUBackendEngine.
│                         **순수 Kotlin/JVM** — android·androidx를 import하지 않는다 (호스트 JVM 테스트)
├── LynxWebGPUConformance/ — 적합성 스위트(31검사). iOS 것과 이름·순서·보내는 명령이 같다
├── LynxWebGPU/         — dawn/(Dawn 백엔드 — androidx.webgpu) · bridge/(모듈·캔버스·티커) ·
│                         LynxWebGPUContext(엔진 + Dawn) · LynxWebGPUHost. Lynx는 compileOnly
└── app/                — 데모 호스트 앱. 번들은 iOS/Projects/WebGPUDemo/Resources를 assets로 **읽는다**
docs/                   — ARCHITECTURE / WEBGPU-API / WGSL / LYNX-INTEGRATION / JS-AUTHORING / TESTING / ANDROID
.claude/skills/         — webgpu-command / wgsl-feature / gpu-smoke
```

## Release

버전은 semver 태그로만 매긴다 (`0.1.0` — `v` 접두사 없이).

```zsh
git tag -a 0.2.0 -m "0.2.0 — 요약"
```

태그를 만들면 **PostToolUse 훅이 README와 `docs/LYNX-INTEGRATION.md`·`docs/ANDROID.md`의 버전 표기를
최신 태그로 맞춘다** (`.claude/hooks/sync-readme-version.sh`). SPM `from:`은 정식 태그만,
Android Maven 좌표는 rc를 포함한 최신 태그를 따른다. 손으로 돌려도 되고, 멱등이다.
훅은 `.claude/settings.json`에 `if: "Bash(git tag *)"` 필터로 걸려 있어 태그 명령에만 붙는다.

태그를 문서 갱신 커밋 **뒤에** 옮기는 것을 잊지 말 것 (`git tag -f <버전> HEAD`).

**태그를 push하면 Android가 Maven Central에 올라간다** (`.github/workflows/android-publish.yml` →
`social.xenon.oss.lynx-webgpu.android:{lynx-webgpu,core,conformance}:<태그>`). 업로드는 VALIDATED에서
멈추고, Central Portal에서 사람이 Publish를 눌러야 공개된다 — 공개된 버전은 지울 수도 덮어쓸 수도 없다.
그래서 **태그 옮기기는 push 전에 끝낸다.** push한 뒤에 고칠 것이 생기면 새 버전으로 낸다.
에뮬레이터 계측 테스트는 CI에서 돌지 않으니 태그 전에 직접 돌린다. 절차·시크릿: `docs/ANDROID.md` §7.

## 회귀 테스트

**작업을 마치기 전에 `.claude/hooks/regression.sh`를 직접 돌린다.** 자동으로 돌지 않는다 —
예전에는 Stop 훅이었는데, 에이전트의 턴이 끝날 때마다(서브에이전트 포함) 돌아서 여럿이 동시에
일하면 `swift test`가 겹쳐 전체가 느려졌다. 추적되지 않는 파일만 있어도 "변경 있음"으로 본다.
**변경이 없으면 건너뛴다.** 도는 것:

1. `npm run typecheck` — JSDoc이 빠지면 여기서 걸린다
2. `webgpu.d.ts` 드리프트 — 다시 뽑아 보고 달라지면 실패 (구현보다 뒤처졌다는 뜻)
3. 데모 사본(`Demo/src/webgpu.js`) 드리프트
4. `npm test` · `swift test`

층이 넷이라(엔진 · shim · 트랜스파일러 · 데모 번들) 한 층만 고치고 넘어가면 조용히 어긋난다.
**데모 앱 빌드와 시뮬레이터 실행은 넣지 않았다** — 몇 분이 걸린다. 브리지나 씬을 고쳤으면
`docs/TESTING.md` §8의 명령을 직접 돌릴 것. 건너뛰려면 `LYNXWEBGPU_SKIP_REGRESSION=1`.

## Git Conventions

- Commit format: `type: Korean description` (예: `feat: 컴퓨트 파이프라인 지원`, `fix: vec3 유니폼 배치 오류 수정`)
- Types: `feat`, `fix`, `perf`, `refactor`, `chore`, `docs`, `test`
- Do NOT include `Co-Authored-By` in commit messages
- Do NOT include "Generated with Claude Code" in PR body

## Important Notes

- **시뮬레이터 타깃은 iPhone 17, iOS 26.2로 고정**한다. 기기/OS를 임의로 바꾸지 않는다.
- 이 환경의 셸에서는 `xcodebuild`가 x86_64로 뜨면서 CoreSimulator 로드에 실패한다. **`arch -arm64 xcodebuild`** 로 실행할 것.
- CLI 빌드는 전용 DerivedData(`-derivedDataPath .derivedData-cli`)를 쓴다. 사용자가 Xcode에서 동시에 빌드할 수 있다.
- **Swift 5 언어 모드**를 쓴다 (`Package.swift`의 `swiftSettings`). GPU 객체 그래프는 Sendable이 아닌 참조 타입을
  JS 스레드와 메인 스레드가 공유하므로, 컴파일러 격리 대신 `WGPUObjectRegistry`/컨텍스트의 명시적 락으로 동시성을 보장한다.
- **커맨드 실행은 브리지의 GPU 스레드에서 한다 — JS 스레드도 메인 스레드도 아니다.** `executeAsync`가
  배치를 직렬 큐(`LynxWebGPUHost`)에 넣고 바로 반환하고, 결과는 `webgpu:batchresult` 전역 이벤트로
  **알릴 것이 있을 때만** 돌아간다 (`docs/ARCHITECTURE.md` §3). shim은 **프레임 틱 안의 배치를 모아 틱
  끝에 호출 한 번으로** 넘긴다 (`gatheredBatches`) — 네이티브가 순서대로 봐야 하는 호출을 shim에 새로
  더하면 그 전에 `dispatchGatheredBatches()`를 부를 것 (`mapAsync`·`getCompilationInfo`가 그렇게 한다). 순서 계약은 "큐 하나, 받은 순서"로 지킨다 —
  배치에 기대는 호출(`readBuffer` · `shaderCompilationInfo` · `reset`)을 새로 더하면 **같은 큐에 넣을 것**
  (`enqueue`/`afterQueued`). 직접 `runtime`을 부르면 아직 실행 안 된 배치를 앞질러 조용히 틀린다.
  Metal 인코딩은 메인 스레드를 요구하지 않으므로 메인으로 넘기면 UI와 경쟁만 한다.
  단 `CAMetalLayer` 프로퍼티 설정은 메인 스레드 전용이라 **비동기**로 넘긴다 (`main.sync`는 교착 위험 — `WGPUMetalLayerSurface` 참고).
- **iOS 브리지는 배치를 큐에 넣기 전에 `WGPUPayload.detach(_:)`로 바이트까지 복사한다.** 호스트가 준
  딕셔너리와 `Data`는 호출이 반환된 뒤에는 유효하다고 볼 수 없다. 큐로 넘기는 페이로드에 `materialize`만
  쓰면 업로드 바이트가 실행 시점에 바뀌어 있을 수 있다.
- **`JS/webgpu.js`를 고치면 JSDoc을 반드시 함께 쓰거나 갱신한다.** 공개 선언 `JS/webgpu.d.ts`는
  손으로 쓰는 파일이 아니라 **JSDoc에서 뽑아내는 산출물**이다 (`cd JS && npm run types`).
  - **고쳤으면 반드시 이 두 개를 직접 돌린다** — 대신해 주는 것이 없다:
    ```zsh
    cd JS && npm run typecheck   # JSDoc이 빠졌으면 여기서 걸린다
    cd JS && npm run types       # webgpu.d.ts 재생성
    ```
    타입 없이 커밋하면 `npm run typecheck`가 CI/다음 작업에서 터지고, `npm run types`를
    빠뜨리면 공개 선언이 구현보다 뒤처진다 (지금까지 실제로 반복된 드리프트다).
  - **파일에 `// @ts-check`를 넣지 말 것.** 데모(`Demo/src/`)가 이 파일을
    복사해 쓰는데 거기엔 `lynx-env.d.ts`가 없어 빌드가 깨진다. 검사는 `JS/tsconfig.json`의
    `checkJs`가 켠다.
  - 호스트 전역(`NativeModules.WebGPU` 등)의 시그니처는 `JS/lynx-env.d.ts`에 있고,
    **`WebGPUNativeModule.swift`의 `methodLookup`과 짝이 맞아야 한다.** 한쪽만 고치면 런타임에 깨진다.
  - shim을 고쳤으면 데모 사본도 맞춘다:
    `cp JS/webgpu.js JS/webgpu.d.ts Demo/src/`
- **호스트가 넘긴 페이로드는 `WGPUValueReader`에 바로 넣지 말고 `WGPUPayload.materialize(_:)`를 먼저 거친다.**
  `NSDictionary`를 `[String: Any]`로 받으면 최상위 한 겹만 네이티브로 옮겨지고, 중첩 컨테이너는
  호스트 소유 객체를 가리키는 창으로 남는다 — 배치 후반의 명령이 그 창을 읽다가 죽는다
  (`docs/COMMAND-STREAM.md` §5-1-1).
- **커맨드 스트림의 필드 이름은 타입 검사가 잡아 주지 않는다.** JS는 `Record<string, any>`로 싣고
  Swift는 문자열 키로 읽으므로, 이름이 어긋나도 양쪽 다 컴파일된다. op를 추가·수정할 때는
  `.claude/skills/webgpu-command/SKILL.md`의 순서를 그대로 따라 양쪽을 함께 고칠 것.
- **버퍼를 쓰는 새 op은 `WGPUBackendEngine.unmappedBuffer(_:path:)`를 거쳐야 한다.**
  레지스트리 lookup을 직접 부르면 매핑 검사를 건너뛰어, `mapAsync` 중인 버퍼에 GPU가 쓰는
  경쟁이 그 경로로 샌다 (명세의 "unavailable" 상태). 바인드 그룹 경로는 엔진의
  `applyDrawState()`가 그룹 메타데이터의 버퍼 목록을 훑어 따로 막는다.
- **드로우·디스패치 전 상태 확인은 엔진의 `applyDrawState()` 한 곳에 모여 있다.** 새 드로우 op을
  추가하면 이 함수를 부를 것 — 바인드 그룹·정점 버퍼 완전성과 번들 격리 계약이 여기 걸려 있다.
  이 검사들은 백엔드가 준 파이프라인 메타데이터(`WGPURenderPipelineInfo`)로 돈다 — nil을 준
  항목은 "백엔드가 네이티브로 검증한다"는 뜻이다 (Dawn이 그렇게 한다).
- 트랜스파일러를 고칠 때는 **반드시 `MetalCompilerHarness.assertCompiles`가 붙은 테스트**를 추가한다.
  문자열만 맞고 컴파일이 안 되는 MSL을 막기 위한 장치다.
- Metal 검증 레이어는 디스크립터 `label`에 nil을 넣으면 단언으로 죽는다. `if let label = …` 로 감쌀 것.
- 정점 버퍼는 Metal 버퍼 인자 테이블의 **위쪽(30번부터 역순)**, 바인드 그룹 버퍼는 **0번부터** 배정하고,
  **22번은 `arrayLength()`용 버퍼 크기 표로 예약**한다 (`WGSLMetalLimits`).
  이 규칙을 바꾸면 셰이더 방출과 인코딩을 **함께** 고쳐야 한다.
- 트랜스파일러를 고친 뒤에는 **외부 코퍼스 통과율을 다시 잰다** (`docs/TESTING.md` §7).
  로컬 테스트는 통과하는데 실제 셰이더 통과율이 내려가는 변경이 실제로 있었다.
- WGSL 식별자가 MSL 예약어(`texture` `sampler` `device` `char` …)와 충돌하면 방출기가 이름을 바꾼다.
  **선언과 사용처가 같은 `MSLTypeMapping.identifier(_:)`를 거쳐야** 한다 — 한쪽만 고치면 조용히 깨진다.
- 데모 앱에 **소스나 리소스 파일을 추가/삭제한 뒤에는 반드시 `mise exec -- tuist generate --path iOS`** 로 재생성한다.
  소스를 빠뜨리면 "cannot find type in scope"로 깨지고, **번들(.lynx.bundle)을 빠뜨리면 앱이 조용히
  "…lynx.bundle is not in the app bundle"을 띄운다** — glob은 생성 시점에 펼쳐진다. 라이브러리 쪽은 SPM이라 재생성이 필요 없다.
- **iOS 시뮬레이터는 간접 드로우·디스패치를 지원하지 않는다** (Apple GPU family 2로 보고 —
  Metal은 family 3 이상을 요구). `gpudriven` 씬처럼 `drawIndirect` 계열을 쓰는 경로는
  시뮬레이터에서 `unsupported` 오류가 나고, **실기기(A12 이상)에서는 정상 동작**한다.
  막지 않으면 `MTLValidateFeatureSupport … failed assertion`으로 프로세스가 죽는다
  (`WGPUDeviceCapability.supportsIndirectArguments`가 걸러 준다).
- **시뮬레이터 터치 주입은 AXe CLI로 한다** (`axe tap/swipe/describe-ui` — `simctl`에는 탭 API가 없고
  `osascript` 클릭은 접근성 권한이 필요). 접근성 라벨을 읽는 채널이 필요하므로 검증할 엘리먼트에는
  `ios-platform-accessibility-id`를 단다 (`docs/TESTING.md` §8의 `fog` 씬이 실물). 그래도 손가락 없이
  찍어야 하는 상태는 런치 인자로 고정한다 (`-cardTilt` · `-altMode` — initData로 JS까지 전달된다).
- **EDR(HDR 출력)은 시뮬레이터에서 확인할 수 없다.** 실기기 디스플레이 기능이라 스크린샷에도
  안 잡힌다. `hdr` 씬의 EDR 버튼은 실기기에서만 의미가 있다 (`docs/WEBGPU-API.md` §2).
  값이 실제로 1.0을 넘는지는 같은 씬의 **클리핑 표시**로 확인한다 — 그건 화면과 무관하다.
- **`<webgpu-canvas>` 엘리먼트는 런타임을 직접 부르지 않고 호스트(`LynxWebGPUHost`)를 거친다.**
  표면이나 크기가 바뀌면 호스트가 JS에 `webgpu:canvaschange`를 보내고, 프레임 루프가 도는 동안의
  리사이즈는 다음 프레임 이벤트 직전까지 미룬다 (`WGPUCanvasResizeGate`). 엘리먼트에서
  `host.runtime.resizeCanvas`를 바로 부르면 shim의 크기 캐시가 옛 값으로 남아, 바뀐 뒤 프레임이
  크기가 어긋난 깊이 텍스처로 거부된다 (회전·폴더블 전환에서 실제로 겪었다). 같은 이유로
  **씬은 `context.getSize()`를 매 프레임 읽는다** — 캐시 읽기라 비용이 없다 (`docs/JS-AUTHORING.md` §6).
- **`<webgpu-canvas>`의 터치는 Lynx 표준 이벤트를 쓴다** (`bindtouchstart` 등). UIKit `touchesBegan`을
  가로채면 Lynx의 hitTest·pointer-events·버블링·제스처 아레나를 우회해 웹과 다르게 동작한다
  (`docs/LYNX-INTEGRATION.md` §6).
- **데모 씬은 WebGPU 명세 안에서만 만든다** — 같은 번들이 Metal 엔진과 Dawn에서 그대로 돌아야 한다.
  캔버스 뒤를 읽는 캡처나 영역별 터치 마스크 같은 호스트 확장은 넣지 않는다 (한 번 넣었다가 뺐다).
  캔버스가 덮은 콘텐츠를 흐려야 하면 콘텐츠를 **씬이 직접 텍스처에 그린다** (`fog` 씬이 실물 —
  SDF + 글자 아틀라스). `r32float`처럼 필터링 불가 포맷은 **명시적 바인드 그룹 레이아웃**의
  `unfilterable-float`로 묶을 것 — auto 레이아웃은 `float`로 추론해 Dawn이 거부한다.
  **WGSL 예약어를 식별자로 쓰지 말 것** (`active` `patch` `pass` `filter` `layout` `set` `common`
  `smooth` `precise` `resource` …) — 자체 트랜스파일러는 통과시키지만 Dawn(Tint)은 모듈 생성을
  거부하고 그 뒤 모든 제출이 "이전 오류로 무효"가 되어 **화면이 아예 안 나온다** (fog 씬에서 실제로
  겪었다). 새 씬은 DawnDemo(`-demo <씬>`)로 한 번 띄워 HUD에 오류가 없는지 본다.
- **`LynxWebGPUCore`의 public 저장 프로퍼티를 바꾸면 `rm -rf .build` 후 다시 빌드한다.**
  SwiftPM 증분 빌드가 의존 모듈(Shader/LynxWebGPU)을 옛 메모리 레이아웃으로 남겨 두어,
  테스트가 **signal 11로 죽는다** — 코드 버그처럼 보이지만 아니다 (`WGPUError`에 필드를
  더했을 때 실제로 겪었다). 클린 빌드로 재현되지 않으면 그 경우다.
- **`swift test`는 시뮬레이터의 데모 앱을 끄고 돌린다.** 60fps 씬이 같은 Mac GPU를 쓰는 동안에는
  `QuerySetTests/test_timestampsIncreaseAcrossAPassBoundary`(GPU 타임스탬프 카운터)가 간헐적으로
  실패한다 — 코드 문제가 아니라 카운터 샘플링 경합이다. `xcrun simctl terminate <device> org.lynxwebgpu.demo`
  후에는 재현되지 않는다 (회귀 스크립트도 같은 이유로 막힐 수 있다).
- 임시 산출물(빌드 로그, 렌더 덤프 PNG 등)은 `.tmp/` 아래에 둔다 (git-ignored).

### Android

- **op을 더하거나 고치면 Kotlin 쪽도 함께 고친다** (`docs/ANDROID.md` §6). 디코딩의 키 철자는 Swift에서
  복사한다 — 두 플랫폼이 같은 번들을 받으므로, 한쪽만 고치면 그 플랫폼에서만 조용히 깨진다.
- **Kotlin Core의 이름은 Swift Core와 같다.** enum 상수만 Swift case의 첫 글자를 대문자로 바꾼 것이다
  (`.rgba8unorm` → `Rgba8unorm`). 이름을 "Kotlin답게" 고치지 말 것 — 두 구현을 나란히 놓고 읽는다.
- **와이어에서 온 정수는 `Long`으로 둔다.** `Int`로 받으면 2^31을 넘는 값이 조용히 잘린다. Dawn이 받는
  32비트로 좁히는 것은 백엔드의 `dawnU32` 계열이 범위 검사와 함께 한다.
- **`androidx.webgpu` 객체는 `close()`를 불러야 풀린다** (finalizer가 없다). 백엔드가 엔진에 넘기는
  객체는 엔진이 `release()`를 정확히 한 번 부르고, 백엔드가 내부에서 잠깐 만든 것(인코더·커맨드
  버퍼·임시 뷰)은 백엔드가 닫는다. **닫힌 객체를 Dawn에 넘기면 검증 오류가 아니라 프로세스가 죽는다.**
- **콜백 안에서 던지지 말 것.** uncaptured·device-lost·완료 콜백은 JNI에서 불린다 — 예외가 나가면
  프로세스가 죽는다. 싱크에 넣거나 플래그만 세운다.
- **KDoc 안에 `/*`를 쓰지 말 것** (`'LynxWebGPU/*'` 같은 글롭). Kotlin은 블록 주석이 중첩되므로 거기서
  주석이 하나 더 열리고 파일 끝에서 "Unclosed comment"로 깨진다.
- **계측 테스트를 동시에 둘 돌리지 말 것.** 같은 테스트 패키지를 설치하므로 서로의 APK를 지워, 코드와
  무관한 "Process crashed"가 난다.
- **에뮬레이터의 Vulkan은 소프트웨어 래스터라이저(llvmpipe)다.** 정확성은 재지만 성능은 못 잰다. 그리고
  **압축 텍스처(ASTC·BC·ETC2)를 만들면 장치를 잃는다** — 지원한다고 광고해 놓고 생성에서 실패한다.
  `images`·`three` 씬이 여기 걸린다 (`docs/ANDROID.md` §5-2).
- **캔버스 포맷을 직접 적지 말 것.** Android 표면은 `bgra8unorm`을 받지 않는다 — 씬은
  `gpu.getPreferredCanvasFormat()`이 준 값을 쓴다 (iOS `bgra8unorm`, Android `rgba8unorm`).
- 데모 번들을 다시 만들었으면(`cd Demo && npm run sync`) Android 앱은 **다시 빌드만** 하면 된다 —
  번들을 복사하지 않고 iOS 데모의 Resources를 읽는다.
