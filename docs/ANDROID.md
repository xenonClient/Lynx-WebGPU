# Android

Android 구현은 `Android/` 아래에 있다. **JS 번들은 iOS와 같은 것을 그대로 쓰고**, 그 밑의 런타임만
Kotlin으로 다시 썼다. GPU 백엔드는 [Dawn](https://github.com/google/dawn) 하나이고,
Google의 Kotlin 바인딩 [`androidx.webgpu`](https://developer.android.com/jetpack/androidx/releases/webgpu)로 부른다.

계약은 iOS와 같다 — `docs/COMMAND-STREAM.md`가 두 플랫폼의 사양서다. 이 문서는 **Android에서만
다른 것**을 적는다: 모듈 구성, iOS 구현과 갈라진 자리와 그 이유, 앱에 붙이는 법, 알려진 한계.

---

## 1. 구조

Gradle 모듈 넷이고, iOS의 SPM 타깃과 이름이 같은 것끼리 대응한다.

```
LynxWebGPUCore         ← (없음)          계약 — 디코딩 · 와이어 정책 · 엔진 · 백엔드 동사 인터페이스.
                                         순수 Kotlin/JVM이다 (android · androidx를 import하지 않는다).
LynxWebGPUConformance  ← Core            런타임 무관 적합성 스위트(31검사). 순수 Kotlin/JVM.
LynxWebGPU             ← Core, Lynx(*)   Dawn 백엔드 + 런타임 조립 + Lynx 브리지. Android 라이브러리.
app                    ← LynxWebGPU      데모 호스트 앱. iOS 데모와 같은 번들을 띄운다.
```

(*) Lynx는 `compileOnly`다 — §3-1.

| iOS | Android | 비고 |
|---|---|---|
| `LynxWebGPUCore` (Swift) | `LynxWebGPUCore` (Kotlin) | 타입 · 프로퍼티 · 함수 이름이 같다. enum 상수만 첫 글자가 대문자다 (`.rgba8unorm` → `Rgba8unorm`) |
| `LynxWebGPUShader` | — | 없다. WGSL은 Dawn(Tint)이 SPIR-V로 내린다 |
| `LynxWebGPU` (Metal 백엔드) | — | 없다. Android의 백엔드는 Dawn뿐이다 |
| `iOS/Projects/DawnCheck`의 `DawnBackend` | `LynxWebGPU`의 `dawn/DawnBackend` | 같은 `webgpu.h` 표면을 부르므로 동사 단위로 대응한다 |
| `LynxWebGPUBridge` (소스) | `LynxWebGPU`의 `bridge/` | 모듈 · 캔버스 엘리먼트 · 프레임 티커 · 호스트 |
| `LynxWebGPUConformance` | `LynxWebGPUConformance` | 검사 31개의 이름 · 순서 · 보내는 명령이 같다 |

**Core가 순수 JVM인 이유는 iOS에서 Core가 Metal-free인 이유와 같다.** 디코딩과 엔진을 에뮬레이터
없이 몇 초 만에 테스트하려는 것이고, 모듈 경계가 그것을 강제한다 — `android.*`와
`androidx.webgpu.*`가 이 모듈의 클래스패스에 아예 없다.

## 2. iOS 구현과 다른 자리

### 2-1. 엔진은 네이티브 검증 백엔드를 전제한다

iOS의 `WGPUBackendEngine`에는 Metal처럼 검증이 느슨한 API를 위한 명세 검증이 있고, Dawn 위에서는
전부 꺼진 채로 돈다(`validatesNatively`). **Kotlin 엔진은 그 꺼진 경로만 옮겼다.** Android의 백엔드가
Dawn 하나라서, 실행되지 않는 코드를 들고 다니지 않기로 한 것이다.

- 잘못된 값은 Dawn의 검증기가 거부한다. 그 오류는 uncaptured 콜백으로 들어오고, 엔진이 **명령마다**
  걷어서 그 명령이 실행될 때 열려 있던 오류 스코프에 귀속시킨다 (`docs/COMMAND-STREAM.md` §4-9).
- 엔진에 남은 검사는 핸들 조회, 매핑 게이트, 패스 상태, 그리고 음수 · 32비트 초과 · 산술 오버플로를
  막는 것이다. JVM에서는 이런 값이 트랩이 아니라 조용한 래핑이 되므로 iOS보다 오히려 더 필요하다.
- 이 전제는 생성자가 검사한다. 네이티브 검증이 없는 백엔드로 엔진을 만들면 던진다.
- 백엔드 동사 인터페이스(`WGPUBackend`)는 iOS와 1:1로 남겼다. 이 엔진이 부르지 않는 동사가 몇 개
  있지만(`popFrameDebugGroups` 등) 빼지 않았다 — op을 더할 때 두 플랫폼을 나란히 놓고 고치기 위해서다.

### 2-2. 백엔드 객체를 명시적으로 해제한다

`androidx.webgpu`의 객체에는 finalizer가 없다. `close()`를 부르지 않으면 네이티브 참조가 샌다.
iOS에서는 엔진이 래퍼를 놓는 순간 ARC가 하던 일이라 Swift 엔진에는 해제 코드가 없고, **Kotlin
엔진에는 있다.**

- 백엔드가 엔진에 넘기는 객체는 전부 `WGPUBackend.Object`이고, 엔진이 `release()`를 **정확히 한 번**
  부른다 — 핸들이 `destroy`될 때, 다른 객체에 밀려날 때, 프레임과 함께 만료될 때, `reset()` 때.
- **해제는 배치 끝으로 미룬다.** 배치 도중 `destroy`된 객체를 그 배치의 남은 명령이 아직 쓸 수 있다
  (현재 파이프라인, 바인드된 그룹, 열린 패스의 어태치먼트). 닫힌 객체를 JNI에 넘기면 검증 오류가
  아니라 프로세스가 죽는다.
- `LynxWebGPUContext`도 `close()`해야 한다. 장치와 인스턴스는 네이티브이고 GC가 거두지 않는다.
- **닫힌 런타임은 뒤늦게 온 호출을 실행하지 않고 돌려보낸다.** 뷰를 파기해도 그 페이지의 JS 스레드는
  잠시 더 살아서 배치를 보낸다. 바인딩 객체는 `close()` 뒤에도 옛 핸들을 그대로 들고 있어서, 그 배치가
  장치까지 내려가면 죽은 포인터를 넘기게 된다 (0.8.0-rc2는 이 경로로 `createShaderModule`에서 죽었다).
  그래서 엔진에 닫힌 상태를 뒀다(`WGPUBackendEngine.close`). 캔버스 해제 · 객체 해제 · 백엔드 닫기를
  실행 락 안에서 한 번에 하고, 그 뒤에 온 배치에는 오류로 답하며 백엔드를 부르지 않는다. iOS에는 이
  상태가 없다. 큐에 남은 배치가 런타임을 붙들고 있어서 장치가 먼저 사라지지 않는다.

### 2-3. 캔버스와 서피스의 수명이 다르다

iOS에서는 엘리먼트가 레이어를 처음부터 끝까지 갖고 있어서 `attachCanvas(identifier:layer:)` 하나다.
Android에서는 **캔버스(JS가 부르는 이름과 그 설정)와 그 밑의 서피스가 따로 산다.**

- 서피스는 엘리먼트보다 늦게 생긴다. 뷰가 창에 붙고 나서야 `Surface`가 오는데, 잰 값으로 70ms쯤
  뒤다.
- 서피스는 앱이 백그라운드로 갈 때 파괴되고 돌아올 때 새로 생긴다.
- JS는 `configure()`를 마운트 직후 **한 번만** 부른다. 이것이 서피스보다, 때로는 엘리먼트
  등록보다도 먼저 도착한다. Lynx가 UI 스레드(엘리먼트 생성)와 JS 스레드(첫 배치)를 따로 돌리기
  때문이고, 잰 간격은 7ms였다.

그래서 런타임 계약(`WebGPURuntime`)이 이 부분만 iOS와 다르다:

| 호출 | 뜻 |
|---|---|
| `attachCanvas(identifier)` | 엘리먼트가 있다. 서피스는 아직 없어도 된다 |
| `setCanvasSurface(identifier, surface, w, h)` | 서피스가 왔다. 이전 것을 교체하고 **JS가 한 설정을 다시 적용한다** |
| `releaseCanvasSurface(identifier)` | 서피스가 곧 파괴된다. 돌아가기 전에 그 창의 사용을 끝낸다. 캔버스와 설정은 남는다 |
| `detachCanvas(identifier)` | 엘리먼트가 사라졌다. 캔버스 · 서피스 · 설정을 다 지운다 |
| `canvasConfiguration(identifier)` | JS가 마지막으로 한 `configure()`. 엘리먼트가 붙을 때 읽는다 (없으면 null) |
| `setCanvasConfigurationListener(listener)` | `configure()`마다 알린다. 배치를 실행하는 스레드(브리지에서는 GPU 스레드)에서, 배치 도중에 불린다 |

서피스가 없는 동안의 동작:

- `configureCanvas`는 오류 없이 설정을 저장한다. 등록되지 않은 id여도 받아 둔다 — 위의 경합 때문이다.
- `canvasInfo`는 0×0을 준다. shim은 0 크기를 캐시하지 않고 다시 묻는다.
- `getCurrentTexture`는 검증 오류다. 문구에 id가 들어가므로 `canvas-id` 오타를 알아볼 수 있다.
- **배치 응답의 `canvases`에는 싣지 않는다.** shim이 응답의 크기는 0이어도 캐시하기 때문이다.
  0을 실으면 크기가 0일 때 프레임을 건너뛰는 씬이 서피스가 온 뒤에도 영영 그리지 않는다.

엘리먼트는 이 호출들을 런타임에 직접 하지 않고 **호스트(`LynxWebGPUHost`)를 거친다.** 호스트가
서피스나 크기가 바뀔 때마다 JS에 알리고(`webgpu:canvaschange`), 프레임 루프가 도는 동안의 리사이즈를
프레임 경계까지 미룬다 (`docs/LYNX-INTEGRATION.md` §5 "캔버스 크기가 바뀔 때"). 서피스가 사라질 때도
알리므로, 씬은 옛 크기로 계속 그리다 오류를 내는 대신 0×0을 읽고 프레임을 건너뛴다.

**투명 합성은 뷰가 정한다** (`alphaMode`). iOS 런타임은 레이어를 받아 `layer.isOpaque`를 직접
정하지만, 여기 런타임이 받는 것은 `Surface`(만드는 쪽)뿐이다. 캔버스가 뒤와 섞이는지는 그것을 받아
그리는 `TextureView`의 `isOpaque`가 정하고, 그 뷰는 엘리먼트 것이다. 그래서 런타임은 `configure()`를
알리기만 하고(위 표의 마지막 두 줄), 브리지의 `WebGPUCanvasCompositing`이 뷰에 적용한다:

- `alphaMode: 'opaque'`(기본값이고, `configure()` 전도 같다) → 불투명. `'premultiplied'` → 뒤와 섞인다.
- 맞추는 시점은 두 가지다. `configure()` 알림(배치를 실행하는 스레드 → 메인 스레드로 넘김)과 뷰가 캔버스 id에
  붙을 때(엘리먼트가 늦게 생김 · `canvas-id` 변경 · 뷰 재생성)다. 붙을 때는 그 순간의 설정을 읽는다.
- `unconfigure()`와 `reset()`(페이지를 나갈 때, `device.destroy()`)은 뷰를 **그대로 둔다.** 둘 다 화면의
  마지막 프레임을 지우지 않는다. 그런데 뷰만 불투명으로 돌리면 오버레이의 투명한 자리가 까맣게 된다.
  iOS 레이어도 `configure` 때만 바뀐다.
- 뷰는 메인 스레드에서만 바뀐다. 진입점이 스스로 메인으로 넘기고, 가장 안쪽 함수만 스레드를 검사한다.

표면 자체의 composite alpha는 여전히 요청과 다를 수 있다 (§5-1). 보이는 결과는 뷰가 정하므로 명세와 같다.

`releaseCanvasSurface`는 **메인 스레드를 잠깐 막는다.** Dawn은 스왑체인을 지연 삭제하는데, 삭제가
끝나기 전에 같은 창에 새 표면을 만들면 Vulkan이 "창이 사용 중"이라고 거부하고 Dawn이 그것을 장치
손실로 올린다. 그래서 해제가 빈 제출을 하나 넣고 끝날 때까지 기다린다. 에뮬레이터에서 5~7ms였고
상한은 2초다.

### 2-4. 완료 콜백은 펌프에서만 실행한다

바인딩은 모든 콜백을 "아무 때나 와도 된다"는 모드로 건다(iOS의 Dawn 백엔드는 펌프에서만 받는 모드다).
그대로 두면 `mapAsync` 완료가 `buffer.unmap()`이나 `close()` 안에서 튀어나와, 엔진이 unmap을
처리하는 도중에 재진입당한다.

- 완료 콜백(`mapAsync` · 제출 완료 · 컴파일 정보)은 큐에 쌓았다가 `pumpEvents()`에서만 실행한다.
- 오류 콜백(uncaptured · device-lost)은 즉시 받는다. 명령 단위 오류 귀속이 여기에 기대고 있다.
- `reset()`과 `close()`는 큐에 남은 콜백을 버리지 않고 실패로 완결시킨다. JS의 `mapAsync` Promise가
  영영 풀리지 않는 일을 막는다.

### 2-5. 캔버스 포맷은 플랫폼마다 다르다

Android의 Vulkan 표면은 `bgra8unorm`을 받지 않는다. `rgba8unorm`이어야 한다. 브라우저도 Android
에서는 `getPreferredCanvasFormat()`이 `rgba8unorm`을 돌려준다.

- 런타임은 `adapterInfo().preferredCanvasFormat`으로 자기 포맷을 보고한다.
- shim의 `getPreferredCanvasFormat()`이 그 값을 돌려준다. **씬은 포맷을 직접 적지 말고 이 함수가 준
  값을 쓴다** (`docs/JS-AUTHORING.md`).

### 2-6. 그 밖의 차이

- **와이어에서 온 정수는 전부 `Long`이다.** JS 숫자는 2^53까지 정확하고 Kotlin `Int`는 32비트다.
  Dawn이 받는 32비트로 좁히는 일은 백엔드가 범위 검사와 함께 한다(`dawnU32` 계열). 벗어나면 조용히
  잘리지 않고 검증 오류가 된다.
- **캔버스 뷰는 `TextureView`다.** 뷰 계층 안에서 합성되므로 Lynx 엘리먼트와의 겹침 · 스크롤 · 투명이
  iOS의 레이어 기반 캔버스처럼 맞는다. 대가는 프레임마다 GPU 복사 한 번이다. 런타임은 `Surface`만
  받으므로 `SurfaceView`로 바꾸려면 엘리먼트만 고치면 된다.
- **보류된 틱은 다음 vsync에 다시 보낸다.** `Choreographer`는 화면 주사율로 불리고 요청 주기는 vsync를
  걸러서 맞춘다. 그 주기를 "마지막으로 **전달한** 틱"부터 센다 — "마지막으로 본 틱"부터 세면, 120Hz
  화면에서 60fps를 요청했을 때 JS나 GPU가 준비되지 않아 보류한 틱의 다음 기회가 8.3ms가 아니라 16.7ms
  뒤가 되어 프레임 간격이 16.7 → 33.3ms로 건너뛴다 (25ms 칸이 없다). 60Hz 화면에서는 차이가 없다.
  iOS는 `CADisplayLink`가 주기를 직접 관리해서 이 코드가 없다.
- **프레임 틱은 뷰가 화면에 없으면 보내지 않는다.** iOS는 디스플레이 링크가 앱과 함께 멈추지만
  `Choreographer`는 그러지 않는다.
- **GPU 스레드는 유휴 시 사라지는 단일 스레드 실행기다** (`LynxWebGPUHost.gpuThread`). iOS는 직렬
  디스패치 큐를 쓴다. 배치를 JS 스레드에서 실행하지 않고 이 스레드에 넣는 이유와 순서 계약은 두
  플랫폼이 같다 (`docs/ARCHITECTURE.md` §3). 페이로드는 복사하지 않고 넘긴다 — Lynx가 호출마다 새 Java
  컨테이너를 만들기 때문이다 (iOS는 넘기기 전에 바이트까지 복사한다 — `WGPUPayload.detach`).
- **오류 문구 속 숫자는 Swift 표기로 찍는다** (`nan` · `1e+20`). 같은 잘못된 값이 두 플랫폼에서 같은
  문구로 읽히게 하려는 것이다.

### 2-7. 공유 텍스처는 런타임 하나 안에서 나눠 쓴다

`importSharedTexture`(`docs/WEBGPU-API.md` §3)가 JS에 약속하는 것은 iOS와 같다. `key`마다 한 번
디코드해서 올리고, 텍스처는 `rgba8unorm` · premultiplied 알파 · 읽기 전용이며, 마지막 핸들이 놓으면
사라진다. 다른 것은 **공유가 닿는 범위**다.

- iOS는 모든 컨텍스트에 같은 `MTLDevice`를 넣을 수 있다. 캐시가 프로세스에 하나이고, 뷰끼리 텍스처
  하나를 나눠 쓴다.
- Android는 런타임(`LynxWebGPUContext`)마다 Dawn 장치를 따로 만든다. 텍스처는 장치에 속하므로
  **같은 키라도 뷰가 다르면 각자 디코드하고 각자 올린다.** 한 뷰 안에서는 같은 키가 텍스처 하나다.
  원해서 고른 범위가 아니라 타협이다 (§5-1).

그래서 구현 위치도 다르다. iOS는 Metal 런타임이 캐시(`WGPUSharedTextureCache`)를 들고 엔진에는 결과만
등록한다. Android는 엔진(`WGPUBackendEngine.importSharedTexture`)이 표를 직접 든다. 장치를 건드리는
일은 전부 엔진의 실행 락 안에서 해야 하기 때문이다.

- **텍스처를 붙든 핸들을 센다.** 텍스처 핸들과 거기서 만든 뷰 핸들이 하나씩 붙들고, 마지막 것이
  `destroy`나 `reset`으로 사라질 때 네이티브 텍스처를 해제한다. iOS에서는 ARC가 하는 일이다. 뷰가
  남아 있으면 텍스처 핸들을 `destroy`해도 항목이 남아서, 같은 키를 다시 요청해도 새로 올리지 않는다.
- **디코드할 때부터 줄여서 읽는다** (`WGPUImageDecoding.decodeAtSize`). `BitmapFactory`의
  `inSampleSize`로 2의 거듭제곱만큼 줄여 읽고, 남은 차이는 필터 스케일로 맞춘다. 메모리 정점은 목표
  픽셀 수의 4배 미만이다(iOS의 썸네일 API는 목표 크기로 바로 나온다). 원본이
  `maxTextureDimension2D`보다 커도 요청한 크기가 한도 안이면 받는다.
- **`url`은 호출마다 호스트의 `assetProvider`를 거친다.** 기본 공급자(`WGPUAndroidAssetProvider`)는
  `file://` 주소를 URL로 읽어서 퍼센트 인코딩을 푼다. `Path.toUri()`나 `Uri.fromFile()`이 만든 주소를
  그대로 넘기면 된다. 0.8.0-rc3까지는 풀지 않아서, 공백이나 한글이 든 경로를 찾지 못했다.
- **키 충돌 경고는 항상 남긴다.** 같은 키로 다른 픽셀을 요청하면 첫 텍스처를 주고 경고를 남기는
  것은 같다. iOS는 디버그 빌드에서만 남기는데, Core 모듈에는 디버그 빌드 구분이 없다.

## 3. 앱에 붙이기

### 3-1. 의존성

라이브러리는 Maven Central에 있다. `mavenCentral()`과 `google()`만 있으면 받을 수 있다
(`google()`은 `androidx.webgpu` 때문에 필요하다).

```kotlin
dependencies {
    implementation("social.xenon.oss.lynx-webgpu.android:lynx-webgpu:0.8.0-rc4")

    // Lynx는 **앱이 고른다.** 라이브러리는 Lynx를 컴파일에만 쓰고(compileOnly) 딸려 오지 않는다.
    implementation("org.lynxsdk.lynx:lynx:4.2.0")
    implementation("org.lynxsdk.lynx:lynx-jssdk:4.2.0")
    implementation("org.lynxsdk.lynx:lynx-trace:4.2.0")
    implementation("org.lynxsdk.lynx:primjs:4.2.1")
}
```

Lynx를 `compileOnly`로 무는 이유는 iOS에서 패키지가 Lynx를 가져오지 않는 이유와 같다 — 버전과
배포처를 앱이 정한다(`docs/LYNX-INTEGRATION.md` §1). 앱이 Lynx 의존성을 빠뜨리면 첫 브리지
클래스에서 `NoClassDefFoundError`가 난다.

아티팩트는 셋이다. 앱이 직접 적는 것은 `lynx-webgpu` 하나다.

| 좌표 (`social.xenon.oss.lynx-webgpu.android:…`) | 내용 | 모듈 |
|---|---|---|
| `lynx-webgpu` (AAR) | Dawn 런타임과 Lynx 브리지 | `LynxWebGPU` |
| `core` (JAR) | 커맨드 스트림 계약. `lynx-webgpu`가 `api`로 물어서 함께 받는다 | `LynxWebGPUCore` |
| `conformance` (JAR) | 적합성 스위트. 저장소 밖 백엔드가 같은 31검사를 돌릴 때 쓴다 | `LynxWebGPUConformance` |

버전은 iOS(SPM)와 같은 git 태그를 쓴다. 배포 절차는 §7에 있다.

### 3-2. 등록

```kotlin
// Application.onCreate — 프로세스당 한 번
LynxEnv.inst().init(this, null, null, null, null)

// 페이지를 띄울 때
val runtime = LynxWebGPUContext()               // 실패하면 DawnBootstrapError — "이 기기에서는 쓸 수 없다"
val host = LynxWebGPUHost(context, runtime)     // 런타임은 앱이 넣는다

val builder = LynxViewBuilder()
LynxWebGPU.register(builder, host)              // NativeModules.WebGPU + <webgpu-canvas>
val lynxView = builder.build(context)
host.attach(lynxView)                           // 프레임 이벤트에 필요하다

// 페이지를 떠날 때 — 이 순서로
host.detach()                                   // 프레임 루프를 멈추고 GPU 객체를 버린다
lynxView.destroy()
runtime.close()                                 // 장치를 닫는다
```

`Android/app`의 `DemoActivity`가 이 모양 그대로다.

`runtime.close()` 뒤에 페이지가 보내는 호출은 앱이 막지 않아도 된다. `lynxView.destroy()`가 반환한
뒤에도 그 페이지의 JS 스레드는 잠시 더 돌면서 배치를 보낸다. 닫힌 런타임은 그 배치를 오류로 돌려보내고
장치를 건드리지 않는다. 다른 스레드에서 배치가 실행 중이면 `close()`가 그 배치가 끝날 때까지 기다린다
(§2-2).

엘리먼트의 props · 이벤트 · UI 메서드는 iOS와 같다(`docs/LYNX-INTEGRATION.md` §5): `canvas-id`,
`pixel-ratio`, `passthrough-touches`, `bindcanvasresize`, `getInfo()`.

### 3-3. 구성 변경 — 회전과 폴더블

Activity가 구성 변경을 직접 처리하면(`android:configChanges`) 페이지가 살아 있는 채로 캔버스 크기만
바뀐다. 씬은 처음부터 다시 시작하지 않고 이어서 그린다. 데모의 `DemoActivity`는 이렇게 선언한다.

```xml
android:configChanges="orientation|screenSize|smallestScreenSize|screenLayout|density|keyboardHidden"
```

폴더블을 접거나 펴면 `smallestScreenSize`가 바뀐다. 이것이 빠져 있으면 회전은 이어지는데 접을 때만
Activity가 재생성되어 씬이 처음부터 다시 뜬다. 두 화면의 밀도가 다른 기기에서는 `density`도 바뀐다.

선언하지 않아도 동작은 한다. Activity가 재생성될 때 `onDestroy`에서 런타임을 닫고 새 Activity가
새 런타임을 만든다. 어느 쪽이든 번들은 `context.getSize()`를 매 프레임 읽어야 한다
(`docs/JS-AUTHORING.md` §6).

화면이 바뀔 때 무슨 일이 있었는지는 Logcat의 `LynxWebGPU/Canvas` 태그에 남는다 — 등록, 서피스
연결·해제, 리사이즈(보류와 적용)가 크기와 함께 한 줄씩 찍힌다. Activity가 재생성됐다면
`LynxWebGPU/Device`의 "WebGPU context started"가 다시 나온다.

```zsh
adb logcat -s LynxWebGPU/Canvas LynxWebGPU/Device Dawn
```

## 4. 빌드와 테스트

```zsh
cd Android

# 계약 계층 — 호스트 JVM, 에뮬레이터 없이 몇 초 (262개)
./gradlew :LynxWebGPUCore:test

# 실제 런타임 — 에뮬레이터나 기기가 붙어 있어야 한다 (40개)
#   DawnConformanceTest   적합성 31검사 (iOS의 Metal · Dawn 런타임이 통과하는 것과 같은 검사)
#   DawnBackendSmokeTest  백엔드 동사를 직접 부르는 스모크 15개
#   LynxWebGPUContextTest 런타임 수명 3개 (닫힌 뒤에 온 배치를 돌려보내는지 포함)
#   DawnSpikeTest         바인딩에 대한 전제(오류 콜백이 동기로 온다 등)를 재는 1개
#   WebGPUCanvasCompositingTest  캔버스 뷰의 투명 합성이 alphaMode를 따르는지 6개 (Lynx 없이)
#   SharedTextureTest     importSharedTexture의 픽셀 6개 (premultiplied · 셰이더 읽기 · 리사이즈 · file:// 주소)
#   WGPUAndroidImageDecoderTest   플랫폼 디코더 5개 (줄여서 읽는 경로 포함)
#   WGPUAndroidAssetProviderTest  기본 에셋 공급자가 파일 주소를 읽는 법 3개
./gradlew :LynxWebGPU:connectedDebugAndroidTest
adb logcat -d -s WebGPUConformance          # 검사별 결과

# 데모 앱
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb shell am start -n org.lynxwebgpu.android.demo/.MainActivity                        # 씬 목록
adb shell am start -n org.lynxwebgpu.android.demo/.DemoActivity --es demo wgsl         # 바로 진입
adb shell am start -n org.lynxwebgpu.android.demo/.DemoActivity --es demo bundle --ez altMode true
adb shell am start -n org.lynxwebgpu.android.demo/.DemoActivity --es demo overlay      # 투명 합성
adb exec-out screencap -p > shot.png
```

- 데모 앱은 번들을 복사하지 않고 `iOS/Projects/WebGPUDemo/Resources`를 assets로 읽는다. 번들을 다시
  만들면(`cd Demo && npm run sync`) 앱만 다시 빌드하면 된다.
- 런타임 로그는 Logcat에 `LynxWebGPU/<분류>` 태그로 나온다 (`adb logcat | grep LynxWebGPU/`).
- **계측 테스트를 동시에 둘 돌리지 않는다.** 같은 테스트 패키지를 설치하므로 서로의 APK를 지운다.
  무선 디버깅에서는 같은 기기가 `adb devices`에 두 줄(IP · mDNS)로 잡히기도 한다. 그러면
  `connectedDebugAndroidTest`가 같은 기기에서 두 번 돈다. `ANDROID_SERIAL`로 하나만 고른다.
- 도구 버전: Gradle 9.5.0 · AGP 9.3.3 · Kotlin 2.2.10 · compileSdk 37 · minSdk 30 ·
  `androidx.webgpu` 1.0.0-alpha06 · Lynx 4.2.0. Gradle 데몬은 JDK 25를 쓴다(없으면 내려받는다).

### 검증된 범위

아래 표는 에뮬레이터(API 35, arm64, 16KB 페이지) 하나에서 쟀다. 이 에뮬레이터의 Vulkan은 **소프트웨어
래스터라이저(llvmpipe)**라서 정확성은 볼 수 있어도 성능은 볼 수 없다.

| 검증 | 결과 |
|---|---|
| Core 단위 테스트 | 205개 통과 |
| 적합성 스위트 | 31/31 통과 |
| 데모 씬 25개 | 21개 정상 · `msl`은 계약대로 거부 · 3개는 §5-2 (`overlay`는 이 표 이후에 더해졌다 — 아래 실기기 표) |
| 회전 · 폴더블 전환 | 폴더블 에뮬레이터(Pixel Fold 구성, 디스플레이 둘)에서 `cube` · `stencil` · `query` 씬으로 접기·펴기·회전·화면이 꺼진 채 전환을 반복 — 검증 오류 없이 이어서 그린다 |

실기기에서 확인한 것은 아래가 전부다 (Android 13, Adreno 619):

| 검증 | 결과 |
|---|---|
| 계측 테스트 | 25개 통과 (적합성 31/31 포함) |
| 투명 합성 (`overlay` 씬) | `premultiplied`에서 캔버스 아래 Lynx 뷰가 비쳐 보이고, `opaque`로 바꾸면 검게 덮이며(명세대로 알파를 무시), 다시 돌리면 비친다. 고치기 전에는 `premultiplied`도 검게 덮였다 |
| 다른 씬 | `scrollpass` · `triangle` — 오류 없이 그린다 (기본 `opaque`) |
| 큐 실행 (배치를 GPU 스레드에서) | `triangle` · `cube` · `readback` · `dynamic` · `bundle` · `particles` · `interactive` — 크래시·오류 로그 없이 그린다. `three`는 자체 검증 15/15(`compileAsync` · 버퍼/텍스처 리드백 포함) · 오류 0. `readback`(`mapAsync`)과 `dynamic`(`liveObjectCount`)은 60fps |
| 큐 실행의 효과 | Snapdragon 695, three.js 후처리 씬(배치 18개/프레임), 디버그 빌드, 해상도 절반: JS 쪽 벽시계 50.1 → 33.8ms(큐 실행) → 24.4ms(틱 단위로 넘기기), fps 19.9 → 23.6~28.2 → 30.2 → 36.0(보류된 틱을 다음 vsync에 다시 보내기 — 프레임의 약 2/3가 25ms 칸으로 옮겨 갔다). 원래 해상도에서는 GPU 한계로 fps는 18.4 → 18.6 그대로다 (`docs/ARCHITECTURE.md` §3) |

나머지 씬은 실기기에서 보지 않았고, 릴리스 빌드의 성능도 재지 않았다. 회전과 폴더블 전환도 에뮬레이터에서만 봤다 —
**큐 실행을 넣은 뒤에는 에뮬레이터에서도 다시 보지 않았다** (리사이즈를 큐가 빈 프레임 경계까지 미루는
경로가 새로 생겼다). 실기기 폴더블에서 "화면을 전환하면
캔버스가 비어 보인다"는 보고가 있었는데, 에뮬레이터에서는 같은 증상이 재현되지 않았다. 그때 찾아
고친 것은 크기 변화를 씬이 늦게 따라가던 문제(§3-3)이고, 보고된 증상의 원인이 그것인지는 실기기
로그로 확인해야 한다.

## 5. 알려진 한계

### 5-1. 타협한 자리

한계 때문에 택한 길이다. 각 자리의 코드 주석에 같은 내용이 있다.

| 자리 | 지금 | 근본 해결 |
|---|---|---|
| 캔버스 `alphaMode` (표면) | 표면이 지원한다고 보고한 모드가 아니면 표면의 첫 모드로 넘긴다. Android 표면은 흔히 `Inherit`만 보고하는데, 지원하지 않는 모드로 configure하면 Dawn이 거부하고 캔버스가 통째로 안 나온다. 적용된 모드는 `DawnWindowCanvas.appliedAlphaMode`에 남는다. **보이는 합성은 영향이 없다** — `Inherit`에서는 `Surface`를 받는 뷰가 정하고, 브리지가 요청한 모드로 `TextureView.isOpaque`를 맞춘다 (§2-3) | 없다. `Inherit`에서 뷰가 정하는 것이 플랫폼의 방식이다 |
| `colorSpace` · `toneMapping` | 적용하지 않고 `unsupported`를 한 번 낸다. 캔버스는 계속 그려진다 | 바인딩에서 색 관리는 표면 **생성** 옵션이다. configure 때 같은 창 위에 표면을 다시 만든다 |
| 네이티브 창 참조 | 표면을 만들 때마다 `ANativeWindow` 참조가 하나 샌다. 바인딩에 `ANativeWindow_release`에 해당하는 것이 없다 | 자체 JNI 함수 하나를 더한다 (모듈에 NDK 빌드가 생긴다) |
| `language: "msl"` | `unsupported`로 거부한다 | 없다. Metal 전용 op이고, 거부하는 것이 계약이다 (`docs/COMMAND-STREAM.md` §4-1) |
| 크기가 4의 배수가 아닌 버퍼의 끝 바이트 | `readBuffer`가 끝 `size % 4`바이트를 필요로 하면 validation 오류로 거부한다(나머지 범위는 읽힌다). Dawn은 버퍼 간 복사와 매핑을 4바이트 단위로만 한다 — 브라우저도 못 읽는다. iOS의 Dawn 런타임도 같고, Metal 런타임만 읽는다 | Dawn 버퍼를 4의 배수로 올려 만든다. 그 버퍼에서는 Dawn의 범위 검증이 최대 3바이트 느슨해지므로 와이어 크기 기준 검사를 백엔드에 다시 넣어야 한다 |
| `importSharedTexture`의 공유 범위 | 런타임(뷰) 하나 안에서만 나눠 쓴다. 뷰가 N개면 같은 이미지를 N번 디코드하고 GPU 메모리에 N벌 올린다. 런타임마다 Dawn 장치가 따로이고 텍스처는 장치에 속하기 때문이다 (§2-7). JS 계약과 번들은 iOS와 같다 | 장치 사이에서 메모리를 나눈다. `HardwareBuffer` 하나를 장치마다 텍스처로 들여오는 길이 바인딩에 있다(`GPUAndroidHardwareBufferUtil.createTexture`, 장치 기능 `SharedTextureMemoryAHardwareBuffer` · `SharedFenceSyncFD`). 장치 기능을 켜는 것, 제출마다 접근 구간을 여닫는 것(`beginAccess`/`endAccess`), 에뮬레이터가 지원하는지는 **확인하지 않았다** — 스파이크가 먼저다. 다른 길은 모든 런타임이 장치 하나를 쓰는 것인데, 실행 락 · 오류 스코프 · 장치 손실이 뷰끼리 묶인다 |

### 5-2. 에뮬레이터와 Lynx 쪽 문제

- **압축 텍스처(ASTC · BC · ETC2)를 만들면 장치를 잃는다.** 에뮬레이터의 어댑터가 세 기능을 다
  지원한다고 광고하는데, 텍스처를 만들면 드라이버가 실패하고 Dawn이 그것을 장치 손실로 올린다. 그 뒤
  모든 호출이 실패한다. `images` · `three` 씬이 여기 걸린다. 에뮬레이터의 한계로 보이지만 실기기로
  확인하지 못했다.
- **`threelab` 씬은 JS 엔진 안에서 죽는다.** 원인은 PrimJS(`libquick.so`)의 WeakMap 파이널라이저
  (`js_map_finalizer`)다. WeakMap이 해제될 때 앞 레코드의 값이 다음 레코드 키의 마지막 참조이면,
  그 값을 놓는 순간 키가 죽으면서 다음 레코드까지 해제된다. 순회는 이미 해제된 레코드로 넘어가
  널 포인터를 읽는다(use-after-free). 아래 스크립트가 같은 자리에서 죽는다.

  ```js
  var wm = new WeakMap(); var k1 = {};
  (function () { var k2 = {}; wm.set(k1, k2); wm.set(k2, 1) })();
  wm = null;   // k1이 살아 있는 채로 맵이 죽는다
  ```

  three.js에서는 컴퓨트용 NodeBuilder의 노드 캐시(`NodeCache.nodesData`)가 이 순서를 만든다.
  에뮬레이터만의 문제가 아니다. 실기기에서도 같은 스크립트가 죽는다. iOS(Lynx 4.0.0)의 PrimJS에도
  같은 버그가 있고, 같은 번들이 거기서 도는 것은 그 순서를 밟지 않아서일 뿐이다. upstream은
  `develop`의 `724bae9`(2026-11-25)까지 고치지 않았다. 레코드의 약한 참조를 먼저 전부 끊은 뒤에
  값을 놓도록 고친 4.2.1 빌드에서는 씬 전체가 그려진다(10/10). 그 빌드를 앱에 싣는 방법은 아직
  정하지 않았다.

## 6. op을 더할 때

`.claude/skills/webgpu-command/SKILL.md`의 순서에 Android 쪽 네 곳이 더해진다. 컴파일러가 누락을
잡아 주는 것은 iOS와 같다 — sealed 계층에 케이스를 더하면 엔진의 `when`이 깨지고, 인터페이스에
동사를 더하면 백엔드 둘(Dawn, 테스트용 가짜)이 깨진다.

1. `LynxWebGPUCore/…/WGPUCommands.kt` — 디코딩 클래스. **키 철자는 Swift에서 복사한다.**
2. `WGPUCommand.kt` — 케이스 + 디코더 분기 + `opName`. `WGPUCommandDecodeTests`의 픽스처도 한 줄.
3. `WGPUBackendEngine.kt` — `dispatch`에 케이스. 필요하면 `WGPUBackend.kt`에 동사.
4. `LynxWebGPU/…/dawn/DawnBackend.kt`와 테스트의 `FakeBackend.kt` — 동사 구현.

## 7. Maven Central 배포

태그를 push하면 GitHub Actions(`.github/workflows/android-publish.yml`)가 세 아티팩트를 올린다.
버전은 태그 이름 그대로다. iOS의 SPM 버전과 같은 번호로 나간다. 설정은 vanniktech
`gradle-maven-publish-plugin`이 맡고, 공통 POM 정보는 `Android/gradle.properties`에,
artifactId는 모듈마다의 `gradle.properties`에 있다.

**업로드는 VALIDATED에서 멈춘다** (`mavenCentralAutomaticPublishing=false`). Central에 공개된 버전은
지울 수도, 덮어쓸 수도 없다. 그래서 마지막 공개 단계는 사람이 한다. 워크플로가 끝나면
[Central Portal](https://central.sonatype.com/publishing/deployments)의 Deployments에서 내용을
확인하고 **Publish**를 누른다. 잘못 올렸으면 같은 화면에서 **Drop**하면 된다.

### 7-1. 처음 한 번 준비할 것

1. **네임스페이스 인증.** Central Portal에서 `social.xenon`(또는 `social.xenon.oss`)을 등록하고,
   안내하는 TXT 레코드를 `xenon.social` 도메인에 넣는다. 상위 네임스페이스를 인증하면 그 아래
   그룹(`social.xenon.oss.lynx-webgpu.android`)은 따로 인증하지 않아도 된다.
2. **Portal 사용자 토큰.** Portal의 Account → Generate User Token에서 만든다. 로그인 비밀번호가 아니다.
3. **서명 키.** GPG 키를 만들고 공개 키를 키 서버에 올린다. Central은 서명을 키 서버에서 찾아 검증한다.

   ```zsh
   gpg --quick-gen-key "Lynx-WebGPU Release <이메일>" ed25519 sign 3y
   gpg --keyserver keys.openpgp.org --send-keys <키 ID>
   gpg --armor --export-secret-keys <키 ID>   # → SIGNING_KEY 시크릿
   ```

4. **저장소 시크릿.** `xenonClient/Lynx-WebGPU`의 Settings → Secrets and variables → Actions에 넣는다.

   | 시크릿 | 값 |
   |---|---|
   | `MAVEN_CENTRAL_USERNAME` | Portal 사용자 토큰의 username |
   | `MAVEN_CENTRAL_PASSWORD` | Portal 사용자 토큰의 password |
   | `SIGNING_KEY` | ASCII armor로 내보낸 비밀 키 전체 |
   | `SIGNING_KEY_PASSWORD` | 그 키의 암호 |

### 7-2. 배포 전에 로컬에서 확인하기

Central에 올리기 전에 scratch 저장소로 똑같이 뽑아 볼 수 있다. 서명은 끈다.

```zsh
cd Android && ./gradlew publishToMavenLocal -Dmaven.repo.local=$PWD/../.tmp/m2 \
  -PVERSION_NAME=0.8.0-rc2 -PsignAllPublications=false
```

POM에 `org.lynxsdk.lynx`가 없는지 꼭 본다. Lynx는 `compileOnly`라 실리면 안 된다(§3-1).

### 7-3. 태그는 한 번만 push한다

워크플로는 태그 push마다 돈다. 이미 올린 버전의 태그를 옮겨 다시 push하면 같은 버전을 또
올린다. 앞의 것을 이미 Publish했으면 Central이 거부하고, 아직 안 했으면 같은 버전의 배포가 Portal에
둘 쌓인다. 태그를 옮기는 작업(문서 갱신 커밋 뒤로 `git tag -f`)은 push
**전에** 끝낸다. 올린 뒤에 고칠 것이 생기면 새 버전(`-rc3` 등)으로 다시 낸다.

### 7-4. 무엇을 검증하고 올리는가

워크플로는 올리기 전에 호스트 JVM 테스트만 돌린다(`:LynxWebGPUCore:test`,
`:LynxWebGPU:testDebugUnitTest`). 에뮬레이터가 필요한 계측 테스트(적합성 31검사 포함)는 CI에서
돌지 않는다. 태그를 찍기 전에 §4의 `connectedDebugAndroidTest`를 직접 돌린다.
