# Chrome Web Store — Privacy Practices & Permission Justifications

Copy-paste reference for the **Privacy practices** tab and **Account / Settings** page in the Chrome Web Store Developer Dashboard (verified against [`public/manifest.json`](../public/manifest.json) and [`src/background/service_worker.ts`](../src/background/service_worker.ts)).

---

## Single Purpose Description

> Convert 2D web videos, images, canvases, SVGs, and local media files into real-time stereoscopic 3D and WebXR views using on-device depth estimation and WebGL2 rendering without modifying host web pages.

---

## Permission Justifications

### `activeTab`
> Required when the user initiates 3D spatialization from the extension or on-page button so the extension can capture the visible viewport of the currently active tab (`chrome.tabs.captureVisibleTab`) as a fallback for cross-origin/CORS-protected media, manage tab audio muting while the XR viewer tab is active, and return focus to the source tab on exit.

### Host Permissions (`<all_urls>`)
> Required because users can spatialize 2D videos, images, canvases, and SVGs on any website they visit. The content script detects media elements across arbitrary web pages, and the background service worker fetches CORS-restricted image pixels (`image/*` only, size-capped, private/metadata IPs blocked) and downloads user-selected ONNX depth/super-resolution model weights on demand to cache locally in the browser.

### `offscreen`
> Required to host a dedicated Manifest V3 offscreen document (`offscreen.html`) that runs local ONNX Runtime Web (WebGPU / WebAssembly SIMD) depth estimation and optional super-resolution inference, plus local model caching (`CacheStorage`), since MV3 service workers do not support WebGPU/WebGL contexts or persistent WASM inference sessions.

### `storage`
> Required to persist user preferences locally via `chrome.storage.local` (selected depth model, 3D depth style/scale, comfort mode, super-resolution mode, VR environment, preview mode, on-page toggle, and last-seen release version for the popup "What's New" card). No data is synced or sent to external servers.

### `tabCapture`
> Required strictly as a user-initiated fallback ("Open in XR Tab") when a webpage's video stream is cross-origin/CORS-restricted and cannot be read directly into WebGL2. Using `chrome.tabCapture.getMediaStreamId`, the extension renders the active tab's video locally into its own `viewer.html` WebXR tab with audio focus sync and immediately releases the stream on exit.

---

## Remote Code & Data Usage Declarations

- **Are you using remote code?** Select **No, I am not using remote code**.
  - All JavaScript and ONNX Runtime WebAssembly binaries (`ort-wasm-simd-threaded.jsep.{mjs,wasm}`) are bundled inside the extension package. Only static binary ONNX model weights (`.onnx`) are fetched on demand and cached locally.
- **User data collection:** Leave all personal/user data collection categories **unchecked**.
  - All media frames, depth maps, and settings stay 100% on-device with zero analytics or telemetry.
- **Privacy policy URL:** `https://github.com/utzcoz/auto-spatializer-extension/blob/main/PRIVACY.md` (source: [`PRIVACY.md`](../PRIVACY.md)).
- **Developer Program Policies certifications:** Check all 3 certification boxes:
  - I do not sell or transfer user data to third parties, outside of the approved use cases.
  - I do not use or transfer user data for purposes that are unrelated to my item's single purpose.
  - I do not use or transfer user data to determine creditworthiness or for lending purposes.

---

## Publisher Contact Email (Account / Settings)

1. Open **Account** (or **Settings**) in the Chrome Web Store Developer Dashboard.
2. Enter your publisher **Contact email** and save.
3. Click **Verify email** and complete verification via the confirmation email before submitting for review.
