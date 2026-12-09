# Privacy Policy — Auto Spatializer

**Effective Date:** December 9, 2026

Auto Spatializer ("the Extension") is designed to convert 2D web videos, images, canvases, SVGs, and local media files into stereoscopic 3D and WebXR views **100% locally on your device**.

---

## 1. Data We Collect

**We do not collect, store, transmit, sell, or share any personal data, browsing history, media content, or usage telemetry.**

- No analytics, tracking pixels, crash reporters, or third-party SDKs are included.
- No video frames, images, audio streams, or depth maps ever leave your device.
- No user accounts or sign-ins are required.

---

## 2. Local Processing & Storage

All 2D-to-3D depth estimation, upscaling, and WebXR rendering run locally inside your browser using bundled ONNX Runtime Web (WebGPU / WebAssembly SIMD) and WebGL2 shaders:

- **Preferences (`chrome.storage.local`):** Stores only your local extension settings (such as selected depth model, depth relief, comfort mode, super-resolution mode, VR environment, preview mode, and last-seen release version).
- **Model Cache (`CacheStorage`):** Stores downloaded ONNX model weight files locally so they do not need to be re-downloaded. In Incognito mode, models are kept in memory only and discarded when the Incognito session closes.

---

## 3. Network Requests

The Extension makes network requests **only** in the following user-initiated cases:

1. **On-Demand Model Downloads:** When you first use a depth or super-resolution model, the Extension downloads the static binary `.onnx` model weights from Hugging Face (or a custom HTTPS/loopback URL you explicitly configure) and caches them locally.
2. **CORS-Restricted Image Reading:** When you explicitly click **3D WebXR** on a cross-origin webpage image whose pixels cannot be read directly into WebGL2, the Extension's background service worker fetches that image locally (`image/*` content types only, 15 MB limit, private/link-local/metadata IP ranges blocked) solely to feed pixels into the local WebGL2 renderer.
3. **Optional Local Scene Tuning (Off by Default):** If you explicitly enable optional local LLM scene tuning (e.g., local Ollama on `localhost` / `127.0.0.1`), only a sanitized media title string is sent to your configured endpoint—never images, video frames, or browsing URLs.

---

## 4. Chrome Permissions

- **`storage`:** Saves your local settings in `chrome.storage.local`.
- **`offscreen`:** Runs local ONNX Runtime Web depth/super-resolution inference inside a dedicated MV3 offscreen document (`offscreen.html`).
- **`activeTab`:** Supports visible-tab capture fallback (`captureVisibleTab`) for cross-origin media, audio focus muting while the XR viewer tab is active, and returning focus to the source tab on exit.
- **`tabCapture`:** User-initiated fallback ("Open in XR Tab") to render a cross-origin video tab locally into the Extension's `viewer.html` WebXR tab; the capture stream stops immediately when you exit.
- **Host permissions (`<all_urls>`):** Enables media detection across websites you visit and local pixel/model fetches strictly for user-initiated spatialization.

---

## 5. Chrome Web Store User Data Policy

The Extension's handling of information complies with the [Chrome Web Store User Data Policy](https://developer.chrome.com/docs/webstore/program-policies/privacy/), including the Limited Use requirements.

---

## 6. Contact & Updates

If you have privacy questions or concerns, please open an issue on the project repository:
https://github.com/utzcoz/auto-spatializer-extension/issues

Any material updates to this policy will be published in this file with an updated effective date.
