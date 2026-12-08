# Changelog

All notable changes to **Auto Spatializer** are documented in this file.
When cutting a release, move entries from `Unreleased` into a new `## [vX.Y.Z] - YYYY-MM-DD`
section in the final release commit; `.github/workflows/release.yml` publishes that section
as the GitHub Release notes.

## [Unreleased]

- Unified Material 3 Expressive dark spatial UI across Popup, On-Page Trigger, 3D Stage, XR Tab Viewer, and elevated WebXR dock.
- 90Hz WebXR GPU/CPU optimizations: zero-flush `<= 1080p` mip bypass, 8-tap JBU + 12-tap bg envelope, Layer-0 overhang RCAS bypass, CPU depth LUTs.
- Strict tear/silhouette anti-aliasing (`Objective Eval 97.8/100 A+`, `Visual Quality Eval 93.3/100 A`).
- Chrome Web Store ZIP compliance (`description <= 132 chars`, valid MV3 match patterns, zero sourcemaps, trimmed JSEP ORT runtime `~8.6 MB`, automated `verify:cws` gate).
- Added `.github/workflows/ci.yml` for push/PR lint, typecheck, unit tests, and CWS ZIP verification.

## [v0.0.3] - 2026-12-08

- Improved silhouette anti-aliasing, two-layer disocclusion inpainting, and live `< 1080p -> 1080p` GPU upscaling.
- Switched default live depth model to commercial-safe Depth Anything V2 Small (Apache-2.0) with stronger people/portrait 3D pop.

## [v0.0.2] - 2026-12-07

- Added signed CRX3 (`.crx`) packaging alongside `.zip` and `SHA256SUMS.txt` in GitHub Releases.

## [v0.0.1] - 2026-12-07

- Initial Manifest V3 2D-to-3D and 6DoF WebXR Chrome extension release.
