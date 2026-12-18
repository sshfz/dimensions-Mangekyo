# Live Cam

A browser based camera effect that uses hand tracking to outline an area between extended fingers. The enclosed area is posterized in red and black, with animated crows clipped inside it.

## Requirements

- Node.js and npm
- A camera
- A modern browser with camera access enabled

## Run locally

```bash
npm install
npm run dev
```

Open the local URL printed by Vite, usually `http://localhost:5173/`. Allow camera access when prompted. The camera requires a secure context such as `localhost`; opening `index.html` directly as a `file://` URL will not work correctly.

To create a production build:

```bash
npm run build
```

## Gestures

The app tracks up to two hands. At least three extended points across the hands form an enclosed area. Thumbs are optional and count when extended. With two fingers on each hand pointing in opposite vertical directions, the app detects the crossed pose and applies the effect to one side of the crossing.

The overlay shows live FPS, camera resolution, and the number of detected extended points. The red and black treatment and animated crows appear only inside the active area. The Sharingan image is included in the project but its popup is currently disabled.

## Project files

- `src/main.js` — camera startup, MediaPipe hand tracking, area detection, image effect, and crows
- `src/style.css` — centered camera frame and in-camera overlay styling
- `public/hand_landmarker.task` — hand landmark model
- `public/wasm/` — MediaPipe runtime files
- `public/Mangekyou_Sharingan_Itachi.svg.webp` — Sharingan image asset
