import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import './style.css';

const video = document.querySelector('#camera');
const canvas = document.querySelector('#output');
const ctx = canvas.getContext('2d');
const startButton = document.querySelector('#startButton');
const prompt = document.querySelector('#cameraPrompt');
const message = document.querySelector('#message');
const fpsMetric = document.querySelector('#fps');
const resolutionMetric = document.querySelector('#resolution');
const fingerCountMetric = document.querySelector('#fingerCount');

let landmarker;
let stream;
let running = false;
let lastVideoTime = -1;
let lastFilterTime = 0;
let detection;
let frame;
let wasFramed = false;
let crows = [];
let fpsWindowStart = 0;
let fpsFrameCount = 0;
const startingText = 'starting';
const tryAgainText = 'Try Again';
const openingCamText = 'Opening your live camera';

const filterCanvas = document.createElement('canvas');
filterCanvas.width = 480;
filterCanvas.height = 270;
const filterCtx = filterCanvas.getContext('2d', { willReadFrequently: true });

async function startCamera() {
  startButton.disabled = true;
  startButton.textContent = startingText;
  message.textContent = openingCamText;
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera API unavailable. Open this app at http://localhost:5173.');
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    video.srcObject = stream;
    await video.play();
    resolutionMetric.textContent = `${video.videoWidth}×${video.videoHeight}`;
    const vision = await FilesetResolver.forVisionTasks('/wasm');
    const options = {
      baseOptions: { modelAssetPath: '/hand_landmarker.task' }, runningMode: 'VIDEO', numHands: 2,
      minHandDetectionConfidence: .45, minHandPresenceConfidence: .4, minTrackingConfidence: .45,
    };
    try {
      landmarker = await HandLandmarker.createFromOptions(vision, { ...options, baseOptions: { ...options.baseOptions, delegate: 'GPU' } });
    } catch {
      landmarker = await HandLandmarker.createFromOptions(vision, options);
    }
    canvas.width = 960; canvas.height = 540;
    prompt.classList.add('hidden');
    running = true;
    requestAnimationFrame(render);
  } catch (error) {
    console.error(error);
    startButton.disabled = false;
    startButton.textContent = tryAgainText;
    prompt.classList.remove('hidden');
    if (error.name === 'NotAllowedError' || error.name === 'SecurityError') message.textContent = 'Allow camera access for localhost in your browser settings, then retry.';
    else if (error.name === 'NotFoundError') message.textContent = 'No camera found. Connect or enable a camera, then retry.';
    else message.textContent = `Camera could not start: ${error.message || error.name}. Reload and try again.`;
  }
}

function framePolygon(hands) {
  if (!hands?.length) return null;
  const handPoints = hands.map(hand => {
    const wrist = hand[0];
    const extendedTips = [8, 12, 16, 20].filter(tipIndex => {
      const pip = hand[tipIndex - 2], dip = hand[tipIndex - 1], tip = hand[tipIndex];
      const first = { x: dip.x - pip.x, y: dip.y - pip.y };
      const second = { x: tip.x - dip.x, y: tip.y - dip.y };
      const cosine = (first.x * second.x + first.y * second.y) /
        (Math.hypot(first.x, first.y) * Math.hypot(second.x, second.y) || 1);
      const wristToTip = Math.hypot(tip.x - wrist.x, tip.y - wrist.y);
      const wristToPip = Math.hypot(pip.x - wrist.x, pip.y - wrist.y);
      // The wrist-distance test is stable for fingers pointing away from the
      // palm; the joint-line test also catches fingers when the hand is turned.
      return wristToTip > wristToPip * .98 || (cosine > .1 && wristToTip > wristToPip * .85);
    });

    // The thumb is optional, but counts as a frame point when extended.
    const thumbBase = hand[2], thumbJoint = hand[3], thumbTip = hand[4];
    const thumbFirst = { x: thumbJoint.x - thumbBase.x, y: thumbJoint.y - thumbBase.y };
    const thumbSecond = { x: thumbTip.x - thumbJoint.x, y: thumbTip.y - thumbJoint.y };
    const thumbCosine = (thumbFirst.x * thumbSecond.x + thumbFirst.y * thumbSecond.y) /
      (Math.hypot(thumbFirst.x, thumbFirst.y) * Math.hypot(thumbSecond.x, thumbSecond.y) || 1);
    const thumbExtended = thumbCosine > .12 ||
      Math.hypot(thumbTip.x - wrist.x, thumbTip.y - wrist.y) > Math.hypot(thumbJoint.x - wrist.x, thumbJoint.y - wrist.y) * 1.12;
    if (thumbExtended) extendedTips.push(4);

   return extendedTips.map(tipIndex => ({
      x: hand[tipIndex].x * canvas.width,
      y: hand[tipIndex].y * canvas.height,
    }));
   })
   const points = handPoints.flat();
   fingerCountMetric.textContent = String(points.length);
   if (points.length < 3) return null;

  // When two pairs point in opposite vertical directions, treat the pose as
  // the crossed frame shown in the reference and transform only one triangle.
  if (handPoints.length === 2 && handPoints.every(pair => pair.length === 2)) {
    const [a, b] = handPoints;
    const directionA = a[1].y - a[0].y;
    const directionB = b[1].y - b[0].y;
    if (directionA * directionB < 0) {
      const leftPair = a[0].x < b[0].x ? a : b;
      const rightPair = leftPair === a ? b : a;
      const [leftTop, leftBottom] = [...leftPair].sort((p, q) => p.y - q.y);
      const [rightTop, rightBottom] = [...rightPair].sort((p, q) => p.y - q.y);
      const crossing = segmentIntersection(leftTop, rightBottom, leftBottom, rightTop);
      if (crossing) {
        return {
          polygon: [leftTop, rightBottom, leftBottom, rightTop],
          effectPolygon: [leftTop, leftBottom, crossing],
        };
      }
    }
  }

  const center = points.reduce((acc, p) => ({ x: acc.x + p.x / points.length, y: acc.y + p.y / points.length }), { x: 0, y: 0 });
  points.sort((a, b) => Math.atan2(a.y - center.y, a.x - center.x) - Math.atan2(b.y - center.y, b.x - center.x));
  const area = Math.abs(points.reduce((sum, p, i) => {
    const next = points[(i + 1) % points.length];
    return sum + p.x * next.y - next.x * p.y;
  }, 0)) / 2;
  return area > canvas.width * canvas.height * .001 ? { polygon: points, effectPolygon: points } : null;
}

function segmentIntersection(a, b, c, d) {
  const denominator = (a.x - b.x) * (c.y - d.y) - (a.y - b.y) * (c.x - d.x);
  if (Math.abs(denominator) < 1e-6) return null;
  const detAB = a.x * b.y - a.y * b.x;
  const detCD = c.x * d.y - c.y * d.x;
  return {
    x: (detAB * (c.x - d.x) - (a.x - b.x) * detCD) / denominator,
    y: (detAB * (c.y - d.y) - (a.y - b.y) * detCD) / denominator,
  };
}

function render(now) {
  if (!running) return;
  if (!fpsWindowStart) fpsWindowStart = now;
  fpsFrameCount++;
  if (now - fpsWindowStart >= 500) {
  fpsMetric.textContent = String(Math.round(fpsFrameCount * 1000 / (now - fpsWindowStart)));
   fpsFrameCount = 0;
   fpsWindowStart = now;
  }
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    detection = landmarker.detectForVideo(video, now);
  }
  ctx.save(); ctx.translate(canvas.width, 0); ctx.scale(-1, 1); ctx.drawImage(video, 0, 0, canvas.width, canvas.height); ctx.restore();
  const frameShape = framePolygon(detection?.landmarks);
  frame = frameShape?.polygon;
  if (frameShape) {
    if (!wasFramed) {
      crows = createCrows();
    }
    wasFramed = true;
    if (now - lastFilterTime > 85) {
      convertFrameToRedBlack();
      lastFilterTime = now;
    }
    drawConvertedArea(frameShape.effectPolygon);
    drawCrows(frameShape.effectPolygon, now);
    drawFrameEdge(frame);
  } else {
    wasFramed = false;
  }
  requestAnimationFrame(render);
}

function convertFrameToRedBlack() {
  const w = filterCanvas.width, h = filterCanvas.height;
  filterCtx.save(); filterCtx.translate(w, 0); filterCtx.scale(-1, 1); filterCtx.drawImage(video, 0, 0, w, h); filterCtx.restore();
  const image = filterCtx.getImageData(0, 0, w, h);
  const src = image.data;
  const luma = (x, y) => {
    const i = (y * w + x) * 4;
    return src[i] * .213 + src[i + 1] * .715 + src[i + 2] * .072;
  };
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = (y * w + x) * 4;
    const light = luma(x, y);
    const edge = Math.abs(luma(x + 1, y) - luma(x - 1, y)) + Math.abs(luma(x, y + 1) - luma(x, y - 1));
    let tone = Math.max(0, Math.min(1, (light - 24) / 185));
    tone = Math.round(tone * 5) / 5;
    if (edge > 62) tone *= .22;
    src[i] = Math.round(5 + tone * 245);
    src[i + 1] = Math.round(tone * 5);
    src[i + 2] = Math.round(tone * 9);
    src[i + 3] = 255;
  }
  filterCtx.putImageData(image, 0, 0);
}

function clipToFrame(poly) {
  ctx.beginPath(); poly.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)); ctx.closePath(); ctx.clip();
}

function drawConvertedArea(poly) {
  ctx.save(); clipToFrame(poly); ctx.drawImage(filterCanvas, 0, 0, canvas.width, canvas.height); ctx.restore();
}

function createCrows() {
  return Array.from({ length: 12 }, () => ({
    x: Math.random(),
    y: .08 + Math.random() * .84,
    size: .065 + Math.random() * .06,
    angle: (Math.random() - .5) * .55,
    speed: .07 + Math.random() * .1,
    direction: Math.random() < .5 ? -1 : 1,
    phase: Math.random() * Math.PI * 2,
  }));
}

function drawCrows(poly, now) {
  const xs = poly.map(p => p.x), ys = poly.map(p => p.y);
  const x = Math.min(...xs), y = Math.min(...ys), w = Math.max(...xs) - x, h = Math.max(...ys) - y;
  ctx.save(); clipToFrame(poly);
  for (const crow of crows) {
    const seconds = now / 1000;
    const phase = seconds * 8.5 + crow.phase;
    const nx = ((crow.x + seconds * crow.speed * crow.direction) % 1 + 1) % 1;
    const cx = x + nx * w;
    const cy = y + (crow.y + Math.sin(seconds * 1.8 + crow.phase) * .045) * h;
    const size = Math.max(10, Math.min(w, h) * crow.size);
    drawCrow(cx, cy, size, crow.angle + Math.sin(phase) * .09, Math.sin(phase), crow.direction);
  }
  ctx.restore();
}

function drawCrow(x, y, size, angle, flap, direction) {
  ctx.save(); ctx.translate(x, y); ctx.rotate(angle); ctx.scale(size * direction, size);
  ctx.fillStyle = '#030204';
  ctx.beginPath();
  ctx.moveTo(-.09, .04);
  ctx.quadraticCurveTo(-.27, -.15 - flap * .34, -.98, -.28 - flap * .62);
  ctx.quadraticCurveTo(-.69, -.28, -.24, -.08);
  ctx.quadraticCurveTo(-.13, -.19 - flap * .22, -.02, -.1);
  ctx.quadraticCurveTo(.28, -.16 - flap * .34, .96, -.3 - flap * .6);
  ctx.quadraticCurveTo(.63, -.13, .2, -.025);
  ctx.lineTo(.08, .12); ctx.lineTo(.45, .34); ctx.lineTo(.02, .22); ctx.lineTo(-.19, .38);
  ctx.lineTo(-.12, .12); ctx.quadraticCurveTo(-.37, .2, -.59, .28); ctx.quadraticCurveTo(-.36, .03, -.09, .04);
  ctx.closePath(); ctx.fill();
  ctx.beginPath(); ctx.ellipse(.15, -.005, .105, .07, -.1, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.moveTo(.22, -.02); ctx.lineTo(.39, .005); ctx.lineTo(.22, .025); ctx.closePath(); ctx.fill();
  ctx.restore();
}

function drawFrameEdge(poly) {
  ctx.save();
  ctx.beginPath(); poly.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)); ctx.closePath();
  ctx.strokeStyle = 'rgba(255, 32, 48, .9)'; ctx.lineWidth = 2; ctx.shadowColor = '#ff001f'; ctx.shadowBlur = 12; ctx.stroke();
  ctx.restore();
}

startButton.addEventListener('click', startCamera);
window.addEventListener('beforeunload', () => stream?.getTracks().forEach(track => track.stop()));
startCamera();
