import React, { useEffect, useRef, useState, useCallback } from 'react';
import { HandLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import { Camera, AlertCircle, RefreshCw, Sparkles, Hand, Terminal, Palette } from 'lucide-react';
import { Point, Stroke, Flower, FillPatch, EraseParticle, ColorOption, HandTrackingStatus } from '../types';

export const PALETTE_COLORS: ColorOption[] = [
  { id: 'lavender', name: 'Soft Lavender', hex: '#E6E6FA', glow: 'rgba(230, 230, 250, 0.9)' },
  { id: 'pink', name: 'Pastel Pink', hex: '#FFE0E3', glow: 'rgba(255, 224, 227, 0.9)' },
  { id: 'blue', name: 'Powder Blue', hex: '#B8E8EE', glow: 'rgba(184, 232, 238, 0.9)' },
  { id: 'mint', name: 'Mint Green', hex: '#D4F0DF', glow: 'rgba(212, 240, 223, 0.9)' },
  { id: 'cream', name: 'Warm Cream', hex: '#FBF9F1', glow: 'rgba(251, 249, 241, 0.9)' },
  { id: 'yellow', name: 'Golden Yellow', hex: '#FFE89C', glow: 'rgba(255, 232, 156, 0.9)' },
  { id: 'white', name: 'Pure White', hex: '#FFFFFF', glow: 'rgba(255, 255, 255, 0.9)' },
];

// Helper for exact object-cover coordinate mapping between video & canvas
function mapVideoToCanvas(
  normX: number,
  normY: number,
  videoWidth: number,
  videoHeight: number,
  canvasWidth: number,
  canvasHeight: number
): Point {
  if (!videoWidth || !videoHeight) {
    // Fallback if video metadata isn't ready
    return {
      x: (1 - normX) * canvasWidth,
      y: normY * canvasHeight,
    };
  }

  // Raw video normX [0,1] is left-to-right.
  // Visual video is mirrored with scaleX(-1), so raw video left (0) is screen right, raw video right (1) is screen left.
  const mirroredNormX = 1 - normX;

  const videoAspect = videoWidth / videoHeight;
  const canvasAspect = canvasWidth / canvasHeight;

  let canvasX = 0;
  let canvasY = 0;

  if (videoAspect > canvasAspect) {
    // Video is wider than canvas container -> scaled by height, cropped horizontally
    const renderedWidth = canvasHeight * videoAspect;
    const cropX = (renderedWidth - canvasWidth) / 2;
    canvasX = mirroredNormX * renderedWidth - cropX;
    canvasY = normY * canvasHeight;
  } else {
    // Video is taller than canvas container -> scaled by width, cropped vertically
    const renderedHeight = canvasWidth / videoAspect;
    const cropY = (renderedHeight - canvasHeight) / 2;
    canvasX = mirroredNormX * canvasWidth;
    canvasY = normY * renderedHeight - cropY;
  }

  return { x: canvasX, y: canvasY };
}

// Helper to check if the index finger is clearly extended
function checkIndexFingerExtended(landmarks: { x: number; y: number; z?: number }[]): {
  isExtended: boolean;
  ratio: number;
} {
  if (!landmarks || landmarks.length < 21) {
    return { isExtended: false, ratio: 0 };
  }

  const dist = (p1: any, p2: any) =>
    Math.hypot(p1.x - p2.x, p1.y - p2.y, (p1.z || 0) - (p2.z || 0));

  const wrist = landmarks[0];
  const indexMCP = landmarks[5];
  const indexPIP = landmarks[6];
  const indexDIP = landmarks[7];
  const indexTip = landmarks[8];

  const mcpToTip = dist(indexMCP, indexTip);
  const mcpToPip = dist(indexMCP, indexPIP);
  const pipToDip = dist(indexPIP, indexDIP);
  const dipToTip = dist(indexDIP, indexTip);
  const totalFingerLength = mcpToPip + pipToDip + dipToTip;

  if (totalFingerLength === 0) return { isExtended: false, ratio: 0 };

  const extensionRatio = mcpToTip / totalFingerLength;
  const wristToTip = dist(wrist, indexTip);
  const wristToMCP = dist(wrist, indexMCP);

  // Extended if tip is far from MCP relative to total length and further from wrist than MCP
  const isExtended = extensionRatio >= 0.74 && wristToTip > wristToMCP * 1.10;

  return { isExtended, ratio: extensionRatio };
}

// Helper to check if the right hand is making a thumb + index pinch
function checkRightHandPinch(
  landmarks: { x: number; y: number; z?: number }[],
  isCurrentlyPinching: boolean
): boolean {
  if (!landmarks || landmarks.length < 21) return false;

  const dist = (p1: any, p2: any) =>
    Math.hypot(p1.x - p2.x, p1.y - p2.y, (p1.z || 0) - (p2.z || 0));

  const wrist = landmarks[0];
  const middleMCP = landmarks[9];
  const thumbTip = landmarks[4];
  const indexTip = landmarks[8];

  const handScale = dist(wrist, middleMCP);
  if (handScale === 0) return false;

  const pinchDist = dist(thumbTip, indexTip);
  const pinchRatio = pinchDist / handScale;

  // Hysteresis:
  // Need ratio < 0.38 to enter pinch state
  // Stay in pinch state until ratio > 0.52
  if (isCurrentlyPinching) {
    return pinchRatio < 0.52;
  } else {
    return pinchRatio < 0.38;
  }
}

// Helper to check if the left hand is making an open palm gesture
function checkOpenPalm(landmarks: { x: number; y: number; z?: number }[]): boolean {
  if (!landmarks || landmarks.length < 21) return false;

  const dist = (p1: any, p2: any) =>
    Math.hypot(p1.x - p2.x, p1.y - p2.y, (p1.z || 0) - (p2.z || 0));

  const wrist = landmarks[0];
  const middleMCP = landmarks[9];
  const handScale = dist(wrist, middleMCP);
  if (handScale === 0) return false;

  // Check tips vs MCPs for Index (8 vs 5), Middle (12 vs 9), Ring (16 vs 13), Pinky (20 vs 17)
  const tips = [8, 12, 16, 20];
  const mcps = [5, 9, 13, 17];

  let extendedFingers = 0;
  for (let i = 0; i < 4; i++) {
    const tip = landmarks[tips[i]];
    const mcp = landmarks[mcps[i]];
    const tipWristDist = dist(wrist, tip);
    const mcpWristDist = dist(wrist, mcp);
    if (tipWristDist > mcpWristDist * 1.12 && dist(mcp, tip) > handScale * 0.45) {
      extendedFingers++;
    }
  }

  // Check thumb tip (4) distance from wrist
  const thumbTip = landmarks[4];
  const thumbExtended = dist(wrist, thumbTip) > handScale * 0.75;

  return extendedFingers >= 4 && thumbExtended;
}

// Helper to check if the right hand is making a closed fist gesture
function checkClosedFist(landmarks: { x: number; y: number; z?: number }[]): boolean {
  if (!landmarks || landmarks.length < 21) return false;

  const dist = (p1: any, p2: any) =>
    Math.hypot(p1.x - p2.x, p1.y - p2.y, (p1.z || 0) - (p2.z || 0));

  const wrist = landmarks[0];
  const middleMCP = landmarks[9];
  const handScale = dist(wrist, middleMCP);
  if (handScale === 0) return false;

  const tips = [8, 12, 16, 20];
  const mcps = [5, 9, 13, 17];

  let curledFingers = 0;
  for (let i = 0; i < 4; i++) {
    const tip = landmarks[tips[i]];
    const mcp = landmarks[mcps[i]];
    const tipWristDist = dist(wrist, tip);
    const mcpWristDist = dist(wrist, mcp);

    if (tipWristDist <= mcpWristDist * 1.15 || dist(mcp, tip) < handScale * 0.55) {
      curledFingers++;
    }
  }

  const thumbTip = landmarks[4];
  const thumbCurled = dist(thumbTip, middleMCP) < handScale * 1.0;

  return curledFingers >= 3 && thumbCurled;
}

// Canvas rendering helper for watercolor fill patches
function drawFillPatchOnCanvas(ctx: CanvasRenderingContext2D, fill: FillPatch, now: number) {
  const age = now - fill.createdAt;
  const rawProgress = Math.min(1, Math.max(0.01, age / 400));
  const scale = 1 - Math.pow(1 - rawProgress, 3);
  const radius = fill.maxRadius * scale;

  ctx.save();
  ctx.translate(fill.x, fill.y);

  ctx.fillStyle = fill.color;
  ctx.shadowColor = fill.color;
  ctx.shadowBlur = 18;

  // Layer 1: Soft translucent outer wash
  ctx.globalAlpha = 0.40 * Math.min(1, rawProgress * 1.5);
  ctx.beginPath();
  ctx.arc(0, 0, radius, 0, Math.PI * 2);
  ctx.fill();

  // Layer 2: Richer inner pigment core
  ctx.globalAlpha = 0.60 * Math.min(1, rawProgress * 1.5);
  ctx.beginPath();
  ctx.arc(0, 0, radius * 0.65, 0, Math.PI * 2);
  ctx.fill();

  // Layer 3: Subtle spreading shimmer while fill expands
  if (rawProgress < 1) {
    const shimmerAlpha = (1 - rawProgress) * 0.5;
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 1.2;
    ctx.globalAlpha = shimmerAlpha;
    ctx.shadowColor = '#FFE89C';
    ctx.shadowBlur = 10;
    ctx.beginPath();
    ctx.arc(0, 0, radius, 0, Math.PI * 2);
    ctx.stroke();
  }

  ctx.restore();
}

// Canvas rendering helper for hand-illustrated magical flowers
function drawFlowerOnCanvas(ctx: CanvasRenderingContext2D, flower: Flower, now: number) {
  const age = now - flower.createdAt;
  // Bloom scale animation: 0 -> 1 over 220ms
  const rawScale = Math.min(1, Math.max(0.01, age / 220));
  // Ease out cubic
  const scale = 1 - Math.pow(1 - rawScale, 3);

  const { x, y, color, size, rotation, petals, flowerType, hasLeaf, leafAngle } = flower;

  ctx.save();
  ctx.translate(x, y);
  ctx.scale(scale, scale);
  ctx.rotate(rotation);

  // Soft glowing leaf if present
  if (hasLeaf && leafAngle !== undefined) {
    ctx.save();
    ctx.rotate(leafAngle);
    ctx.beginPath();
    ctx.ellipse(size * 0.75, 0, size * 0.45, size * 0.22, Math.PI / 6, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(180, 235, 195, 0.45)';
    ctx.strokeStyle = 'rgba(212, 240, 223, 0.85)';
    ctx.lineWidth = 1;
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  // Draw Petals
  const angleStep = (Math.PI * 2) / petals;
  for (let i = 0; i < petals; i++) {
    const a = i * angleStep;
    ctx.save();
    ctx.rotate(a);

    ctx.beginPath();
    if (flowerType === 'blossom') {
      ctx.moveTo(0, 0);
      ctx.bezierCurveTo(-size * 0.35, -size * 0.5, -size * 0.4, -size * 1.1, 0, -size * 1.25);
      ctx.bezierCurveTo(size * 0.4, -size * 1.1, size * 0.35, -size * 0.5, 0, 0);
    } else if (flowerType === 'daisy') {
      ctx.ellipse(0, -size * 0.7, size * 0.22, size * 0.65, 0, 0, Math.PI * 2);
    } else {
      ctx.arc(0, -size * 0.55, size * 0.45, 0, Math.PI * 2);
    }

    // Soft colored translucent fill with petal glow
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.65;
    ctx.shadowColor = color;
    ctx.shadowBlur = 8;
    ctx.fill();

    // Crisp light outline for hand-illustrated look
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)';
    ctx.lineWidth = 1.1;
    ctx.globalAlpha = 0.9;
    ctx.stroke();

    ctx.restore();
  }

  // Soft glowing golden center (pistil)
  ctx.save();
  ctx.beginPath();
  ctx.arc(0, 0, size * 0.28, 0, Math.PI * 2);
  ctx.fillStyle = '#FFE89C';
  ctx.shadowColor = '#FFE89C';
  ctx.shadowBlur = 12;
  ctx.fill();

  ctx.beginPath();
  ctx.arc(0, 0, size * 0.14, 0, Math.PI * 2);
  ctx.fillStyle = '#FFFFFF';
  ctx.fill();
  ctx.restore();

  ctx.restore();
}

// Camera Pipeline: Clean Sharp Camera with Subtle Natural Ambient Face Brightness Enhancement
function renderProcessedCameraFrame(
  video: HTMLVideoElement,
  bgCanvas: HTMLCanvasElement
) {
  if (!video || !bgCanvas || video.videoWidth === 0 || video.videoHeight === 0) return;

  const width = bgCanvas.width;
  const height = bgCanvas.height;
  if (width === 0 || height === 0) return;

  const bgCtx = bgCanvas.getContext('2d');
  if (!bgCtx) return;

  bgCtx.save();
  bgCtx.clearRect(0, 0, width, height);

  // 1. Draw camera video completely sharp with subtle exposure & brightness enhancement
  // Gently lifts shadows & improves lighting while preserving natural skin texture & tone
  bgCtx.filter = 'brightness(1.06) contrast(1.02) saturate(1.02)';
  bgCtx.drawImage(video, 0, 0, width, height);
  bgCtx.filter = 'none';

  // 2. Soft, flattering ambient light highlight centered on face/subject area
  // Simulates soft natural room illumination coming from the environment
  const centerX = width * 0.5;
  const centerY = height * 0.42;
  const radius = Math.min(width, height) * 0.48;

  const ambientLight = bgCtx.createRadialGradient(
    centerX,
    centerY,
    10,
    centerX,
    centerY,
    radius
  );
  ambientLight.addColorStop(0, 'rgba(255, 248, 238, 0.08)');
  ambientLight.addColorStop(0.5, 'rgba(255, 245, 235, 0.03)');
  ambientLight.addColorStop(1, 'rgba(0, 0, 0, 0)');

  bgCtx.fillStyle = ambientLight;
  bgCtx.globalCompositeOperation = 'screen';
  bgCtx.fillRect(0, 0, width, height);

  bgCtx.restore();
}

function drawAnimePresentation(
  ctx: CanvasRenderingContext2D,
  canvas: HTMLCanvasElement,
  bounds: { minX: number; maxX: number; minY: number; maxY: number; width: number; height: number; centerX: number; centerY: number } | null,
  progress: number = 1
) {
  const now = performance.now();
  const cx = bounds ? bounds.centerX : canvas.width / 2;
  const cy = bounds ? bounds.centerY : canvas.height / 2;
  const w = bounds ? bounds.width + 70 : canvas.width * 0.7;
  const h = bounds ? bounds.height + 70 : canvas.height * 0.7;
  const alpha = Math.min(1, Math.max(0, progress));

  if (alpha <= 0) return;

  ctx.save();

  // 1. Dreamy Soft Pastel Atmospheric Radial Aura (Glow increases gradually)
  const grad = ctx.createRadialGradient(cx, cy, 15, cx, cy, Math.max(w, h) * 0.95);
  grad.addColorStop(0, `rgba(255, 238, 215, ${0.48 * alpha})`);
  grad.addColorStop(0.35, `rgba(245, 215, 255, ${0.30 * alpha})`);
  grad.addColorStop(0.70, `rgba(205, 225, 255, ${0.16 * alpha})`);
  grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // 2. Soft Painterly Color Enhancement & Soft Shading Overlay over Artwork Area
  ctx.save();
  const artW = bounds ? bounds.width + 40 : w;
  const artH = bounds ? bounds.height + 40 : h;
  const artGrad = ctx.createRadialGradient(cx, cy, 10, cx, cy, Math.max(artW, artH) * 0.65);
  artGrad.addColorStop(0, `rgba(255, 248, 225, ${0.24 * alpha})`);
  artGrad.addColorStop(0.5, `rgba(255, 220, 240, ${0.16 * alpha})`);
  artGrad.addColorStop(1, `rgba(220, 210, 255, ${0.08 * alpha})`);

  ctx.fillStyle = artGrad;
  ctx.beginPath();
  if (typeof (ctx as any).roundRect === 'function') {
    (ctx as any).roundRect(cx - artW / 2, cy - artH / 2, artW, artH, 24);
  } else {
    ctx.rect(cx - artW / 2, cy - artH / 2, artW, artH);
  }
  ctx.fill();
  ctx.restore();

  // 3. Delicate Luminous Outlines & Soft Highlights framing the existing artwork
  ctx.save();
  ctx.translate(cx, cy);
  const padW = Math.max(w, 130);
  const padH = Math.max(h, 130);

  // Translucent anime card backdrop
  ctx.beginPath();
  if (typeof (ctx as any).roundRect === 'function') {
    (ctx as any).roundRect(-padW / 2, -padH / 2, padW, padH, 26);
  } else {
    ctx.rect(-padW / 2, -padH / 2, padW, padH);
  }
  ctx.fillStyle = `rgba(255, 250, 246, ${0.05 * alpha})`;
  ctx.fill();

  // Double delicate pastel frame line
  ctx.beginPath();
  if (typeof (ctx as any).roundRect === 'function') {
    (ctx as any).roundRect(-padW / 2, -padH / 2, padW, padH, 26);
  } else {
    ctx.rect(-padW / 2, -padH / 2, padW, padH);
  }
  ctx.strokeStyle = `rgba(255, 225, 238, ${0.80 * alpha})`;
  ctx.lineWidth = 2.2;
  ctx.shadowColor = '#FFD1DC';
  ctx.shadowBlur = 26 * alpha;
  ctx.stroke();

  // Inner subtle gold dashed line
  ctx.beginPath();
  if (typeof (ctx as any).roundRect === 'function') {
    (ctx as any).roundRect(-padW / 2 + 7, -padH / 2 + 7, padW - 14, padH - 14, 22);
  } else {
    ctx.rect(-padW / 2 + 7, -padH / 2 + 7, padW - 14, padH - 14);
  }
  ctx.strokeStyle = `rgba(255, 225, 155, ${0.60 * alpha})`;
  ctx.lineWidth = 1.2;
  ctx.setLineDash([7, 7]);
  ctx.stroke();
  ctx.setLineDash([]);

  // 4. Floating Whimsical Particles & 4-point Anime Stars
  const starColors = ['#FFE4E1', '#FFF0F5', '#E6E6FA', '#FFF9C4', '#F0F8FF'];
  for (let i = 0; i < 8; i++) {
    const angle = (i * Math.PI) / 4 + now * 0.0004;
    const dist = Math.max(padW, padH) * 0.53 + Math.sin(now * 0.002 + i) * 6;
    const sx = Math.cos(angle) * dist;
    const sy = Math.sin(angle) * dist;
    const color = starColors[i % starColors.length];

    ctx.save();
    ctx.translate(sx, sy);
    ctx.fillStyle = color;
    ctx.globalAlpha = alpha;
    ctx.shadowColor = color;
    ctx.shadowBlur = 14 * alpha;

    ctx.beginPath();
    ctx.moveTo(0, -6);
    ctx.quadraticCurveTo(0, 0, 6, 0);
    ctx.quadraticCurveTo(0, 0, 0, 6);
    ctx.quadraticCurveTo(0, 0, -6, 0);
    ctx.quadraticCurveTo(0, 0, 0, -6);
    ctx.fill();
    ctx.restore();
  }

  ctx.restore();
  ctx.restore();
}

export function SketchVerse() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const bgCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  const ambientDustRef = useRef<{ id: string; x: number; y: number; vx: number; vy: number; size: number; opacity: number }[]>([]);

  const [status, setStatus] = useState<HandTrackingStatus>('initializing');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [handDetected, setHandDetected] = useState<boolean>(false);
  const [fingertipPos, setFingertipPos] = useState<Point | null>(null);
  const [strokeCount, setStrokeCount] = useState<number>(0);

  // Active color state
  const [activeColor, setActiveColor] = useState<string>('#FFFFFF');
  const activeColorRef = useRef<string>('#FFFFFF');

  // Left hand floating palette state
  const [leftHandDetected, setLeftHandDetected] = useState<boolean>(false);
  const [palettePos, setPalettePos] = useState<Point | null>(null);
  const [paletteOpacity, setPaletteOpacity] = useState<number>(0);
  const [hoveredColorId, setHoveredColorId] = useState<string | null>(null);
  const [hoverProgress, setHoverProgress] = useState<number>(0);

  // Left hand tracking refs
  const lastSmoothLeftPalmRef = useRef<Point | null>(null);
  const lastSmoothLeftTipRef = useRef<Point | null>(null);
  const lastLeftHandTimeRef = useRef<number>(0);
  const hoveredColorRef = useRef<string | null>(null);
  const hoverStartTimeRef = useRef<number>(0);
  const colorSelectionCooldownUntilRef = useRef<number>(0);

  // Toast notification for selected color
  const [colorToast, setColorToast] = useState<{
    text: string;
    hex: string;
    id: number;
  } | null>(null);

  useEffect(() => {
    if (colorToast) {
      const timer = setTimeout(() => {
        setColorToast(null);
      }, 1800);
      return () => clearTimeout(timer);
    }
  }, [colorToast]);

  // Debug stats HUD
  const [debugInfo, setDebugInfo] = useState<{
    fps: number;
    rightDetected: boolean;
    rightScore: number;
    leftDetected: boolean;
    leftScore: number;
    mode: 'IDLE' | 'DRAW' | 'FLOWER' | 'ERASE' | 'GRAB' | 'PALETTE';
    pinch: 'ON' | 'OFF';
    fist: 'CLOSED' | 'OPEN';
    indexExtended: boolean;
    target: 'ARTWORK' | 'OUTSIDE';
    videoRes: string;
    pos: string;
  }>({
    fps: 0,
    rightDetected: false,
    rightScore: 0,
    leftDetected: false,
    leftScore: 0,
    mode: 'IDLE',
    pinch: 'OFF',
    fist: 'OPEN',
    indexExtended: false,
    target: 'OUTSIDE',
    videoRes: '0x0',
    pos: 'N/A',
  });
  const [showDebugOverlay, setShowDebugOverlay] = useState<boolean>(false);

  // References for tracking state without re-render lag
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const animFrameIdRef = useRef<number | null>(null);
  const strokesRef = useRef<Stroke[]>([]);
  const currentStrokeRef = useRef<Stroke | null>(null);
  const lastPointRef = useRef<Point | null>(null);
  const lastRawRightPointRef = useRef<Point | null>(null);
  const lastSmoothRightPointRef = useRef<Point | null>(null);
  const smoothVelocityRef = useRef<number>(0);
  const streamRef = useRef<MediaStream | null>(null);

  // Flower Mode state & refs
  const [isFlowerMode, setIsFlowerMode] = useState<boolean>(false);
  const isFlowerModeRef = useRef<boolean>(false);
  const isPinchingRef = useRef<boolean>(false);
  const pinchFramesRef = useRef<number>(0);
  const rightPoseStateRef = useRef<'IDLE' | 'DRAW' | 'FLOWER' | 'ERASE'>('IDLE');
  const rightPendingPoseRef = useRef<'IDLE' | 'DRAW' | 'FLOWER' | 'ERASE'>('IDLE');
  const rightPendingFramesRef = useRef<number>(0);
  const flowersRef = useRef<Flower[]>([]);
  const lastFlowerPointRef = useRef<Point | null>(null);

  // Erase Mode state & refs
  const [isEraseMode, setIsEraseMode] = useState<boolean>(false);
  const isEraseModeRef = useRef<boolean>(false);
  const particlesRef = useRef<EraseParticle[]>([]);

  // Fill Mode state & refs
  const [isFillMode, setIsFillMode] = useState<boolean>(false);
  const isFillModeRef = useRef<boolean>(false);
  const fillsRef = useRef<FillPatch[]>([]);
  const leftPoseStateRef = useRef<'IDLE' | 'PALETTE' | 'FILL'>('IDLE');
  const leftPendingPoseRef = useRef<'IDLE' | 'PALETTE' | 'FILL'>('IDLE');
  const leftPendingFramesRef = useRef<number>(0);
  const fillDwellStartRef = useRef<number>(0);
  const fillDwellPosRef = useRef<Point | null>(null);
  const [fillProgress, setFillProgress] = useState<number>(0);
  const [fillDwellTipPos, setFillDwellTipPos] = useState<Point | null>(null);
  const hasFilledCurrentDwellRef = useRef<boolean>(false);

  // Magic Finish state & refs
  const [magicFinishPhase, setMagicFinishPhase] = useState<'idle' | 'finished_artwork' | 'animating' | 'finished' | 'anime_animating' | 'anime' | 'ANIME_PRESENTATION'>('idle');
  const [finishMessage, setFinishMessage] = useState<string>('');
  const [showCreateNewButton, setShowCreateNewButton] = useState<boolean>(false);
  const animeStartTimeRef = useRef<number>(0);
  const isMagicFinishedRef = useRef<boolean>(false);
  const finishSparklesRef = useRef<{ x: number; y: number; vx: number; vy: number; size: number; color: string; opacity: number; createdAt: number; maxAge: number }[]>([]);

  // Grab & Move Finished Artwork in Air refs
  const isGrabbingRef = useRef<boolean>(false);
  const lastGrabPosRef = useRef<Point | null>(null);
  const isHoveringArtworkRef = useRef<boolean>(false);
  const releaseGlowRef = useRef<{
    startTime: number;
    bounds: { minX: number; maxX: number; minY: number; maxY: number; width: number; height: number; centerX: number; centerY: number };
  } | null>(null);

  // Rotation & Resize Finished Artwork state & refs
  const isRotatingRef = useRef<boolean>(false);
  const isResizingRef = useRef<boolean>(false);
  const lastLeftPinchAngleRef = useRef<number | null>(null);
  const lastHandDistRef = useRef<number | null>(null);

  const [isGrabbing, setIsGrabbing] = useState<boolean>(false);
  const [isHoveringArtwork, setIsHoveringArtwork] = useState<boolean>(false);
  const [isRotating, setIsRotating] = useState<boolean>(false);
  const [isResizing, setIsResizing] = useState<boolean>(false);

  const getArtworkBounds = useCallback(() => {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    let count = 0;

    const allStrokes = [...strokesRef.current];
    if (currentStrokeRef.current && currentStrokeRef.current.points.length > 0) {
      allStrokes.push(currentStrokeRef.current);
    }

    allStrokes.forEach((stroke) => {
      stroke.points.forEach((p) => {
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.y > maxY) maxY = p.y;
        count++;
      });
    });

    flowersRef.current.forEach((flower) => {
      const r = flower.size;
      if (flower.x - r < minX) minX = flower.x - r;
      if (flower.x + r > maxX) maxX = flower.x + r;
      if (flower.y - r < minY) minY = flower.y - r;
      if (flower.y + r > maxY) maxY = flower.y + r;
      count++;
    });

    fillsRef.current.forEach((fill) => {
      const r = fill.maxRadius;
      if (fill.x - r < minX) minX = fill.x - r;
      if (fill.x + r > maxX) maxX = fill.x + r;
      if (fill.y - r < minY) minY = fill.y - r;
      if (fill.y + r > maxY) maxY = fill.y + r;
      count++;
    });

    if (count === 0 || minX === Infinity) return null;

    return {
      minX,
      maxX,
      minY,
      maxY,
      width: maxX - minX,
      height: maxY - minY,
      centerX: (minX + maxX) / 2,
      centerY: (minY + maxY) / 2,
    };
  }, []);

  const isPointOverArtwork = useCallback((pt: Point): boolean => {
    const bounds = getArtworkBounds();
    if (!bounds) return false;
    const padding = 35;
    return (
      pt.x >= bounds.minX - padding &&
      pt.x <= bounds.maxX + padding &&
      pt.y >= bounds.minY - padding &&
      pt.y <= bounds.maxY + padding
    );
  }, [getArtworkBounds]);

  const calculateFillRadius = useCallback((pt: Point): number => {
    const allStrokes = [...strokesRef.current];
    if (currentStrokeRef.current) allStrokes.push(currentStrokeRef.current);

    let minStrokeDist = Infinity;
    allStrokes.forEach((stroke) => {
      stroke.points.forEach((p) => {
        const d = Math.hypot(p.x - pt.x, p.y - pt.y);
        if (d < minStrokeDist) {
          minStrokeDist = d;
        }
      });
    });

    if (minStrokeDist === Infinity || minStrokeDist > 160) {
      return 75;
    }
    return Math.max(22, Math.min(140, minStrokeDist * 0.95));
  }, []);

  const spawnMagicDust = useCallback((x: number, y: number, color: string, count: number = 2) => {
    const now = performance.now();
    for (let i = 0; i < count; i++) {
      const angle = Math.random() * Math.PI * 2;
      const speed = Math.random() * 0.8 + 0.3;
      particlesRef.current.push({
        id: `dust-${now}-${Math.random()}`,
        x: x + (Math.random() - 0.5) * 6,
        y: y + (Math.random() - 0.5) * 6,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed - 0.4,
        color,
        size: Math.random() * 2 + 1,
        opacity: Math.random() * 0.6 + 0.3,
        createdAt: now,
        maxAge: Math.random() * 250 + 300,
      });
    }
    if (particlesRef.current.length > 100) {
      particlesRef.current = particlesRef.current.slice(-100);
    }
  }, []);

  const spawnFlower = useCallback((pt: Point) => {
    const newFlower: Flower = {
      id: `${Date.now()}-${Math.random()}`,
      x: pt.x,
      y: pt.y,
      color: activeColorRef.current,
      size: Math.floor(Math.random() * 8) + 17,
      rotation: Math.random() * Math.PI * 2,
      petals: Math.random() > 0.4 ? 5 : 6,
      flowerType: Math.random() < 0.35 ? 'classic' : Math.random() < 0.7 ? 'blossom' : 'daisy',
      createdAt: performance.now(),
      hasLeaf: Math.random() > 0.4,
      leafAngle: Math.random() * Math.PI * 2,
    };
    flowersRef.current.push(newFlower);

    // Spawn 2-3 tiny drifting flower petals/sparkles
    spawnMagicDust(pt.x, pt.y, activeColorRef.current, 2);
  }, [spawnMagicDust]);

  const spawnEraseParticles = useCallback((x: number, y: number, color: string = '#FFB7B2', count: number = 2) => {
    const now = performance.now();
    for (let i = 0; i < count; i++) {
      const angle = Math.random() * Math.PI * 2;
      const speed = Math.random() * 2.2 + 0.8;
      particlesRef.current.push({
        id: `${now}-${Math.random()}`,
        x: x + (Math.random() - 0.5) * 8,
        y: y + (Math.random() - 0.5) * 8,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed - 0.6,
        color,
        size: Math.random() * 3 + 2,
        opacity: Math.random() * 0.7 + 0.3,
        createdAt: now,
        maxAge: Math.random() * 200 + 350,
      });
    }
    if (particlesRef.current.length > 120) {
      particlesRef.current = particlesRef.current.slice(-120);
    }
  }, []);

  const performMagicalErase = useCallback((erasePt: Point, eraseRadius: number = 32) => {
    // 1. Erase points from strokesRef
    if (strokesRef.current.length > 0) {
      const newStrokes: Stroke[] = [];
      strokesRef.current.forEach((stroke) => {
        let currentSegment: Point[] = [];
        stroke.points.forEach((p) => {
          const dist = Math.hypot(p.x - erasePt.x, p.y - erasePt.y);
          if (dist <= eraseRadius) {
            if (Math.random() < 0.4) {
              spawnEraseParticles(p.x, p.y, stroke.color, 1);
            }
            if (currentSegment.length > 0) {
              newStrokes.push({ points: currentSegment, color: stroke.color, glowColor: stroke.glowColor });
              currentSegment = [];
            }
          } else {
            currentSegment.push(p);
          }
        });
        if (currentSegment.length > 0) {
          newStrokes.push({ points: currentSegment, color: stroke.color, glowColor: stroke.glowColor });
        }
      });
      strokesRef.current = newStrokes;
    }

    // 2. Erase flowers from flowersRef
    if (flowersRef.current.length > 0) {
      const remainingFlowers: Flower[] = [];
      flowersRef.current.forEach((flower) => {
        const dist = Math.hypot(flower.x - erasePt.x, flower.y - erasePt.y);
        if (dist <= eraseRadius + flower.size * 0.5) {
          spawnEraseParticles(flower.x, flower.y, flower.color, 6);
        } else {
          remainingFlowers.push(flower);
        }
      });
      flowersRef.current = remainingFlowers;
    }

    // 3. Erase fills from fillsRef
    if (fillsRef.current.length > 0) {
      const remainingFills: FillPatch[] = [];
      fillsRef.current.forEach((fill) => {
        const dist = Math.hypot(fill.x - erasePt.x, fill.y - erasePt.y);
        if (dist <= eraseRadius + fill.maxRadius * 0.5) {
          spawnEraseParticles(erasePt.x, erasePt.y, fill.color, 3);
          const newRadius = fill.maxRadius - 8;
          if (newRadius > 12) {
            remainingFills.push({ ...fill, maxRadius: newRadius });
          }
        } else {
          remainingFills.push(fill);
        }
      });
      fillsRef.current = remainingFills;
    }
  }, [spawnEraseParticles]);

  // FPS tracking refs
  const frameCountRef = useRef<number>(0);
  const lastFpsTimeRef = useRef<number>(performance.now());

  // Initialize MediaPipe HandLandmarker with fallback URLs and verbose logging
  useEffect(() => {
    let isMounted = true;

    async function initMediaPipe() {
      try {
        setStatus('initializing');
        console.log('[SketchVerse] Initializing MediaPipe HandLandmarker...');

        const wasmLocations = [
          'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm',
          'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm',
          'https://unpkg.com/@mediapipe/tasks-vision@0.10.18/wasm',
        ];

        let vision = null;
        let lastError: any = null;

        for (const wasmUrl of wasmLocations) {
          try {
            console.log(`[SketchVerse] Attempting to load WASM binaries from: ${wasmUrl}`);
            vision = await FilesetResolver.forVisionTasks(wasmUrl);
            if (vision) {
              console.log(`[SketchVerse] Successfully loaded vision WASM from: ${wasmUrl}`);
              break;
            }
          } catch (e) {
            console.warn(`[SketchVerse] WASM load failed for ${wasmUrl}:`, e);
            lastError = e;
          }
        }

        if (!vision) {
          throw new Error(
            `Failed to load MediaPipe vision assets. ${lastError?.message || 'Network error'}`
          );
        }

        if (!isMounted) return;

        console.log('[SketchVerse] Creating HandLandmarker model instance...');
        const handLandmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath:
              'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.65,
          minHandPresenceConfidence: 0.65,
          minTrackingConfidence: 0.65,
        });

        if (!isMounted) return;

        console.log('[SketchVerse] HandLandmarker model loaded successfully!');
        landmarkerRef.current = handLandmarker;
        setStatus('camera_permission');
      } catch (err: any) {
        console.error('[SketchVerse] MediaPipe initialization error:', err);
        if (isMounted) {
          setStatus('error');
          setErrorMessage(
            err?.message || 'Could not load hand tracking model. Please refresh and check your internet connection.'
          );
        }
      }
    }

    initMediaPipe();

    return () => {
      isMounted = false;
      if (landmarkerRef.current) {
        try {
          landmarkerRef.current.close();
        } catch (e) {
          // ignore cleanup errors
        }
      }
    };
  }, []);

  // Start Camera
  const startCamera = useCallback(async () => {
    try {
      console.log('[SketchVerse] ENABLE CAMERA clicked. Requesting webcam stream...');
      setErrorMessage(null);

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Camera API (navigator.mediaDevices.getUserMedia) is not supported in this browser environment.');
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false,
      });

      console.log('[SketchVerse] Camera stream acquired successfully:', stream.id);
      streamRef.current = stream;

      const video = videoRef.current;
      if (!video) {
        console.error('[SketchVerse] videoRef.current is null when starting camera!');
        setStatus('camera_denied');
        setErrorMessage('Video player element was not mounted.');
        return;
      }

      video.srcObject = stream;

      // Wait for loadedmetadata before attempting playback
      await new Promise<void>((resolve) => {
        if (video.readyState >= 1) {
          resolve();
        } else {
          video.onloadedmetadata = () => {
            console.log('[SketchVerse] Video metadata loaded:', video.videoWidth, 'x', video.videoHeight);
            resolve();
          };
        }
      });

      await video.play();
      console.log('[SketchVerse] Live camera playing. Camera ready!');
      setStatus('ready');
    } catch (err: any) {
      console.error('[SketchVerse] Camera request error:', err?.name, err?.message, err);
      setStatus('camera_denied');

      let userMsg = 'Camera access failed.';
      if (err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError') {
        userMsg = 'NotAllowedError: Camera permission was denied in browser settings.';
      } else if (err?.name === 'NotFoundError' || err?.name === 'DevicesNotFoundError') {
        userMsg = 'NotFoundError: No webcam device was found on this system.';
      } else if (err?.name === 'NotReadableError' || err?.name === 'TrackStartError') {
        userMsg = 'NotReadableError: Webcam is currently in use by another application or system process.';
      } else if (err?.name === 'SecurityError') {
        userMsg = 'SecurityError: Camera access restricted due to frame security origin policy.';
      } else {
        userMsg = `${err?.name || 'Error'}: ${err?.message || 'Could not start camera stream.'}`;
      }

      setErrorMessage(userMsg);
    }
  }, []);

  // Redraw canvas with all strokes + active fingertip marker
  const redrawCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Render watercolor fills FIRST (underneath strokes and flowers)
    if (fillsRef.current.length > 0) {
      const now = performance.now();
      ctx.save();
      fillsRef.current.forEach((fill) => {
        drawFillPatchOnCanvas(ctx, fill, now);
      });
      ctx.restore();
    }

    const allStrokes: Stroke[] = [...strokesRef.current];
    if (currentStrokeRef.current && currentStrokeRef.current.points.length > 0) {
      allStrokes.push(currentStrokeRef.current);
    }

    if (allStrokes.length > 0) {
      // Dreamy Sketch Verse stroke aesthetic with color support
      ctx.save();
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';

      allStrokes.forEach((stroke) => {
        const points = stroke.points;
        if (!points || points.length === 0) return;

        const strokeColor = stroke.color || '#FFFFFF';

        if (points.length < 2) {
          if (points.length === 1) {
            ctx.beginPath();
            ctx.arc(points[0].x, points[0].y, 3, 0, Math.PI * 2);
            ctx.fillStyle = strokeColor;
            ctx.shadowColor = strokeColor;
            ctx.shadowBlur = 10;
            ctx.fill();
          }
          return;
        }

        // Layer 1: Soft dreamy outer glow
        ctx.beginPath();
        ctx.moveTo(points[0].x, points[0].y);

        for (let i = 1; i < points.length - 1; i++) {
          const xc = (points[i].x + points[i + 1].x) / 2;
          const yc = (points[i].y + points[i + 1].y) / 2;
          ctx.quadraticCurveTo(points[i].x, points[i].y, xc, yc);
        }
        if (points.length > 1) {
          ctx.lineTo(points[points.length - 1].x, points[points.length - 1].y);
        }

        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 4.5;
        ctx.shadowColor = strokeColor;
        ctx.shadowBlur = 12;
        ctx.stroke();

        // Layer 2: Crisp glowing inner core
        ctx.beginPath();
        ctx.moveTo(points[0].x, points[0].y);

        for (let i = 1; i < points.length - 1; i++) {
          const xc = (points[i].x + points[i + 1].x) / 2;
          const yc = (points[i].y + points[i + 1].y) / 2;
          ctx.quadraticCurveTo(points[i].x, points[i].y, xc, yc);
        }
        if (points.length > 1) {
          ctx.lineTo(points[points.length - 1].x, points[points.length - 1].y);
        }

        ctx.strokeStyle = strokeColor === '#FFFFFF' ? '#FFFFFF' : 'rgba(255, 255, 255, 0.9)';
        ctx.lineWidth = 2.2;
        ctx.shadowColor = strokeColor;
        ctx.shadowBlur = 6;
        ctx.stroke();
      });

      ctx.restore();
    }

    // Render all created flowers
    if (flowersRef.current.length > 0) {
      const now = performance.now();
      ctx.save();
      flowersRef.current.forEach((flower) => {
        drawFlowerOnCanvas(ctx, flower, now);
      });
      ctx.restore();
    }

    // Render ambient fairy dust particles
    if (ambientDustRef.current.length > 0) {
      ctx.save();
      ambientDustRef.current = ambientDustRef.current.filter((d) => {
        d.x += d.vx;
        d.y += d.vy;
        if (d.y < -10 || d.x < -10 || d.x > canvas.width + 10) return false;

        ctx.fillStyle = '#FFE89C';
        ctx.globalAlpha = d.opacity;
        ctx.shadowColor = '#FFE89C';
        ctx.shadowBlur = 6;
        ctx.beginPath();
        ctx.arc(d.x, d.y, d.size, 0, Math.PI * 2);
        ctx.fill();

        return true;
      });
      ctx.restore();
    }

    if (ambientDustRef.current.length < 22 && Math.random() < 0.2) {
      ambientDustRef.current.push({
        id: `ambient-${Math.random()}`,
        x: Math.random() * canvas.width,
        y: canvas.height + 5,
        vx: (Math.random() - 0.5) * 0.4,
        vy: -(Math.random() * 0.4 + 0.2),
        size: Math.random() * 1.5 + 0.8,
        opacity: Math.random() * 0.25 + 0.12,
      });
    }

    // Render erase dissolve particles
    if (particlesRef.current.length > 0) {
      const now = performance.now();
      ctx.save();
      particlesRef.current = particlesRef.current.filter((p) => {
        const age = now - p.createdAt;
        if (age >= p.maxAge) return false;

        const progress = age / p.maxAge;
        const opacity = p.opacity * (1 - progress);

        ctx.fillStyle = p.color;
        ctx.globalAlpha = opacity;
        ctx.shadowColor = p.color;
        ctx.shadowBlur = 8;

        ctx.beginPath();
        ctx.arc(
          p.x + p.vx * (age / 16),
          p.y + p.vy * (age / 16),
          Math.max(0.5, p.size * (1 - progress * 0.4)),
          0,
          Math.PI * 2
        );
        ctx.fill();

        return true;
      });
      ctx.restore();
    }

    // Render Magic Finish floating sparkles & target outline
    if (isMagicFinishedRef.current) {
      const bounds = getArtworkBounds();
      if (bounds) {
        if (isHoveringArtworkRef.current || isGrabbingRef.current) {
          const pad = 24;
          const bx = bounds.minX - pad;
          const by = bounds.minY - pad;
          const bw = bounds.width + pad * 2;
          const bh = bounds.height + pad * 2;
          const rx = 20;

          ctx.save();
          ctx.beginPath();
          if (typeof ctx.roundRect === 'function') {
            ctx.roundRect(bx, by, bw, bh, rx);
          } else {
            ctx.rect(bx, by, bw, bh);
          }

          if (isRotatingRef.current) {
            ctx.strokeStyle = 'rgba(255, 235, 170, 0.9)';
            ctx.lineWidth = 2.4;
            ctx.shadowColor = 'rgba(255, 220, 130, 0.95)';
            ctx.shadowBlur = 25;
          } else if (isResizingRef.current) {
            ctx.strokeStyle = 'rgba(255, 225, 140, 0.9)';
            ctx.lineWidth = 2.5;
            ctx.shadowColor = 'rgba(255, 210, 110, 0.95)';
            ctx.shadowBlur = 28;
          } else if (isGrabbingRef.current) {
            ctx.strokeStyle = 'rgba(255, 225, 140, 0.85)';
            ctx.lineWidth = 2.2;
            ctx.shadowColor = 'rgba(255, 210, 110, 0.9)';
            ctx.shadowBlur = 22;
          } else {
            ctx.strokeStyle = 'rgba(255, 235, 180, 0.5)';
            ctx.lineWidth = 1.6;
            ctx.shadowColor = 'rgba(255, 220, 150, 0.65)';
            ctx.shadowBlur = 15;
          }
          ctx.stroke();

          ctx.fillStyle = isGrabbingRef.current
            ? 'rgba(255, 225, 140, 0.04)'
            : 'rgba(255, 235, 180, 0.02)';
          ctx.fill();
          ctx.restore();

          // Rotating tiny circular shimmer ring
          if (isRotatingRef.current) {
            const radius = Math.max(bounds.width, bounds.height) * 0.55 + 16;
            const now = performance.now();
            ctx.save();
            ctx.translate(bounds.centerX, bounds.centerY);
            ctx.rotate((now / 600) % (Math.PI * 2));
            ctx.beginPath();
            ctx.arc(0, 0, radius, 0, Math.PI * 2);
            ctx.strokeStyle = 'rgba(255, 235, 170, 0.8)';
            ctx.lineWidth = 2.0;
            ctx.setLineDash([8, 8]);
            ctx.shadowColor = 'rgba(255, 220, 130, 0.9)';
            ctx.shadowBlur = 18;
            ctx.stroke();
            ctx.restore();
          }
        }

        // Release Settle Glow Effect
        if (releaseGlowRef.current) {
          const now = performance.now();
          const age = now - releaseGlowRef.current.startTime;
          if (age < 600) {
            const progress = age / 600;
            const alpha = (1 - progress) * 0.65;
            const { bounds: gb } = releaseGlowRef.current;
            const pad = 24 + progress * 10;
            const bx = gb.minX - pad;
            const by = gb.minY - pad;
            const bw = gb.width + pad * 2;
            const bh = gb.height + pad * 2;

            ctx.save();
            ctx.beginPath();
            if (typeof ctx.roundRect === 'function') {
              ctx.roundRect(bx, by, bw, bh, 22);
            } else {
              ctx.rect(bx, by, bw, bh);
            }
            ctx.strokeStyle = `rgba(255, 225, 140, ${alpha})`;
            ctx.lineWidth = 2.0 * (1 - progress * 0.5);
            ctx.shadowColor = `rgba(255, 210, 110, ${alpha})`;
            ctx.shadowBlur = 24 * (1 - progress);
            ctx.stroke();
            ctx.restore();
          } else {
            releaseGlowRef.current = null;
          }
        }
      }
    }

    if (finishSparklesRef.current.length > 0) {
      const now = performance.now();
      ctx.save();
      finishSparklesRef.current = finishSparklesRef.current.filter((s) => {
        const age = now - s.createdAt;
        if (age >= s.maxAge) return false;

        const progress = age / s.maxAge;
        const opacity = s.opacity * (1 - Math.pow(progress, 2));

        ctx.fillStyle = s.color;
        ctx.globalAlpha = opacity;
        ctx.shadowColor = s.color;
        ctx.shadowBlur = 10;

        const curX = s.x + s.vx * (age / 16);
        const curY = s.y + s.vy * (age / 16);

        ctx.beginPath();
        ctx.arc(curX, curY, s.size, 0, Math.PI * 2);
        ctx.fill();

        return true;
      });
      ctx.restore();
    }

    // Render dreamy Anime Presentation overlay
    if (magicFinishPhase === 'ANIME_PRESENTATION' || magicFinishPhase === 'anime_animating') {
      const elapsed = performance.now() - animeStartTimeRef.current;
      const progress = Math.min(1, elapsed / 2600);
      const bounds = getArtworkBounds();
      drawAnimePresentation(ctx, canvas, bounds, progress);
    } else if (magicFinishPhase === 'anime') {
      const bounds = getArtworkBounds();
      drawAnimePresentation(ctx, canvas, bounds, 1);
    }

    // Draw active fingertip tracking circle directly on canvas as well for crisp sync
    if (lastPointRef.current) {
      const { x, y } = lastPointRef.current;
      const color = activeColorRef.current || '#FFFFFF';
      ctx.save();

      if (isMagicFinishedRef.current && (isHoveringArtworkRef.current || isGrabbingRef.current)) {
        // Floating indicator tag for Grab / Move / Rotate / Resize
        const labelText = isRotatingRef.current
          ? 'Rotate ✦'
          : isResizingRef.current
          ? 'Resize ✦'
          : isGrabbingRef.current
          ? 'Moving ✦'
          : 'Grab ✦';
        ctx.font = '500 11px system-ui, -apple-system, sans-serif';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';

        const textWidth = ctx.measureText(labelText).width;
        const tagX = x + 16;
        const tagY = y - 16;
        const padX = 7;

        ctx.fillStyle = 'rgba(12, 12, 20, 0.85)';
        ctx.strokeStyle = isGrabbingRef.current ? 'rgba(255, 220, 130, 0.75)' : 'rgba(255, 235, 180, 0.45)';
        ctx.lineWidth = 1;
        ctx.shadowColor = 'rgba(255, 220, 130, 0.5)';
        ctx.shadowBlur = 10;

        ctx.beginPath();
        if (typeof ctx.roundRect === 'function') {
          ctx.roundRect(tagX - padX, tagY - 10, textWidth + padX * 2, 20, 10);
        } else {
          ctx.rect(tagX - padX, tagY - 10, textWidth + padX * 2, 20);
        }
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = isGrabbingRef.current ? '#FFE082' : '#FFFFFF';
        ctx.shadowColor = isGrabbingRef.current ? '#FFE082' : '#FFFFFF';
        ctx.shadowBlur = 8;
        ctx.fillText(labelText, tagX, tagY);

        // Fingertip point
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fillStyle = '#FFE082';
        ctx.shadowColor = '#FFE082';
        ctx.shadowBlur = 10;
        ctx.fill();
      } else if (isEraseModeRef.current) {
        // Subtle translucent circular glow eraser indicator around fingertip
        ctx.beginPath();
        ctx.arc(x, y, 32, 0, Math.PI * 2);
        ctx.strokeStyle = '#FFB7B2';
        ctx.lineWidth = 1.8;
        ctx.shadowColor = '#FFB7B2';
        ctx.shadowBlur = 18;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(x, y, 32, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(255, 183, 178, 0.12)';
        ctx.fill();

        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fillStyle = '#FFFFFF';
        ctx.shadowColor = '#FFFFFF';
        ctx.shadowBlur = 8;
        ctx.fill();
      } else if (isFlowerModeRef.current) {
        // Glowing floral ring indicator when in Flower Mode
        ctx.beginPath();
        ctx.arc(x, y, 10, 0, Math.PI * 2);
        ctx.strokeStyle = '#FFE0E3';
        ctx.lineWidth = 2;
        ctx.shadowColor = '#FFE0E3';
        ctx.shadowBlur = 14;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fillStyle = '#FFFFFF';
        ctx.shadowColor = '#FFFFFF';
        ctx.shadowBlur = 8;
        ctx.fill();
      } else {
        // Outer glow ring
        ctx.beginPath();
        ctx.arc(x, y, 8, 0, Math.PI * 2);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.8;
        ctx.shadowColor = color;
        ctx.shadowBlur = 12;
        ctx.stroke();

        // Inner point
        ctx.beginPath();
        ctx.arc(x, y, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.shadowColor = color;
        ctx.shadowBlur = 6;
        ctx.fill();
      }
      ctx.restore();
    }
  }, []);

  // Resize canvas to match container size
  useEffect(() => {
    function handleResize() {
      if (containerRef.current && canvasRef.current) {
        const rect = containerRef.current.getBoundingClientRect();
        canvasRef.current.width = rect.width;
        canvasRef.current.height = rect.height;
        if (bgCanvasRef.current) {
          bgCanvasRef.current.width = rect.width;
          bgCanvasRef.current.height = rect.height;
        }
        redrawCanvas();
      }
    }

    handleResize();
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, [redrawCanvas]);

  // Main Detection Loop
  useEffect(() => {
    if (status !== 'ready') return;

    let lastVideoTime = -1;

    function detectFrame() {
      const video = videoRef.current;
      const landmarker = landmarkerRef.current;
      const canvas = canvasRef.current;

      if (
        video &&
        landmarker &&
        canvas &&
        video.readyState >= 2 &&
        !video.paused &&
        !video.ended
      ) {
        // Calculate FPS for debug
        frameCountRef.current++;
        const now = performance.now();
        if (now - lastFpsTimeRef.current >= 1000) {
          const calculatedFps = Math.round(
            (frameCountRef.current * 1000) / (now - lastFpsTimeRef.current)
          );
          frameCountRef.current = 0;
          lastFpsTimeRef.current = now;
          setDebugInfo((prev) => ({ ...prev, fps: calculatedFps }));
        }

        if (video.currentTime !== lastVideoTime) {
          lastVideoTime = video.currentTime;
          const startTimeMs = performance.now();
          const results = landmarker.detectForVideo(video, startTimeMs);

          // Render live camera frame with natural face brightness enhancement (no blur)
          if (bgCanvasRef.current) {
            const bgCanvas = bgCanvasRef.current;
            if (bgCanvas.width !== canvas.width || bgCanvas.height !== canvas.height) {
              bgCanvas.width = canvas.width;
              bgCanvas.height = canvas.height;
            }
            renderProcessedCameraFrame(video, bgCanvas);
          }

          let rightHandIndex = -1;
          let rightHandedness = 'None';
          let rightScore = 0;

          let leftHandIndex = -1;
          let leftHandedness = 'None';
          let leftScore = 0;

          if (results.landmarks && results.landmarks.length > 0 && results.handedness) {
            for (let i = 0; i < results.landmarks.length; i++) {
              const info = results.handedness[i]?.[0];
              const category = info?.categoryName;
              const score = info?.score ?? 0;

              // Strictly enforce handedness classification:
              // 'Right' hand -> ONLY used for drawing
              // 'Left' hand -> ONLY used for floating color palette selection
              if (category === 'Right' && score >= 0.45) {
                if (rightHandIndex === -1 || score > rightScore) {
                  rightHandIndex = i;
                  rightHandedness = 'Right';
                  rightScore = score;
                }
              } else if (category === 'Left' && score >= 0.45) {
                if (leftHandIndex === -1 || score > leftScore) {
                  leftHandIndex = i;
                  leftHandedness = 'Left';
                  leftScore = score;
                }
              }
            }
          }

          if (isMagicFinishedRef.current && !isGrabbingRef.current) {
            leftHandIndex = -1;
          }

          // --- PROCESS LEFT HAND (COLOUR PALETTE, FILL MODE & ARTWORK ROTATION / RESIZING) ---
          const nowTime = performance.now();

          if (isGrabbingRef.current) {
            // MANIPULATION MODE (RIGHT HAND IS ACTIVELY HOLDING FINISHED ARTWORK)
            // Temporarily suspend palette and fill interactions for left hand
            setPaletteOpacity(0);
            isFillModeRef.current = false;
            setIsFillMode(false);
            setFillProgress(0);
            setFillDwellTipPos(null);

            if (leftHandIndex !== -1) {
              const leftLandmarks = results.landmarks[leftHandIndex];
              const leftIndexTip = leftLandmarks[8];
              const leftWrist = leftLandmarks[0];
              const leftMiddleMCP = leftLandmarks[9];

              if (leftLandmarks && leftLandmarks.length >= 21) {
                const isLeftPinch = checkRightHandPinch(leftLandmarks, false);

                // Smooth left palm position
                const palmX = leftMiddleMCP ? (leftWrist.x + leftMiddleMCP.x) / 2 : leftWrist.x;
                const palmY = leftMiddleMCP ? (leftWrist.y + leftMiddleMCP.y) / 2 : leftWrist.y;
                const rawLeftPalm = mapVideoToCanvas(
                  palmX,
                  palmY,
                  video.videoWidth,
                  video.videoHeight,
                  canvas.width,
                  canvas.height
                );

                let smoothLeftPalm = rawLeftPalm;
                if (lastSmoothLeftPalmRef.current) {
                  const alpha = 0.25;
                  smoothLeftPalm = {
                    x: lastSmoothLeftPalmRef.current.x + (rawLeftPalm.x - lastSmoothLeftPalmRef.current.x) * alpha,
                    y: lastSmoothLeftPalmRef.current.y + (rawLeftPalm.y - lastSmoothLeftPalmRef.current.y) * alpha,
                  };
                }
                lastSmoothLeftPalmRef.current = smoothLeftPalm;

                // Smooth left tip position
                const tipX = leftIndexTip ? leftIndexTip.x : palmX;
                const tipY = leftIndexTip ? leftIndexTip.y : palmY;
                const rawLeftTip = mapVideoToCanvas(
                  tipX,
                  tipY,
                  video.videoWidth,
                  video.videoHeight,
                  canvas.width,
                  canvas.height
                );

                let smoothLeftTip = rawLeftTip;
                if (lastSmoothLeftTipRef.current) {
                  const alpha = 0.35;
                  smoothLeftTip = {
                    x: lastSmoothLeftTipRef.current.x + (rawLeftTip.x - lastSmoothLeftTipRef.current.x) * alpha,
                    y: lastSmoothLeftTipRef.current.y + (rawLeftTip.y - lastSmoothLeftTipRef.current.y) * alpha,
                  };
                }
                lastSmoothLeftTipRef.current = smoothLeftTip;

                // Center of artwork transformation
                const bounds = getArtworkBounds();
                const cx = bounds ? bounds.centerX : (lastGrabPosRef.current ? lastGrabPosRef.current.x : canvas.width / 2);
                const cy = bounds ? bounds.centerY : (lastGrabPosRef.current ? lastGrabPosRef.current.y : canvas.height / 2);

                if (isLeftPinch) {
                  // ROTATION MODE: Left pinch active while artwork grabbed
                  lastHandDistRef.current = null;
                  isResizingRef.current = false;
                  setIsResizing(false);

                  const currentAngle = Math.atan2(smoothLeftTip.y - cy, smoothLeftTip.x - cx);

                  if (lastLeftPinchAngleRef.current === null) {
                    lastLeftPinchAngleRef.current = currentAngle;
                    isRotatingRef.current = true;
                    setIsRotating(true);
                  } else {
                    let dTheta = currentAngle - lastLeftPinchAngleRef.current;
                    while (dTheta > Math.PI) dTheta -= Math.PI * 2;
                    while (dTheta < -Math.PI) dTheta += Math.PI * 2;

                    if (Math.abs(dTheta) < 1.0) {
                      const smoothDTheta = dTheta * 0.75;
                      const cos = Math.cos(smoothDTheta);
                      const sin = Math.sin(smoothDTheta);

                      strokesRef.current.forEach((stroke) => {
                        stroke.points.forEach((p) => {
                          const rx = p.x - cx;
                          const ry = p.y - cy;
                          p.x = cx + (rx * cos - ry * sin);
                          p.y = cy + (rx * sin + ry * cos);
                        });
                      });

                      flowersRef.current.forEach((flower) => {
                        const rx = flower.x - cx;
                        const ry = flower.y - cy;
                        flower.x = cx + (rx * cos - ry * sin);
                        flower.y = cy + (rx * sin + ry * cos);
                        flower.rotation = (flower.rotation || 0) + smoothDTheta;
                        if (flower.hasLeaf) {
                          flower.leafAngle = (flower.leafAngle || 0) + smoothDTheta;
                        }
                      });

                      fillsRef.current.forEach((fill) => {
                        const rx = fill.x - cx;
                        const ry = fill.y - cy;
                        fill.x = cx + (rx * cos - ry * sin);
                        fill.y = cy + (rx * sin + ry * cos);
                      });
                    }

                    lastLeftPinchAngleRef.current = currentAngle;
                    isRotatingRef.current = true;
                    setIsRotating(true);
                  }
                } else {
                  // RESIZE MODE: Left hand open/detected while artwork grabbed
                  lastLeftPinchAngleRef.current = null;
                  isRotatingRef.current = false;
                  setIsRotating(false);

                  const rightPos = lastGrabPosRef.current || { x: cx, y: cy };
                  const currentDist = Math.hypot(smoothLeftPalm.x - rightPos.x, smoothLeftPalm.y - rightPos.y);

                  if (lastHandDistRef.current === null) {
                    lastHandDistRef.current = currentDist;
                    isResizingRef.current = true;
                    setIsResizing(true);
                  } else {
                    if (lastHandDistRef.current > 15 && currentDist > 15) {
                      const rawScale = currentDist / lastHandDistRef.current;
                      if (rawScale > 0.6 && rawScale < 1.6) {
                        const smoothScale = 1 + (rawScale - 1) * 0.35;
                        const currentWidth = bounds ? bounds.width : 100;

                        let allowScale = true;
                        if (smoothScale < 1.0 && currentWidth < 35) allowScale = false;
                        if (smoothScale > 1.0 && currentWidth > canvas.width * 1.5) allowScale = false;

                        if (allowScale) {
                          strokesRef.current.forEach((s) => {
                            s.points.forEach((p) => {
                              p.x = cx + (p.x - cx) * smoothScale;
                              p.y = cy + (p.y - cy) * smoothScale;
                            });
                          });

                          flowersRef.current.forEach((f) => {
                            f.x = cx + (f.x - cx) * smoothScale;
                            f.y = cy + (f.y - cy) * smoothScale;
                            f.size = Math.max(6, Math.min(220, f.size * smoothScale));
                          });

                          fillsRef.current.forEach((f) => {
                            f.x = cx + (f.x - cx) * smoothScale;
                            f.y = cy + (f.y - cy) * smoothScale;
                            f.maxRadius = Math.max(8, Math.min(350, f.maxRadius * smoothScale));
                          });
                        }
                      }
                      lastHandDistRef.current = currentDist;
                      isResizingRef.current = true;
                      setIsResizing(true);
                    }
                  }
                }
              }
            } else {
              lastLeftPinchAngleRef.current = null;
              lastHandDistRef.current = null;
              isRotatingRef.current = false;
              setIsRotating(false);
              isResizingRef.current = false;
              setIsResizing(false);
            }
          } else {
            // CREATION MODE OR UNGRABBED: Reset manipulation states
            lastLeftPinchAngleRef.current = null;
            lastHandDistRef.current = null;
            isRotatingRef.current = false;
            setIsRotating(false);
            isResizingRef.current = false;
            setIsResizing(false);

            if (leftHandIndex !== -1) {
              const leftLandmarks = results.landmarks[leftHandIndex];
              const leftIndexTip = leftLandmarks[8];
              const leftWrist = leftLandmarks[0];
              const leftMiddleMCP = leftLandmarks[9];

              if (leftIndexTip && leftWrist) {
                const isOpenPalm = checkOpenPalm(leftLandmarks);
                const { isExtended: isLeftIndexExtended } = checkIndexFingerExtended(leftLandmarks);

                let rawLeftCandidate: 'IDLE' | 'PALETTE' | 'FILL' = 'IDLE';
                if (isOpenPalm) {
                  rawLeftCandidate = 'FILL';
                } else if (isLeftIndexExtended) {
                  rawLeftCandidate = 'PALETTE';
                } else {
                  rawLeftCandidate = 'IDLE';
                }

                // State machine for left hand pose with consecutive frame confirmation
                const currentLeftState = leftPoseStateRef.current;
                if (rawLeftCandidate === currentLeftState) {
                  leftPendingPoseRef.current = rawLeftCandidate;
                  leftPendingFramesRef.current = 0;
                } else {
                  if (rawLeftCandidate === leftPendingPoseRef.current) {
                    leftPendingFramesRef.current += 1;
                  } else {
                    leftPendingPoseRef.current = rawLeftCandidate;
                    leftPendingFramesRef.current = 1;
                  }

                  const requiredLeftFrames = rawLeftCandidate === 'FILL' ? 5 : 4;
                  if (leftPendingFramesRef.current >= requiredLeftFrames) {
                    const newLeftState = rawLeftCandidate;
                    leftPoseStateRef.current = newLeftState;
                    leftPendingFramesRef.current = 0;

                    if (newLeftState === 'FILL') {
                      isFillModeRef.current = true;
                      setIsFillMode(true);
                      hoveredColorRef.current = null;
                      setHoveredColorId(null);
                      setHoverProgress(0);
                      fillDwellStartRef.current = nowTime;
                      fillDwellPosRef.current = null;
                      hasFilledCurrentDwellRef.current = false;
                    } else {
                      isFillModeRef.current = false;
                      setIsFillMode(false);
                      setFillProgress(0);
                      setFillDwellTipPos(null);
                    }
                  }
                }

                const activeLeftState = leftPoseStateRef.current;

                // Anchor palette smoothly near left hand palm center
                const palmX = leftMiddleMCP ? (leftWrist.x + leftMiddleMCP.x) / 2 : leftWrist.x;
                const palmY = leftMiddleMCP ? (leftWrist.y + leftMiddleMCP.y) / 2 : leftWrist.y;

                const rawLeftPalm = mapVideoToCanvas(
                  palmX,
                  palmY,
                  video.videoWidth,
                  video.videoHeight,
                  canvas.width,
                  canvas.height
                );

                let smoothLeftPalm = rawLeftPalm;
                if (lastSmoothLeftPalmRef.current) {
                  const alpha = 0.18;
                  smoothLeftPalm = {
                    x: lastSmoothLeftPalmRef.current.x + (rawLeftPalm.x - lastSmoothLeftPalmRef.current.x) * alpha,
                    y: lastSmoothLeftPalmRef.current.y + (rawLeftPalm.y - lastSmoothLeftPalmRef.current.y) * alpha,
                  };
                }
                lastSmoothLeftPalmRef.current = smoothLeftPalm;

                const px = Math.max(130, Math.min(canvas.width - 130, smoothLeftPalm.x));
                const py = Math.max(110, Math.min(canvas.height - 110, smoothLeftPalm.y - 65));

                setLeftHandDetected(true);
                setPalettePos({ x: px, y: py });
                lastLeftHandTimeRef.current = nowTime;

                // Smooth left index fingertip position for palette selection / fill target
                const rawLeftTip = mapVideoToCanvas(
                  leftIndexTip.x,
                  leftIndexTip.y,
                  video.videoWidth,
                  video.videoHeight,
                  canvas.width,
                  canvas.height
                );

                let smoothLeftTip = rawLeftTip;
                if (lastSmoothLeftTipRef.current) {
                  const alpha = 0.35;
                  smoothLeftTip = {
                    x: lastSmoothLeftTipRef.current.x + (rawLeftTip.x - lastSmoothLeftTipRef.current.x) * alpha,
                    y: lastSmoothLeftTipRef.current.y + (rawLeftTip.y - lastSmoothLeftTipRef.current.y) * alpha,
                  };
                }
                lastSmoothLeftTipRef.current = smoothLeftTip;

                if (activeLeftState === 'FILL') {
                  // Pause palette selection during Fill Mode
                  setPaletteOpacity(0.25);
                  setHoveredColorId(null);
                  setHoverProgress(0);

                  // Fill Dwell Logic at left index fingertip
                  setFillDwellTipPos(smoothLeftTip);

                  if (!fillDwellPosRef.current) {
                    fillDwellPosRef.current = smoothLeftTip;
                    fillDwellStartRef.current = nowTime;
                    hasFilledCurrentDwellRef.current = false;
                  } else {
                    const distFromStart = Math.hypot(
                      smoothLeftTip.x - fillDwellPosRef.current.x,
                      smoothLeftTip.y - fillDwellPosRef.current.y
                    );

                    if (distFromStart > 18) {
                      fillDwellPosRef.current = smoothLeftTip;
                      fillDwellStartRef.current = nowTime;
                      hasFilledCurrentDwellRef.current = false;
                      setFillProgress(0);
                    } else {
                      const dwellDuration = nowTime - fillDwellStartRef.current;
                      const progress = Math.min(1.0, dwellDuration / 400);
                      setFillProgress(progress);

                      if (dwellDuration >= 400 && !hasFilledCurrentDwellRef.current) {
                        hasFilledCurrentDwellRef.current = true;

                        const fillRadius = calculateFillRadius(smoothLeftTip);
                        const newFill: FillPatch = {
                          id: `${Date.now()}-${Math.random()}`,
                          x: smoothLeftTip.x,
                          y: smoothLeftTip.y,
                          color: activeColorRef.current,
                          maxRadius: fillRadius,
                          createdAt: performance.now(),
                        };
                        fillsRef.current.push(newFill);

                        setColorToast({
                          text: 'Filled ✦',
                          hex: activeColorRef.current,
                          id: Date.now(),
                        });

                        // Exit Fill Mode after filling & return to normal interaction
                        leftPoseStateRef.current = 'IDLE';
                        isFillModeRef.current = false;
                        setIsFillMode(false);
                        setFillProgress(0);
                        setFillDwellTipPos(null);
                      }
                    }
                  }
                } else if (activeLeftState === 'PALETTE') {
                  setPaletteOpacity(1.0);
                  setFillProgress(0);
                  setFillDwellTipPos(null);

                  // Collision detection between left index fingertip and color bubbles
                  let candidateHover: string | null = null;
                  const arcRadius = 72;

                  PALETTE_COLORS.forEach((col, idx) => {
                    const angle = (idx - 3) * (Math.PI / 6.2) - Math.PI / 2;
                    const bx = px + arcRadius * Math.cos(angle);
                    const by = py + arcRadius * Math.sin(angle);

                    const dist = Math.hypot(smoothLeftTip.x - bx, smoothLeftTip.y - by);
                    const hitRadius = hoveredColorRef.current === col.id ? 38 : 32;
                    if (dist <= hitRadius) {
                      candidateHover = col.id;
                    }
                  });

                  // Dwell-to-Select Logic (400ms)
                  if (candidateHover) {
                    if (hoveredColorRef.current === candidateHover) {
                      const dwellTime = nowTime - hoverStartTimeRef.current;
                      const progress = Math.min(1.0, dwellTime / 400);
                      setHoverProgress(progress);

                      if (dwellTime >= 400 && nowTime > colorSelectionCooldownUntilRef.current) {
                        const selected = PALETTE_COLORS.find((c) => c.id === candidateHover);
                        if (selected) {
                          if (activeColorRef.current !== selected.hex) {
                            activeColorRef.current = selected.hex;
                            setActiveColor(selected.hex);
                            setColorToast({
                              text: `${selected.name} ✦`,
                              hex: selected.hex,
                              id: Date.now(),
                            });
                          }
                          colorSelectionCooldownUntilRef.current = nowTime + 600;
                        }
                      }
                    } else {
                      hoveredColorRef.current = candidateHover;
                      hoverStartTimeRef.current = nowTime;
                      setHoveredColorId(candidateHover);
                      setHoverProgress(0);
                    }
                  } else {
                    hoveredColorRef.current = null;
                    setHoveredColorId(null);
                    setHoverProgress(0);
                  }
                } else {
                  setPaletteOpacity(0.5);
                  setHoveredColorId(null);
                  setHoverProgress(0);
                  setFillProgress(0);
                  setFillDwellTipPos(null);
                }
              }
            } else {
              leftPoseStateRef.current = 'IDLE';
              leftPendingPoseRef.current = 'IDLE';
              leftPendingFramesRef.current = 0;
              isFillModeRef.current = false;
              setIsFillMode(false);
              setFillProgress(0);
              setFillDwellTipPos(null);

              const timeSinceLeftSeen = nowTime - lastLeftHandTimeRef.current;
              if (timeSinceLeftSeen > 600) {
                setLeftHandDetected(false);
                setPaletteOpacity(0);
                setPalettePos(null);
                setHoveredColorId(null);
                setHoverProgress(0);
                lastSmoothLeftPalmRef.current = null;
                lastSmoothLeftTipRef.current = null;
                hoveredColorRef.current = null;
              } else {
                const fadeAlpha = Math.max(0, 1 - timeSinceLeftSeen / 600);
                setPaletteOpacity(fadeAlpha);
                setHoveredColorId(null);
                setHoverProgress(0);
                hoveredColorRef.current = null;
              }
            }
          }

          // --- PROCESS RIGHT HAND (DRAWING, FLOWER MODE, ERASE MODE & GRAB FINISHED ARTWORK) ---
          let currentSmoothPt: Point | null = null;

          if (rightHandIndex !== -1) {
            const handLandmarks = results.landmarks[rightHandIndex];
            const indexTipLandmark = handLandmarks[8];
            const wristLandmark = handLandmarks[0];
            const middleMcpLandmark = handLandmarks[9];

            const { isExtended } = checkIndexFingerExtended(handLandmarks);
            const isRightOpenPalm = checkOpenPalm(handLandmarks);
            const wasPinching = rightPoseStateRef.current === 'FLOWER' || isPinchingRef.current;
            const isPinching = checkRightHandPinch(handLandmarks, wasPinching);
            const isClosedFist = checkClosedFist(handLandmarks);
            isPinchingRef.current = isPinching;

            // Stable hand-center / palm position calculation
            const palmX = middleMcpLandmark ? (wristLandmark.x + middleMcpLandmark.x) / 2 : wristLandmark.x;
            const palmY = middleMcpLandmark ? (wristLandmark.y + middleMcpLandmark.y) / 2 : wristLandmark.y;
            const rawPalmPt = mapVideoToCanvas(palmX, palmY, video.videoWidth, video.videoHeight, canvas.width, canvas.height);

            let smoothPalmPt = rawPalmPt;
            if (lastSmoothRightPointRef.current) {
              const alpha = 0.35;
              smoothPalmPt = {
                x: lastSmoothRightPointRef.current.x + (rawPalmPt.x - lastSmoothRightPointRef.current.x) * alpha,
                y: lastSmoothRightPointRef.current.y + (rawPalmPt.y - lastSmoothRightPointRef.current.y) * alpha,
              };
            }

            // Target detection: Is hand over finished artwork bounds?
            const isTargetingArtwork = isMagicFinishedRef.current ? isPointOverArtwork(smoothPalmPt) : false;

            // Raw pose candidate evaluation according to MODE
            let rawCandidate: 'IDLE' | 'DRAW' | 'FLOWER' | 'ERASE' | 'GRAB' = 'IDLE';

            if (isMagicFinishedRef.current) {
              // FINISHED ARTWORK MODE:
              if (magicFinishPhase === 'finished_artwork') {
                rawCandidate = 'IDLE'; // Strictly locked in FINISHED_ARTWORK_MODE
              } else if (isClosedFist && isTargetingArtwork) {
                rawCandidate = 'GRAB';
              } else {
                rawCandidate = 'IDLE'; // Closed fist away or open/index fingers -> IDLE
              }
            } else {
              // CREATION MODE:
              // Closed fist -> IDLE (NOTHING)
              if (isClosedFist) {
                rawCandidate = 'IDLE';
              } else if (isPinching) {
                rawCandidate = 'FLOWER';
              } else if (isRightOpenPalm) {
                rawCandidate = 'ERASE';
              } else if (isExtended) {
                rawCandidate = 'DRAW';
              } else {
                rawCandidate = 'IDLE';
              }
            }

            // Update hover state for target outline & "Grab ✦" hint tag
            if (isMagicFinishedRef.current) {
              const hovering = isTargetingArtwork || isGrabbingRef.current;
              isHoveringArtworkRef.current = hovering;
              setIsHoveringArtwork(hovering);
            }

            // Hysteresis & Consecutive Frame Confirmation State Machine
            const currentState = rightPoseStateRef.current;
            if (rawCandidate === currentState) {
              rightPendingPoseRef.current = rawCandidate;
              rightPendingFramesRef.current = 0;
            } else {
              if (rawCandidate === rightPendingPoseRef.current) {
                rightPendingFramesRef.current += 1;
              } else {
                rightPendingPoseRef.current = rawCandidate;
                rightPendingFramesRef.current = 1;
              }

              // Frame confirmation thresholds
              let requiredFrames = 3;
              if (rawCandidate === 'GRAB') requiredFrames = 3;
              else if (rawCandidate === 'FLOWER') requiredFrames = 3;
              else if (rawCandidate === 'ERASE') requiredFrames = 4;
              else if (rawCandidate === 'IDLE') requiredFrames = 3;
              else if (rawCandidate === 'DRAW') requiredFrames = 3;

              if (rightPendingFramesRef.current >= requiredFrames) {
                const oldState = rightPoseStateRef.current;
                const newState = rawCandidate;
                rightPoseStateRef.current = newState;
                rightPendingFramesRef.current = 0;

                // Handle State Transitions
                if (oldState === 'GRAB' && newState !== 'GRAB') {
                  if (isGrabbingRef.current) {
                    releaseGlowRef.current = {
                      startTime: performance.now(),
                      bounds: getArtworkBounds() || { minX: 0, maxX: 0, minY: 0, maxY: 0, width: 0, height: 0, centerX: 0, centerY: 0 },
                    };
                  }
                  isGrabbingRef.current = false;
                  lastGrabPosRef.current = null;
                  setIsGrabbing(false);
                }

                if (oldState === 'DRAW' && newState !== 'DRAW') {
                  if (currentStrokeRef.current && currentStrokeRef.current.points.length > 0) {
                    strokesRef.current.push(currentStrokeRef.current);
                    currentStrokeRef.current = null;
                    setStrokeCount((prev) => prev + 1);
                  }
                }

                if (oldState === 'FLOWER' && newState !== 'FLOWER') {
                  isFlowerModeRef.current = false;
                  setIsFlowerMode(false);
                  lastFlowerPointRef.current = null;
                }

                if (oldState === 'ERASE' && newState !== 'ERASE') {
                  isEraseModeRef.current = false;
                  setIsEraseMode(false);
                }

                if (newState === 'GRAB') {
                  isGrabbingRef.current = true;
                  setIsGrabbing(true);
                  lastGrabPosRef.current = smoothPalmPt;
                } else if (newState === 'FLOWER') {
                  if (currentStrokeRef.current && currentStrokeRef.current.points.length > 0) {
                    strokesRef.current.push(currentStrokeRef.current);
                    currentStrokeRef.current = null;
                    setStrokeCount((prev) => prev + 1);
                  }
                  isFlowerModeRef.current = true;
                  setIsFlowerMode(true);
                  isEraseModeRef.current = false;
                  setIsEraseMode(false);
                  lastFlowerPointRef.current = null;
                } else if (newState === 'ERASE') {
                  if (currentStrokeRef.current && currentStrokeRef.current.points.length > 0) {
                    strokesRef.current.push(currentStrokeRef.current);
                    currentStrokeRef.current = null;
                    setStrokeCount((prev) => prev + 1);
                  }
                  isFlowerModeRef.current = false;
                  setIsFlowerMode(false);
                  lastFlowerPointRef.current = null;
                  isEraseModeRef.current = true;
                  setIsEraseMode(true);
                  setColorToast({
                    text: 'Erase ✦',
                    hex: '#FFB7B2',
                    id: Date.now(),
                  });
                } else if (newState === 'DRAW') {
                  isFlowerModeRef.current = false;
                  setIsFlowerMode(false);
                  lastFlowerPointRef.current = null;
                  isEraseModeRef.current = false;
                  setIsEraseMode(false);
                } else if (newState === 'IDLE') {
                  isFlowerModeRef.current = false;
                  setIsFlowerMode(false);
                  lastFlowerPointRef.current = null;
                  isEraseModeRef.current = false;
                  setIsEraseMode(false);
                }
              }
            }

            const activeRightState = isFillModeRef.current ? 'IDLE' : rightPoseStateRef.current;

            if (activeRightState === 'GRAB' && isGrabbingRef.current) {
              setHandDetected(true);
              setFingertipPos(smoothPalmPt);
              currentSmoothPt = smoothPalmPt;

              if (lastGrabPosRef.current) {
                const dx = smoothPalmPt.x - lastGrabPosRef.current.x;
                const dy = smoothPalmPt.y - lastGrabPosRef.current.y;

                if (dx !== 0 || dy !== 0) {
                  strokesRef.current.forEach((stroke) => {
                    stroke.points.forEach((p) => {
                      p.x += dx;
                      p.y += dy;
                    });
                  });
                  flowersRef.current.forEach((flower) => {
                    flower.x += dx;
                    flower.y += dy;
                  });
                  fillsRef.current.forEach((fill) => {
                    fill.x += dx;
                    fill.y += dy;
                  });
                }
              }
              lastGrabPosRef.current = smoothPalmPt;
            } else if (indexTipLandmark && activeRightState !== 'IDLE') {
              const rawPoint = mapVideoToCanvas(
                indexTipLandmark.x,
                indexTipLandmark.y,
                video.videoWidth,
                video.videoHeight,
                canvas.width,
                canvas.height
              );

              let smoothPoint = rawPoint;

              if (lastSmoothRightPointRef.current && lastRawRightPointRef.current) {
                const distRaw = Math.hypot(
                  rawPoint.x - lastRawRightPointRef.current.x,
                  rawPoint.y - lastRawRightPointRef.current.y
                );

                if (distRaw > 75) {
                  if (currentStrokeRef.current && currentStrokeRef.current.points.length > 0) {
                    strokesRef.current.push(currentStrokeRef.current);
                    currentStrokeRef.current = null;
                    setStrokeCount((prev) => prev + 1);
                  }
                  lastRawRightPointRef.current = rawPoint;
                  lastSmoothRightPointRef.current = rawPoint;
                  smoothVelocityRef.current = 0;
                  smoothPoint = rawPoint;
                } else {
                  smoothVelocityRef.current = smoothVelocityRef.current * 0.55 + distRaw * 0.45;
                  const sv = smoothVelocityRef.current;
                  const alpha = Math.min(0.70, Math.max(0.20, 0.20 + (sv - 2.5) * 0.04));

                  smoothPoint = {
                    x: lastSmoothRightPointRef.current.x + (rawPoint.x - lastSmoothRightPointRef.current.x) * alpha,
                    y: lastSmoothRightPointRef.current.y + (rawPoint.y - lastSmoothRightPointRef.current.y) * alpha,
                  };
                }
              }

              lastRawRightPointRef.current = rawPoint;
              lastSmoothRightPointRef.current = smoothPoint;
              lastPointRef.current = smoothPoint;
              currentSmoothPt = smoothPoint;

              if (activeRightState === 'FLOWER') {
                setHandDetected(true);
                setFingertipPos(smoothPoint);

                if (!lastFlowerPointRef.current) {
                  lastFlowerPointRef.current = smoothPoint;
                } else {
                  const distFromLast = Math.hypot(
                    smoothPoint.x - lastFlowerPointRef.current.x,
                    smoothPoint.y - lastFlowerPointRef.current.y
                  );

                  if (distFromLast >= 24) {
                    spawnFlower(smoothPoint);
                    lastFlowerPointRef.current = smoothPoint;
                  }
                }
              } else if (activeRightState === 'ERASE') {
                setHandDetected(true);
                setFingertipPos(smoothPoint);

                performMagicalErase(smoothPoint, 32);
              } else if (activeRightState === 'DRAW') {
                setHandDetected(true);
                setFingertipPos(smoothPoint);

                if (currentStrokeRef.current && currentStrokeRef.current.points.length > 0) {
                  const pts = currentStrokeRef.current.points;
                  const lastStrokePt = pts[pts.length - 1];
                  const distFromLast = Math.hypot(
                    smoothPoint.x - lastStrokePt.x,
                    smoothPoint.y - lastStrokePt.y
                  );

                  if (distFromLast > 65) {
                    strokesRef.current.push(currentStrokeRef.current);
                    setStrokeCount((prev) => prev + 1);
                    currentStrokeRef.current = {
                      points: [smoothPoint],
                      color: activeColorRef.current,
                    };
                  } else if (distFromLast >= 1.8) {
                    if (distFromLast > 5.0) {
                      const steps = Math.min(6, Math.floor(distFromLast / 4.0));
                      for (let s = 1; s < steps; s++) {
                        const t = s / steps;
                        currentStrokeRef.current.points.push({
                          x: lastStrokePt.x + (smoothPoint.x - lastStrokePt.x) * t,
                          y: lastStrokePt.y + (smoothPoint.y - lastStrokePt.y) * t,
                        });
                      }
                    }
                    currentStrokeRef.current.points.push(smoothPoint);

                    if (Math.random() < 0.25) {
                      spawnMagicDust(smoothPoint.x, smoothPoint.y, activeColorRef.current, 1);
                    }
                  }
                } else {
                  currentStrokeRef.current = {
                    points: [smoothPoint],
                    color: activeColorRef.current,
                  };
                  if (Math.random() < 0.4) {
                    spawnMagicDust(smoothPoint.x, smoothPoint.y, activeColorRef.current, 1);
                  }
                }
              }
            } else {
              setHandDetected(false);
              setFingertipPos(null);
              if (currentStrokeRef.current && currentStrokeRef.current.points.length > 0) {
                strokesRef.current.push(currentStrokeRef.current);
                currentStrokeRef.current = null;
                setStrokeCount((prev) => prev + 1);
              }
            }
          } else {
            // Right hand lost -> transition to IDLE & release grab safely
            if (isGrabbingRef.current) {
              releaseGlowRef.current = {
                startTime: performance.now(),
                bounds: getArtworkBounds() || { minX: 0, maxX: 0, minY: 0, maxY: 0, width: 0, height: 0, centerX: 0, centerY: 0 },
              };
            }
            rightPoseStateRef.current = 'IDLE';
            rightPendingPoseRef.current = 'IDLE';
            rightPendingFramesRef.current = 0;
            isGrabbingRef.current = false;
            lastGrabPosRef.current = null;
            setIsGrabbing(false);
            setHandDetected(false);
            setFingertipPos(null);
            lastPointRef.current = null;
            lastRawRightPointRef.current = null;
            lastSmoothRightPointRef.current = null;
            smoothVelocityRef.current = 0;
            isPinchingRef.current = false;
            isFlowerModeRef.current = false;
            setIsFlowerMode(false);
            lastFlowerPointRef.current = null;
            isEraseModeRef.current = false;
            setIsEraseMode(false);

            if (currentStrokeRef.current && currentStrokeRef.current.points.length > 0) {
              strokesRef.current.push(currentStrokeRef.current);
              currentStrokeRef.current = null;
              setStrokeCount((prev) => prev + 1);
            }
          }

          const activeHandLandmarks = rightHandIndex !== -1 ? results.landmarks[rightHandIndex] : null;
          const currentFist = activeHandLandmarks ? checkClosedFist(activeHandLandmarks) : false;
          const currentExtended = activeHandLandmarks ? checkIndexFingerExtended(activeHandLandmarks).isExtended : false;

          setDebugInfo((prev) => ({
            ...prev,
            rightDetected: rightHandIndex !== -1,
            rightScore,
            leftDetected: leftHandIndex !== -1,
            leftScore,
            mode: isGrabbingRef.current ? 'GRAB' : rightPoseStateRef.current,
            pinch: (isPinchingRef.current || rightPoseStateRef.current === 'FLOWER') ? 'ON' : 'OFF',
            fist: currentFist ? 'CLOSED' : 'OPEN',
            indexExtended: currentExtended,
            target: isHoveringArtworkRef.current ? 'ARTWORK' : 'OUTSIDE',
            videoRes: `${video.videoWidth}x${video.videoHeight}`,
            pos: currentSmoothPt ? `(${Math.round(currentSmoothPt.x)}, ${Math.round(currentSmoothPt.y)})` : 'N/A',
          }));

          redrawCanvas();
        }
      }

      animFrameIdRef.current = requestAnimationFrame(detectFrame);
    };

    animFrameIdRef.current = requestAnimationFrame(detectFrame);

    return () => {
      if (animFrameIdRef.current) {
        cancelAnimationFrame(animFrameIdRef.current);
      }
    };
  }, [status, redrawCanvas]);

  // Clean up camera stream on unmount
  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  const handleClear = () => {
    strokesRef.current = [];
    flowersRef.current = [];
    fillsRef.current = [];
    particlesRef.current = [];
    finishSparklesRef.current = [];
    currentStrokeRef.current = null;
    lastRawRightPointRef.current = null;
    lastSmoothRightPointRef.current = null;
    smoothVelocityRef.current = 0;
    lastFlowerPointRef.current = null;
    isGrabbingRef.current = false;
    lastGrabPosRef.current = null;
    isHoveringArtworkRef.current = false;
    releaseGlowRef.current = null;
    isRotatingRef.current = false;
    isResizingRef.current = false;
    lastLeftPinchAngleRef.current = null;
    lastHandDistRef.current = null;
    setIsGrabbing(false);
    setIsHoveringArtwork(false);
    setIsRotating(false);
    setIsResizing(false);
    setStrokeCount(0);
    setMagicFinishPhase('idle');
    isMagicFinishedRef.current = false;
    redrawCanvas();
  };

  const handleFinish = () => {
    // Save active stroke if drawing
    if (currentStrokeRef.current && currentStrokeRef.current.points.length > 0) {
      strokesRef.current.push(currentStrokeRef.current);
      currentStrokeRef.current = null;
      setStrokeCount((prev) => prev + 1);
    }

    // Force exit active hand gesture modes
    isFlowerModeRef.current = false;
    setIsFlowerMode(false);
    isEraseModeRef.current = false;
    setIsEraseMode(false);
    isFillModeRef.current = false;
    setIsFillMode(false);

    // Freeze artwork & enter FINISHED_ARTWORK_MODE
    isMagicFinishedRef.current = true;
    setMagicFinishPhase('finished_artwork');
    setFinishMessage('Finished Artwork ✦');
  };

  const handleMagicFinish = () => {
    if (magicFinishPhase !== 'idle' && magicFinishPhase !== 'finished_artwork') return;

    // Save active stroke if drawing
    if (currentStrokeRef.current && currentStrokeRef.current.points.length > 0) {
      strokesRef.current.push(currentStrokeRef.current);
      currentStrokeRef.current = null;
      setStrokeCount((prev) => prev + 1);
    }

    // Force exit active hand gesture modes & release active grabs
    isFlowerModeRef.current = false;
    setIsFlowerMode(false);
    isEraseModeRef.current = false;
    setIsEraseMode(false);
    isFillModeRef.current = false;
    setIsFillMode(false);
    isGrabbingRef.current = false;
    isRotatingRef.current = false;
    isResizingRef.current = false;
    setIsGrabbing(false);

    // 1. Freeze artwork brief moment
    isMagicFinishedRef.current = true;
    setMagicFinishPhase('animating');
    setFinishMessage('');

    // 2. STROKE BEAUTIFICATION
    setTimeout(() => {
      // Gentle stroke refinement (Chaikin corner-cutting smoothing)
      strokesRef.current = strokesRef.current.map((stroke) => {
        if (stroke.points.length <= 2) return stroke;
        const newPts = [];
        newPts.push(stroke.points[0]);
        for (let i = 0; i < stroke.points.length - 1; i++) {
          const p0 = stroke.points[i];
          const p1 = stroke.points[i + 1];
          newPts.push({
            x: p0.x * 0.75 + p1.x * 0.25,
            y: p0.y * 0.75 + p1.y * 0.25,
          });
          newPts.push({
            x: p0.x * 0.25 + p1.x * 0.75,
            y: p0.y * 0.25 + p1.y * 0.75,
          });
        }
        newPts.push(stroke.points[stroke.points.length - 1]);
        return { ...stroke, points: newPts };
      });
      redrawCanvas();
    }, 250);

    // 3. MAGICAL GLOW & MESSAGES
    setTimeout(() => {
      const canvas = canvasRef.current;
      if (canvas) {
        const now = performance.now();
        const sparkles = [];
        const sparkleColors = ['#FFE082', '#FFF59D', '#F48FB1', '#E1BEE7', '#FFFFFF', '#FFF9C4'];
        for (let i = 0; i < 28; i++) {
          sparkles.push({
            x: Math.random() * canvas.width,
            y: canvas.height + Math.random() * 30,
            vx: (Math.random() - 0.5) * 1.0,
            vy: -(Math.random() * 1.2 + 0.6),
            size: Math.random() * 2.4 + 1.2,
            color: sparkleColors[Math.floor(Math.random() * sparkleColors.length)],
            opacity: Math.random() * 0.6 + 0.3,
            createdAt: now,
            maxAge: Math.random() * 3000 + 3000,
          });
        }
        finishSparklesRef.current = sparkles;
      }

      setFinishMessage('Great Work ✦');
    }, 1200);

    // 4. "Thinking of a new painting? ✨" -> Show "See the Magic ✦" button
    setTimeout(() => {
      setFinishMessage('Thinking of a new painting? ✨');
      setMagicFinishPhase('finished');
    }, 3200);
  };

  const handleSeeMagic = () => {
    animeStartTimeRef.current = performance.now();
    setMagicFinishPhase('ANIME_PRESENTATION');
    setFinishMessage('');
    setShowCreateNewButton(false);

    const canvas = canvasRef.current;
    if (canvas) {
      const now = performance.now();
      const sparkles = [];
      const sparkleColors = ['#FFE082', '#FFF59D', '#F48FB1', '#E1BEE7', '#FFFFFF', '#FFF9C4', '#D4F0FF'];
      const bounds = getArtworkBounds();
      const cx = bounds ? bounds.centerX : canvas.width / 2;
      const cy = bounds ? bounds.centerY : canvas.height / 2;

      for (let i = 0; i < 45; i++) {
        const angle = Math.random() * Math.PI * 2;
        const dist = Math.random() * 95 + 15;
        sparkles.push({
          x: cx + Math.cos(angle) * dist,
          y: cy + Math.sin(angle) * dist,
          vx: (Math.random() - 0.5) * 1.2,
          vy: -(Math.random() * 1.5 + 0.5),
          size: Math.random() * 2.8 + 1.2,
          color: sparkleColors[Math.floor(Math.random() * sparkleColors.length)],
          opacity: Math.random() * 0.7 + 0.3,
          createdAt: now,
          maxAge: Math.random() * 3000 + 2500,
        });
      }
      finishSparklesRef.current = sparkles;
    }

    const animateTransition = () => {
      const now = performance.now();
      const elapsed = now - animeStartTimeRef.current;
      const progress = Math.min(1, elapsed / 2600);

      redrawCanvas();

      if (progress < 1) {
        requestAnimationFrame(animateTransition);
      } else {
        setMagicFinishPhase('anime');
        setTimeout(() => {
          setShowCreateNewButton(true);
        }, 1800);
      }
    };

    requestAnimationFrame(animateTransition);
  };

  const handleCreateAgain = () => {
    strokesRef.current = [];
    flowersRef.current = [];
    fillsRef.current = [];
    particlesRef.current = [];
    finishSparklesRef.current = [];
    setStrokeCount(0);
    setFinishMessage('');
    setMagicFinishPhase('idle');
    setShowCreateNewButton(false);
    isMagicFinishedRef.current = false;
    isGrabbingRef.current = false;
    lastGrabPosRef.current = null;
    isHoveringArtworkRef.current = false;
    releaseGlowRef.current = null;
    isRotatingRef.current = false;
    isResizingRef.current = false;
    lastLeftPinchAngleRef.current = null;
    lastHandDistRef.current = null;
    setIsGrabbing(false);
    setIsHoveringArtwork(false);
    setIsRotating(false);
    setIsResizing(false);
    redrawCanvas();
  };

  return (
    <div className="bg-[#050507] text-[#E0E0E5] font-sans min-h-screen w-full flex flex-col items-center justify-between relative overflow-hidden select-none p-4 md:p-8">
      {/* Background Subtle Radial Glow */}
      <div
        className="absolute inset-0 opacity-20 pointer-events-none"
        style={{
          backgroundImage:
            'radial-gradient(circle at 50% 50%, #2A2A35 0%, transparent 70%)',
        }}
      />

      {/* Side Geometric Accent Lines */}
      <div className="absolute top-1/2 left-6 -translate-y-1/2 hidden md:flex flex-col gap-8 pointer-events-none z-10">
        <div className="w-[1px] h-32 bg-gradient-to-b from-transparent via-white/20 to-transparent" />
      </div>
      <div className="absolute top-1/2 right-6 -translate-y-1/2 hidden md:flex flex-col gap-8 pointer-events-none z-10">
        <div className="w-[1px] h-32 bg-gradient-to-b from-transparent via-white/20 to-transparent" />
      </div>

      {/* Top Header */}
      <header
        className={`z-20 w-full max-w-5xl px-4 md:px-8 py-4 flex justify-between items-center border-b border-white/5 transition-opacity duration-700 ${
          magicFinishPhase !== 'idle' ? 'opacity-40' : 'opacity-100'
        }`}
      >
        <div className="flex flex-col">
          <span className="text-[10px] tracking-[0.3em] uppercase opacity-40 mb-0.5">
            Experience
          </span>
          <span className="text-xl font-light tracking-[0.1em] text-white">
            SKETCH VERSE
          </span>
        </div>

        <div className="flex items-center gap-4 md:gap-6">
          {/* Active Color Badge */}
          <div className="flex items-center gap-2 px-2.5 py-1 rounded-full border border-white/10 bg-white/5">
            <span
              className="w-2.5 h-2.5 rounded-full border border-white/30 shadow-[0_0_8px_currentColor]"
              style={{ backgroundColor: activeColor, color: activeColor }}
            />
            <span className="text-[10px] tracking-widest uppercase opacity-80 font-mono">
              {PALETTE_COLORS.find((c) => c.hex === activeColor)?.name || 'White'}
            </span>
          </div>

          <div className="flex items-center gap-2">
            <div
              className={`w-2 h-2 rounded-full transition-all duration-500 ${
                status === 'ready'
                  ? 'bg-[#4CAF50] shadow-[0_0_8px_#4CAF50]'
                  : 'bg-amber-400 shadow-[0_0_8px_#FB8C00]'
              }`}
            />
            <span className="text-[10px] tracking-widest uppercase opacity-60 font-mono">
              {status === 'ready' ? 'Camera Active' : 'Camera Standby'}
            </span>
          </div>

          <div className="h-4 w-[1px] bg-white opacity-20" />

          <div className="flex items-center gap-2">
            <span className="text-[10px] tracking-widest uppercase opacity-60 font-mono">
              R: {debugInfo.rightDetected ? (debugInfo.mode === 'FLOWER' ? 'Flower Mode' : 'Drawing') : 'Idle'} | L: {isFillMode ? 'Fill Mode' : debugInfo.leftDetected ? 'Palette' : 'Idle'} | PINCH: {debugInfo.pinch}
            </span>
          </div>

          <button
            onClick={() => setShowDebugOverlay(!showDebugOverlay)}
            title="Toggle Debug Console Info"
            className={`p-1.5 rounded border border-white/10 text-[10px] font-mono transition-all duration-300 ${
              showDebugOverlay ? 'bg-white/20 text-white' : 'bg-white/5 opacity-50 hover:opacity-100'
            }`}
          >
            <Terminal className="w-3.5 h-3.5" />
          </button>

          <div className="flex items-center gap-2">
            <button
              onClick={handleFinish}
              disabled={magicFinishPhase === 'finished_artwork'}
              className={`px-3.5 py-1 rounded-full border text-[10px] font-mono tracking-widest uppercase flex items-center gap-1.5 transition-all duration-300 cursor-pointer ${
                magicFinishPhase === 'finished_artwork'
                  ? 'border-emerald-500/40 bg-emerald-500/20 text-emerald-200 shadow-[0_0_12px_rgba(16,185,129,0.3)]'
                  : 'border-amber-300/40 bg-gradient-to-r from-amber-500/20 via-purple-500/20 to-pink-500/20 hover:from-amber-500/35 hover:to-pink-500/35 text-amber-200 shadow-[0_0_15px_rgba(251,191,36,0.25)]'
              }`}
            >
              <Sparkles className="w-3.5 h-3.5 text-amber-300" />
              <span>{magicFinishPhase === 'finished_artwork' ? 'FINISHED ✦' : 'FINISH ✦'}</span>
            </button>

            {(strokeCount > 0 || flowersRef.current.length > 0 || fillsRef.current.length > 0 || magicFinishPhase === 'finished_artwork') && (
              <button
                onClick={handleClear}
                className="px-3 py-1 rounded-full border border-white/10 bg-white/5 hover:bg-white/15 transition-all duration-300 text-[10px] font-mono tracking-widest uppercase opacity-80 flex items-center gap-1.5 cursor-pointer text-white"
              >
                <RefreshCw className="w-3 h-3" />
                Clear
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Main Canvas Frame Area */}
      <main className="relative w-full max-w-4xl my-auto py-4 flex items-center justify-center z-10">
        <div
          ref={containerRef}
          className={`relative w-full aspect-[16/10] md:aspect-[16/9] rounded-2xl overflow-hidden bg-[#0A0A0F] flex items-center justify-center group transition-all duration-1000 ${
            magicFinishPhase !== 'idle'
              ? 'scale-[1.015] -translate-y-1 border border-amber-300/50 shadow-[0_0_90px_rgba(251,191,36,0.35),0_0_40px_rgba(236,72,153,0.25)]'
              : 'border border-white/10 shadow-[0_0_100px_rgba(0,0,0,0.6)]'
          }`}
        >
          {/* Webcam Live Feed (raw frame input for MediaPipe hand tracking) */}
          <video
            ref={videoRef}
            className="absolute inset-0 w-full h-full object-cover transform scale-x-[-1] opacity-0 pointer-events-none"
            playsInline
            muted
            autoPlay
          />

          {/* Processed Camera Feed (Real Person Segmentation + Background Soft Blur + Live Face Filter) */}
          <canvas
            ref={bgCanvasRef}
            className={`absolute inset-0 w-full h-full object-cover transform scale-x-[-1] transition-opacity duration-700 ${
              status === 'ready' ? 'opacity-95' : 'opacity-0 pointer-events-none'
            }`}
          />

          {/* Dreamy Camera Filter - Very light soft atmospheric background treatment */}
          {status === 'ready' && (
            <>
              {/* Subtle dark gradient overlay over live video for contrast */}
              <div className="absolute inset-0 bg-gradient-to-t from-[#050507]/50 via-transparent to-[#050507]/20 pointer-events-none z-[1]" />

              {/* Gentle dreamy atmospheric ambient glow */}
              <div
                className="absolute inset-0 pointer-events-none z-[2] transition-opacity duration-700 opacity-80"
                style={{
                  background:
                    'radial-gradient(ellipse at center, rgba(255, 235, 220, 0.03) 0%, rgba(20, 15, 30, 0.18) 70%, rgba(5, 5, 7, 0.35) 100%)',
                }}
              />

              {/* Soft pastel subtle warmth layer */}
              <div className="absolute inset-0 bg-gradient-to-tr from-amber-500/5 via-transparent to-pink-500/5 pointer-events-none mix-blend-soft-light z-[2]" />
            </>
          )}

          {/* Drawing Canvas Overlay */}
          <canvas
            ref={canvasRef}
            className={`absolute inset-0 z-20 w-full h-full cursor-crosshair transition-all duration-1000 ${
              magicFinishPhase !== 'idle' ? 'filter brightness-110 saturate-125 contrast-[1.05]' : ''
            }`}
          />

          {/* Floating Translucent Colour Palette (Left Hand Controlled) */}
          {leftHandDetected && palettePos && paletteOpacity > 0 && (
            <div
              className="absolute z-30 pointer-events-auto transition-opacity duration-300"
              style={{
                left: `${palettePos.x}px`,
                top: `${palettePos.y}px`,
                transform: 'translate(-50%, -50%)',
                opacity: paletteOpacity,
              }}
            >
              <div className="relative flex items-center justify-center">
                {/* Floating Soft Fairy Glow Base */}
                <div className="absolute w-44 h-44 rounded-full bg-white/5 blur-2xl animate-pulse pointer-events-none" />

                {/* Floating Center Badge */}
                <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 px-3 py-1.5 rounded-full bg-black/70 border border-white/20 backdrop-blur-md shadow-2xl pointer-events-none flex items-center gap-2 z-20">
                  <span
                    className="w-2.5 h-2.5 rounded-full animate-ping"
                    style={{ backgroundColor: activeColor }}
                  />
                  <span className="text-[10px] uppercase tracking-widest font-mono text-white/90 whitespace-nowrap">
                    {PALETTE_COLORS.find((c) => c.hex === activeColor)?.name || 'Color'}
                  </span>
                </div>

                {/* 7 Organic Colour Bubbles arranged in an arc */}
                {PALETTE_COLORS.map((col, idx) => {
                  const angle = (idx - 3) * (Math.PI / 6.2) - Math.PI / 2;
                  const radius = 72;
                  const bx = radius * Math.cos(angle);
                  const by = radius * Math.sin(angle);
                  const isHovered = hoveredColorId === col.id;
                  const isActive = activeColor === col.hex;

                  return (
                    <div
                      key={col.id}
                      className="absolute transition-all duration-200 transform -translate-x-1/2 -translate-y-1/2 cursor-pointer group"
                      style={{
                        left: `${bx}px`,
                        top: `${by}px`,
                      }}
                      onClick={() => {
                        activeColorRef.current = col.hex;
                        setActiveColor(col.hex);
                        setColorToast({
                          text: `${col.name} ✦`,
                          hex: col.hex,
                          id: Date.now(),
                        });
                      }}
                    >
                      {/* Hover Name Badge */}
                      {isHovered && (
                        <div
                          className="absolute -top-8 left-1/2 -translate-x-1/2 px-2.5 py-0.5 rounded-full bg-black/90 border border-white/30 text-[9px] font-mono text-white whitespace-nowrap shadow-xl backdrop-blur-md z-30 animate-fade-in"
                          style={{ borderColor: col.hex }}
                        >
                          {col.name}
                        </div>
                      )}

                      {/* Dwell Progress Ring around Hovered Bubble */}
                      {isHovered && hoverProgress > 0 && (
                        <div className="absolute -inset-1.5 pointer-events-none z-10">
                          <svg className="w-14 h-14 -rotate-90">
                            <circle
                              cx="28"
                              cy="28"
                              r="22"
                              fill="none"
                              stroke={col.hex}
                              strokeWidth="2.5"
                              strokeDasharray={138.2}
                              strokeDashoffset={138.2 * (1 - hoverProgress)}
                              strokeLinecap="round"
                              style={{
                                filter: `drop-shadow(0 0 6px ${col.hex})`,
                              }}
                            />
                          </svg>
                        </div>
                      )}

                      {/* Outer Fairy Halo Ring */}
                      <div
                        className={`w-11 h-11 rounded-full flex items-center justify-center transition-all duration-200 ${
                          isHovered
                            ? 'scale-125 ring-2 ring-white shadow-[0_0_24px_rgba(255,255,255,0.95)]'
                            : isActive
                            ? 'scale-110 ring-2 ring-white/80 shadow-[0_0_14px_rgba(255,255,255,0.6)]'
                            : 'scale-100 hover:scale-110 shadow-lg'
                        }`}
                        style={{
                          backgroundColor: `${col.hex}33`,
                          boxShadow: isHovered || isActive ? `0 0 22px ${col.glow}` : undefined,
                        }}
                      >
                        {/* Inner Color Bubble */}
                        <div
                          className="w-6.5 h-6.5 rounded-full transition-transform duration-200 border border-white/50"
                          style={{
                            backgroundColor: col.hex,
                            boxShadow: `0 0 10px ${col.hex}`,
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Color Selection Confirmation Toast */}
          {colorToast && (
            <div
              key={colorToast.id}
              className="absolute bottom-16 left-1/2 -translate-x-1/2 z-40 px-4 py-1.5 rounded-full border border-white/20 bg-black/80 backdrop-blur-md shadow-[0_0_25px_rgba(255,255,255,0.25)] flex items-center gap-2 animate-bounce text-xs font-mono tracking-widest uppercase"
              style={{ color: colorToast.hex }}
            >
              <Palette className="w-3.5 h-3.5" style={{ color: colorToast.hex }} />
              <span>{colorToast.text}</span>
            </div>
          )}

          {/* Floating Flower Mode Indicator near Right Fingertip */}
          {isFlowerMode && fingertipPos && (
            <div
              className="absolute z-30 transition-all duration-75 pointer-events-none transform -translate-x-1/2 -translate-y-10"
              style={{
                left: `${fingertipPos.x}px`,
                top: `${fingertipPos.y}px`,
              }}
            >
              <div className="px-2.5 py-1 rounded-full bg-pink-500/80 border border-white/40 text-white text-[10px] font-mono tracking-widest uppercase shadow-[0_0_15px_rgba(255,182,193,0.8)] backdrop-blur-md flex items-center gap-1.5 animate-pulse">
                <span>Flower ✦</span>
              </div>
            </div>
          )}

          {/* Floating Erase Mode Indicator near Right Fingertip */}
          {isEraseMode && fingertipPos && (
            <div
              className="absolute z-30 transition-all duration-75 pointer-events-none transform -translate-x-1/2 -translate-y-12"
              style={{
                left: `${fingertipPos.x}px`,
                top: `${fingertipPos.y}px`,
              }}
            >
              <div className="px-2.5 py-1 rounded-full bg-rose-600/80 border border-white/40 text-white text-[10px] font-mono tracking-widest uppercase shadow-[0_0_15px_rgba(255,183,178,0.8)] backdrop-blur-md flex items-center gap-1.5 animate-pulse">
                <span>Erase ✦</span>
              </div>
            </div>
          )}

          {/* Floating Fill Mode Indicator near Left Fingertip */}
          {isFillMode && fillDwellTipPos && (
            <div
              className="absolute z-30 transition-all duration-75 pointer-events-none transform -translate-x-1/2 -translate-y-10 flex flex-col items-center gap-1.5"
              style={{
                left: `${fillDwellTipPos.x}px`,
                top: `${fillDwellTipPos.y}px`,
              }}
            >
              <div className="px-2.5 py-1 rounded-full bg-purple-600/80 border border-white/40 text-white text-[10px] font-mono tracking-widest uppercase shadow-[0_0_15px_rgba(192,132,252,0.8)] backdrop-blur-md flex items-center gap-1.5 animate-pulse">
                <span>Fill ✦</span>
              </div>
              {/* 400ms Dwell Progress Circle */}
              {fillProgress > 0 && (
                <div className="w-9 h-9 rounded-full border border-purple-300/40 bg-purple-500/10 backdrop-blur-sm relative flex items-center justify-center">
                  <svg className="w-full h-full -rotate-90">
                    <circle
                      cx="18"
                      cy="18"
                      r="14"
                      className="stroke-purple-300/30"
                      strokeWidth="2.5"
                      fill="transparent"
                    />
                    <circle
                      cx="18"
                      cy="18"
                      r="14"
                      className="stroke-purple-200"
                      strokeWidth="2.5"
                      fill="transparent"
                      strokeDasharray={2 * Math.PI * 14}
                      strokeDashoffset={2 * Math.PI * 14 * (1 - fillProgress)}
                      strokeLinecap="round"
                    />
                  </svg>
                </div>
              )}
            </div>
          )}

          {/* Small Debug Label for Right Hand Gesture State */}
          <div className="absolute top-5 left-5 z-30 px-3 py-1.5 rounded-xl border border-amber-300/30 bg-black/80 backdrop-blur-md text-[10px] font-mono text-amber-200 shadow-md pointer-events-none flex flex-col gap-0.5">
            <div className="flex items-center gap-1.5">
              <span className="text-white/60 font-medium">RIGHT HAND STATE:</span>
              <span className="font-bold text-amber-300 tracking-wider">
                {debugInfo.mode === 'FLOWER' ? 'FLOWER' : debugInfo.mode === 'DRAW' ? 'DRAW' : 'IDLE'}
              </span>
            </div>
            <div className="flex items-center gap-2 text-[9px] text-white/70">
              <span>PINCH: <span className={debugInfo.pinch === 'ON' ? 'text-pink-300 font-bold' : 'text-gray-400'}>{debugInfo.pinch === 'ON' ? 'YES' : 'NO'}</span></span>
              <span>INDEX: <span className={debugInfo.indexExtended ? 'text-emerald-300 font-bold' : 'text-gray-400'}>{debugInfo.indexExtended ? 'EXTENDED' : 'NOT EXTENDED'}</span></span>
            </div>
          </div>

          {/* Floating Status Indicator */}
          <div className="absolute top-5 right-5 z-30 px-3.5 py-1.5 rounded-full border border-white/10 bg-black/60 backdrop-blur-md flex items-center gap-2 shadow-lg">
            <span
              className={`w-2 h-2 rounded-full ${
                status === 'ready'
                  ? handDetected
                    ? 'bg-[#4CAF50] shadow-[0_0_8px_#4CAF50] animate-pulse'
                    : 'bg-[#4CAF50] shadow-[0_0_8px_#4CAF50]'
                  : 'bg-amber-400 shadow-[0_0_8px_#FB8C00]'
              }`}
            />
            <span className="text-[10px] uppercase tracking-wider font-mono text-white/90">
              {status === 'ready'
                ? handDetected
                  ? 'Hand detected'
                  : 'Camera ready'
                : status === 'camera_permission'
                ? 'Camera access needed'
                : status === 'initializing'
                ? 'Initializing...'
                : 'Camera error'}
            </span>
          </div>

          {/* Debug Console Overlay (Requirement 8) */}
          {showDebugOverlay && (
            <div className="absolute top-14 left-5 z-30 p-3.5 rounded-xl border border-white/15 bg-black/85 backdrop-blur-md text-[11px] font-mono text-emerald-400 space-y-1.5 pointer-events-none shadow-2xl">
              <div className="font-semibold text-white/90 border-b border-white/10 pb-1 mb-1 flex justify-between items-center gap-4">
                <span>HAND TRACKING HUD</span>
                <span className="text-gray-400 font-normal">FPS: {debugInfo.fps}</span>
              </div>
              <div>SYSTEM MODE: <span className="text-purple-300 font-bold">{isMagicFinishedRef.current ? (isRotating ? 'MANIPULATION (ROTATE)' : isResizing ? 'MANIPULATION (RESIZE)' : isGrabbing ? 'MANIPULATION (GRAB)' : 'MANIPULATION (IDLE)') : 'CREATION'}</span></div>
              <div>RIGHT HAND: <span className="text-amber-300 font-bold">{debugInfo.mode}</span></div>
              <div>FIST: <span className={debugInfo.fist === 'CLOSED' ? 'text-pink-400 font-bold animate-pulse' : 'text-gray-400'}>{debugInfo.fist}</span></div>
              <div>TARGET: <span className={debugInfo.target === 'ARTWORK' ? 'text-amber-300 font-bold' : 'text-gray-400'}>{debugInfo.target}</span></div>
              <div>LEFT HAND: {debugInfo.leftDetected ? `DETECTED (${Math.round(debugInfo.leftScore * 100)}%)` : 'NOT DETECTED'}</div>
              <div className="text-[9px] text-white/50 pt-1 border-t border-white/5 mt-1">
                Res: {debugInfo.videoRes} | Coords: {debugInfo.pos}
              </div>
            </div>
          )}

          {/* Floating Magic Finish Message */}
          {magicFinishPhase !== 'idle' && finishMessage && (
            <div className="absolute top-8 left-1/2 -translate-x-1/2 z-40 px-5 py-2 rounded-full border border-amber-300/30 bg-black/70 backdrop-blur-md shadow-[0_0_30px_rgba(251,191,36,0.3)] text-xs font-serif italic text-amber-100 tracking-wider flex items-center gap-2 pointer-events-none animate-fade-in">
              <span>{finishMessage}</span>
            </div>
          )}

          {/* Floating Magic Finish Controls for Finished Artwork Mode */}
          {magicFinishPhase === 'finished_artwork' && (
            <div className="absolute bottom-12 left-1/2 -translate-x-1/2 z-40 flex flex-col items-center gap-2.5 animate-fade-in">
              <div className="px-3.5 py-1 rounded-full border border-white/20 bg-black/60 backdrop-blur-md text-[9px] font-mono tracking-[0.25em] uppercase text-white/80 shadow-lg flex items-center gap-2">
                <span>POSITION ARTWORK WITH RIGHT FIST ✦</span>
              </div>
              <button
                onClick={handleMagicFinish}
                className="px-6 py-2.5 rounded-full border border-amber-300/40 bg-gradient-to-r from-amber-500/30 via-purple-500/30 to-pink-500/30 hover:from-amber-500/45 hover:to-pink-500/45 text-amber-100 text-[11px] font-mono tracking-widest uppercase shadow-[0_0_25px_rgba(251,191,36,0.35)] backdrop-blur-md flex items-center gap-2 cursor-pointer transition-all duration-300"
              >
                <Sparkles className="w-4 h-4 text-amber-300 animate-pulse" />
                <span>Magic Finish ✦</span>
              </button>
            </div>
          )}

          {/* Floating Magic Finish Controls */}
          {(magicFinishPhase === 'finished' || magicFinishPhase === 'ANIME_PRESENTATION') && (
            <div className="absolute bottom-12 left-1/2 -translate-x-1/2 z-40 flex flex-col items-center gap-2.5 animate-fade-in">
              <button
                id="animeTransformButton"
                onClick={handleSeeMagic}
                className="px-6 py-2.5 rounded-full border border-pink-300/40 bg-gradient-to-r from-pink-500/30 via-purple-500/30 to-amber-500/30 hover:from-pink-500/45 hover:to-amber-500/45 text-amber-100 text-[11px] font-mono tracking-widest uppercase shadow-[0_0_25px_rgba(244,143,177,0.35)] backdrop-blur-md flex items-center gap-2 cursor-pointer transition-all duration-300"
              >
                <Sparkles className="w-4 h-4 text-pink-300 animate-pulse" />
                <span>See the Magic ✦</span>
              </button>
            </div>
          )}

          {/* Anime Presentation Mode Overlay Controls */}
          {(magicFinishPhase === 'anime' && showCreateNewButton) && (
            <div className="absolute bottom-12 left-1/2 -translate-x-1/2 z-40 flex flex-col items-center gap-2.5 animate-fade-in">
              <button
                onClick={handleCreateAgain}
                className="px-6 py-2.5 rounded-full border border-purple-300/40 bg-gradient-to-r from-purple-500/30 via-pink-500/30 to-amber-500/30 hover:from-purple-500/45 hover:to-amber-500/45 text-white text-[11px] font-mono tracking-widest uppercase shadow-[0_0_25px_rgba(225,190,231,0.4)] backdrop-blur-md flex items-center gap-2 cursor-pointer transition-all duration-300"
              >
                <RefreshCw className="w-4 h-4 text-amber-200" />
                <span>Create Something New ✦</span>
              </button>
            </div>
          )}

          {/* Bottom Center Creative Space Marker */}
          <div className="absolute bottom-6 left-1/2 -translate-x-1/2 z-20 flex flex-col items-center gap-1.5 pointer-events-none">
            <div className="w-[180px] h-[1px] bg-gradient-to-r from-transparent via-white/20 to-transparent" />
            <span className="text-[9px] uppercase tracking-[0.4em] opacity-40 font-mono">
              Creative Space
            </span>
          </div>

          {/* Initial / Permission Screens inside frame */}
          {status === 'initializing' && (
            <div className="z-30 flex flex-col items-center justify-center text-center p-6 space-y-3">
              <Sparkles className="w-7 h-7 text-white/70 animate-spin" />
              <span className="text-[11px] tracking-[0.2em] uppercase opacity-70 font-mono">
                Initializing MediaPipe Hand Landmarker...
              </span>
            </div>
          )}

          {status === 'camera_permission' && (
            <div className="z-30 flex flex-col items-center justify-center text-center p-8 max-w-sm bg-[#0A0A0F]/90 backdrop-blur-xl rounded-xl border border-white/10 shadow-2xl space-y-4">
              <div className="p-3 bg-white/5 rounded-full text-white/80 border border-white/10">
                <Camera className="w-7 h-7" />
              </div>
              <div className="space-y-1">
                <h3 className="text-sm uppercase tracking-[0.2em] font-medium text-white">
                  Camera Access Needed
                </h3>
                <p className="text-xs text-white/50 leading-relaxed font-sans">
                  Sketch Verse detects your right index finger locally in real time.
                </p>
              </div>
              <button
                onClick={startCamera}
                className="px-6 py-2.5 rounded-full border border-white/20 bg-white/10 hover:bg-white/20 text-white text-[11px] uppercase tracking-[0.2em] transition-all duration-300 flex items-center gap-2 shadow-md hover:border-white/40 cursor-pointer"
              >
                <Hand className="w-3.5 h-3.5" />
                Enable Camera
              </button>
            </div>
          )}

          {status === 'camera_denied' && (
            <div className="z-30 flex flex-col items-center justify-center text-center p-8 max-w-sm bg-[#0A0A0F]/90 backdrop-blur-xl rounded-xl border border-red-500/20 shadow-2xl space-y-4">
              <div className="p-3 bg-red-500/10 rounded-full text-red-400 border border-red-500/20">
                <AlertCircle className="w-7 h-7" />
              </div>
              <div className="space-y-1">
                <h3 className="text-sm uppercase tracking-[0.2em] font-medium text-red-300">
                  Camera Access Denied
                </h3>
                <p className="text-xs text-white/50 leading-relaxed font-sans">
                  {errorMessage}
                </p>
              </div>
              <button
                onClick={startCamera}
                className="px-6 py-2 rounded-full border border-white/20 bg-white/10 hover:bg-white/20 text-white text-[11px] uppercase tracking-[0.2em] transition-all duration-300 flex items-center gap-2 cursor-pointer"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Retry Access
              </button>
            </div>
          )}

          {status === 'error' && (
            <div className="z-30 flex flex-col items-center justify-center text-center p-8 max-w-sm bg-[#0A0A0F]/90 backdrop-blur-xl rounded-xl border border-red-500/20 shadow-2xl space-y-3">
              <AlertCircle className="w-7 h-7 text-red-400" />
              <h3 className="text-sm uppercase tracking-[0.2em] text-red-300 font-medium">
                Initialization Error
              </h3>
              <p className="text-xs text-white/70 font-mono leading-relaxed">
                {errorMessage || 'Error initializing hand tracking.'}
              </p>
            </div>
          )}

          {/* Gesture Floating Hint when no hand detected */}
          {status === 'ready' && !handDetected && (
            <div className="absolute bottom-16 z-20 pointer-events-none flex flex-col items-center space-y-1 animate-pulse">
              <span className="text-[10px] uppercase tracking-[0.2em] text-white/70 bg-black/60 backdrop-blur-md px-4 py-1.5 rounded-full border border-white/10 font-mono">
                Show your hand
              </span>
            </div>
          )}
        </div>
      </main>

      {/* Bottom Footer Info Bar */}
      <footer className="z-20 w-full max-w-5xl px-4 md:px-8 py-3 flex justify-between items-end border-t border-white/5 font-mono text-[10px]">
        <div className="flex flex-col gap-1">
          <div className="flex items-center gap-3">
            <span className="opacity-30">01</span>
            <span className="tracking-widest uppercase opacity-60">
              Input: Webcam_01
            </span>
          </div>
          <div className="flex items-center gap-3">
            <span className="opacity-30">02</span>
            <span className="tracking-widest uppercase opacity-60">
              Mode: Freeform Sketch
            </span>
          </div>
        </div>

        <div className="flex flex-col items-end">
          <span className="text-[32px] md:text-[40px] font-thin leading-none opacity-10">
            Step 03
          </span>
          <span className="uppercase tracking-widest opacity-40 mt-1">
            Floating Colour Palette
          </span>
        </div>
      </footer>
    </div>
  );
}

