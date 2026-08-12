export interface Point {
  x: number;
  y: number;
  time?: number;
}

export interface Stroke {
  points: Point[];
  color: string;
  glowColor?: string;
}

export interface Flower {
  id: string;
  x: number;
  y: number;
  color: string;
  size: number;
  rotation: number;
  petals: number;
  flowerType: 'classic' | 'blossom' | 'daisy';
  createdAt: number;
  hasLeaf?: boolean;
  leafAngle?: number;
  finalX?: number;
  finalY?: number;
}

export interface ColorOption {
  id: string;
  name: string;
  hex: string;
  glow: string;
}

export interface FillPatch {
  id: string;
  x: number;
  y: number;
  color: string;
  maxRadius: number;
  createdAt: number;
}

export interface EraseParticle {
  id: string;
  x: number;
  y: number;
  vx: number;
  vy: number;
  color: string;
  size: number;
  opacity: number;
  createdAt: number;
  maxAge: number;
}

export type HandTrackingStatus =
  | 'initializing'
  | 'camera_permission'
  | 'camera_denied'
  | 'ready'
  | 'error';

