/**
 * 2D AABB-based wall collision for the walkthrough.
 *
 * Wall polygons from the Scene are in the internal Z-up XY coordinate space.
 * After the GLB Y-up flip, the floor is the XZ plane in Three.js.
 * So internal (x, y) maps to Three.js (x, z) for horizontal movement.
 *
 * Each wall polygon is converted to line segments. Collision check tests
 * whether a circle of radius PLAYER_RADIUS moving from (ax,az) to (bx,bz)
 * would cross any wall segment.
 */

export const PLAYER_RADIUS = 0.3; // metres

export interface Seg { x1: number; z1: number; x2: number; z2: number }

export function buildCollisionSegments(walls: Array<{ polygon: Array<{ x: number; y: number }> }>): Seg[] {
  const segs: Seg[] = [];
  for (const wall of walls) {
    const pts = wall.polygon;
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % pts.length];
      // GLB exporter applies R_x(-π/2): internal y → Three.js -z
      segs.push({ x1: a.x, z1: -a.y, x2: b.x, z2: -b.y });
    }
  }
  return segs;
}

/** Minimum distance from point (px, pz) to segment (x1,z1)-(x2,z2). */
function pointSegDist(px: number, pz: number, x1: number, z1: number, x2: number, z2: number): number {
  const dx = x2 - x1, dz = z2 - z1;
  const lenSq = dx * dx + dz * dz;
  if (lenSq < 1e-12) return Math.hypot(px - x1, pz - z1);
  const t = Math.max(0, Math.min(1, ((px - x1) * dx + (pz - z1) * dz) / lenSq));
  return Math.hypot(px - (x1 + t * dx), pz - (z1 + t * dz));
}

/**
 * Returns true if moving the player from (ox,oz) toward (nx,nz) would
 * bring its bounding circle within PLAYER_RADIUS of any wall segment.
 */
export function wouldCollide(nx: number, nz: number, segs: Seg[]): boolean {
  for (const s of segs) {
    if (pointSegDist(nx, nz, s.x1, s.z1, s.x2, s.z2) < PLAYER_RADIUS) return true;
  }
  return false;
}
