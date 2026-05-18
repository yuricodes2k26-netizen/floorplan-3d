"use client";

import { useEffect, useRef, useCallback, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useGLTF, PointerLockControls } from "@react-three/drei";
import * as THREE from "three";
import type { Seg } from "@/lib/collision";
import { wouldCollide } from "@/lib/collision";

const EYE_HEIGHT = 1.6;
const SPEED = 1.5; // m/s

// ── Scene model ────────────────────────────────────────────────────────────────

function Model({ url }: { url: string }) {
  const { scene } = useGLTF(url);
  return <primitive object={scene} />;
}

// ── WASD first-person controller ───────────────────────────────────────────────

interface FPSProps {
  segs: Seg[];
  joystick: React.RefObject<{ dx: number; dz: number }>;
  posOut: React.RefObject<{ x: number; z: number }>;
}

function FPSController({ segs, joystick, posOut }: FPSProps) {
  const { camera } = useThree();
  const keys = useRef<Set<string>>(new Set());

  useEffect(() => {
    camera.position.set(1.0, EYE_HEIGHT, 1.0);
  }, [camera]);

  useEffect(() => {
    const down = (e: KeyboardEvent) => keys.current.add(e.code);
    const up   = (e: KeyboardEvent) => keys.current.delete(e.code);
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => { window.removeEventListener("keydown", down); window.removeEventListener("keyup", up); };
  }, []);

  useFrame((_, delta) => {
    const dist = SPEED * Math.min(delta, 0.1); // cap delta to avoid tunnelling
    const dir = new THREE.Vector3();
    camera.getWorldDirection(dir);
    dir.y = 0; dir.normalize();
    const right = new THREE.Vector3().crossVectors(dir, new THREE.Vector3(0, 1, 0)).normalize();

    let nx = camera.position.x;
    let nz = camera.position.z;
    const k = keys.current;
    const joy = joystick.current ?? { dx: 0, dz: 0 };

    // Keyboard
    if (k.has("KeyW") || k.has("ArrowUp"))    { nx += dir.x * dist;   nz += dir.z * dist; }
    if (k.has("KeyS") || k.has("ArrowDown"))  { nx -= dir.x * dist;   nz -= dir.z * dist; }
    if (k.has("KeyA") || k.has("ArrowLeft"))  { nx -= right.x * dist; nz -= right.z * dist; }
    if (k.has("KeyD") || k.has("ArrowRight")) { nx += right.x * dist; nz += right.z * dist; }
    // Joystick
    if (joy.dx || joy.dz) {
      nx += (dir.x * joy.dz + right.x * joy.dx) * dist;
      nz += (dir.z * joy.dz + right.z * joy.dx) * dist;
    }

    if (!wouldCollide(nx, nz, segs)) {
      camera.position.x = nx;
      camera.position.z = nz;
    }
    camera.position.y = EYE_HEIGHT;

    if (posOut.current) {
      posOut.current.x = camera.position.x;
      posOut.current.z = camera.position.z;
    }
  });

  return null;
}

// ── Minimap (reads from ref via its own RAF) ───────────────────────────────────

function Minimap({ segs, posRef }: { segs: Seg[]; posRef: React.RefObject<{ x: number; z: number }> }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const SIZE = 140;

  useEffect(() => {
    let raf: number;
    if (!segs.length) return;

    const xs = segs.flatMap(s => [s.x1, s.x2]);
    const zs = segs.flatMap(s => [s.z1, s.z2]);
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minZ = Math.min(...zs), maxZ = Math.max(...zs);
    const span = Math.max(maxX - minX, maxZ - minZ) || 1;
    const scale = (SIZE - 16) / span;
    const offX = (SIZE - (maxX - minX) * scale) / 2 - minX * scale;
    const offZ = (SIZE - (maxZ - minZ) * scale) / 2 - minZ * scale;
    const tx = (x: number) => offX + x * scale;
    const tz = (z: number) => offZ + z * scale;

    const draw = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.clearRect(0, 0, SIZE, SIZE);
      ctx.fillStyle = "rgba(0,0,0,.7)";
      ctx.fillRect(0, 0, SIZE, SIZE);
      ctx.strokeStyle = "#4f6ef7";
      ctx.lineWidth = 1;
      for (const s of segs) {
        ctx.beginPath();
        ctx.moveTo(tx(s.x1), tz(s.z1));
        ctx.lineTo(tx(s.x2), tz(s.z2));
        ctx.stroke();
      }
      const p = posRef.current;
      if (p) {
        ctx.fillStyle = "#f59e0b";
        ctx.beginPath();
        ctx.arc(tx(p.x), tz(p.z), 4, 0, Math.PI * 2);
        ctx.fill();
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [segs, posRef]);

  return (
    <canvas
      ref={canvasRef}
      width={SIZE}
      height={SIZE}
      style={{ position: "absolute", top: 12, right: 12, borderRadius: ".4rem", pointerEvents: "none", opacity: .85 }}
    />
  );
}

// ── Mobile joystick ────────────────────────────────────────────────────────────

function MobileJoystick({ joystick }: { joystick: React.RefObject<{ dx: number; dz: number }> }) {
  const zoneRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!zoneRef.current) return;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    let nipple: any = null;
    import("nipplejs").then(({ default: nipplejs }) => {
      nipple = nipplejs.create({
        zone: zoneRef.current!,
        mode: "static",
        position: { left: "60px", bottom: "60px" },
        color: "white",
        size: 100,
      });
      nipple.on("move", (_: unknown, data: { angle: { radian: number }; force: number }) => {
        const a = data.angle.radian;
        const f = Math.min(data.force, 1);
        if (joystick.current) { joystick.current.dx = Math.cos(a) * f; joystick.current.dz = Math.sin(a) * f; }
      });
      nipple.on("end", () => { if (joystick.current) { joystick.current.dx = 0; joystick.current.dz = 0; } });
    });
    return () => { nipple?.destroy(); };
  }, [joystick]);

  return (
    <div
      ref={zoneRef}
      style={{ position: "absolute", bottom: 0, left: 0, width: 180, height: 180, pointerEvents: "auto", touchAction: "none" }}
    />
  );
}

// ── Main ───────────────────────────────────────────────────────────────────────

interface Props { glbUrl: string; segs: Seg[] }

export default function Walkthrough({ glbUrl, segs }: Props) {
  const joystick = useRef({ dx: 0, dz: 0 });
  const posRef = useRef({ x: 1, z: 1 });
  const [locked, setLocked] = useState(false);
  const isMobile = typeof window !== "undefined" && "ontouchstart" in window;

  return (
    <div style={{ position: "relative", width: "100%", height: "100%" }}>
      <Canvas
        shadows
        dpr={[1, 2]}
        gl={{ powerPreference: "high-performance" }}
        style={{ width: "100%", height: "100%" }}
      >
        <hemisphereLight intensity={0.6} color="#ffffff" groundColor="#443333" />
        <directionalLight castShadow position={[10, 20, 10]} intensity={0.8} shadow-mapSize={[2048, 2048] as [number, number]} />
        <Model url={glbUrl} />
        <FPSController segs={segs} joystick={joystick} posOut={posRef} />
        <PointerLockControls onLock={() => setLocked(true)} onUnlock={() => setLocked(false)} />
      </Canvas>

      {!locked && (
        <div style={{
          position: "absolute", inset: 0,
          display: "flex", alignItems: "center", justifyContent: "center",
          background: "rgba(0,0,0,.5)", color: "#e2e8f0", fontSize: "1rem",
          cursor: "pointer",
        }}>
          Click to enter · WASD to move · ESC to exit
        </div>
      )}

      <Minimap segs={segs} posRef={posRef} />
      {isMobile && <MobileJoystick joystick={joystick} />}
    </div>
  );
}
