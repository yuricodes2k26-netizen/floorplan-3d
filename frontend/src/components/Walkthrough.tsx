"use client";

import { useEffect, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useGLTF, PointerLockControls, Environment } from "@react-three/drei";
import { EffectComposer, SSAO, Bloom, ToneMapping, Vignette, SMAA } from "@react-three/postprocessing";
import { ToneMappingMode } from "postprocessing";
import * as THREE from "three";
import type { Seg } from "@/lib/collision";
import { wouldCollide } from "@/lib/collision";

const EYE_HEIGHT = 1.6;
const SPEED = 1.5; // m/s

// ── Scene model ────────────────────────────────────────────────────────────────

function Model({ url }: { url: string }) {
  const { scene } = useGLTF(url);
  useEffect(() => {
    scene.traverse((obj: THREE.Object3D) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        mats.forEach(mat => {
          if (mat) mat.side = THREE.DoubleSide;
        });
      }
    });
  }, [scene]);
  return <primitive object={scene} />;
}

// ── WASD first-person controller ───────────────────────────────────────────────

interface FPSProps {
  segs: Seg[];
  joystick: React.RefObject<{ dx: number; dz: number }>;
  posOut: React.RefObject<{ x: number; z: number }>;
  startPos?: { x: number; z: number };
}

function FPSController({ segs, joystick, posOut, startPos }: FPSProps) {
  const { camera } = useThree();
  const keys = useRef<Set<string>>(new Set());

  useEffect(() => {
    camera.position.set(startPos?.x ?? 1.0, EYE_HEIGHT, startPos?.z ?? 1.0);
    camera.rotation.set(0, 0, 0);
  }, [camera, startPos]);

  useEffect(() => {
    const down = (e: KeyboardEvent) => keys.current.add(e.code);
    const up   = (e: KeyboardEvent) => keys.current.delete(e.code);
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => { window.removeEventListener("keydown", down); window.removeEventListener("keyup", up); };
  }, []);

  useFrame((_, delta) => {
    const dist = SPEED * Math.min(delta, 0.1);
    const dir = new THREE.Vector3();
    camera.getWorldDirection(dir);
    dir.y = 0; dir.normalize();
    const right = new THREE.Vector3().crossVectors(dir, new THREE.Vector3(0, 1, 0)).normalize();

    let nx = camera.position.x;
    let nz = camera.position.z;
    const k = keys.current;
    const joy = joystick.current ?? { dx: 0, dz: 0 };

    if (k.has("KeyW") || k.has("ArrowUp"))    { nx += dir.x * dist;   nz += dir.z * dist; }
    if (k.has("KeyS") || k.has("ArrowDown"))  { nx -= dir.x * dist;   nz -= dir.z * dist; }
    if (k.has("KeyA") || k.has("ArrowLeft"))  { nx -= right.x * dist; nz -= right.z * dist; }
    if (k.has("KeyD") || k.has("ArrowRight")) { nx += right.x * dist; nz += right.z * dist; }
    if (joy.dx || joy.dz) {
      nx += (dir.x * joy.dz + right.x * joy.dx) * dist;
      nz += (dir.z * joy.dz + right.z * joy.dx) * dist;
    }

    // No collision — walls have no door gaps so block all passage; walk freely
    camera.position.x = nx;
    camera.position.z = nz;
    camera.position.y = EYE_HEIGHT;

    if (posOut.current) {
      posOut.current.x = camera.position.x;
      posOut.current.z = camera.position.z;
    }
  });

  return null;
}

// ── Minimap ───────────────────────────────────────────────────────────────────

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

interface Props { glbUrl: string; segs: Seg[]; startPos?: { x: number; z: number } }

export default function Walkthrough({ glbUrl, segs, startPos }: Props) {
  const joystick = useRef({ dx: 0, dz: 0 });
  const posRef = useRef({ x: startPos?.x ?? 1, z: startPos?.z ?? 1 });
  const [locked, setLocked] = useState(false);
  const isMobile = typeof window !== "undefined" && "ontouchstart" in window;

  return (
    <div style={{ position: "relative", width: "100%", height: "100%" }}>
      <Canvas
        shadows={{ type: THREE.PCFSoftShadowMap }}
        dpr={[1, 2]}
        gl={{
          powerPreference: "high-performance",
          antialias: false,          // SMAA handles this
          toneMapping: THREE.ACESFilmicToneMapping,
          toneMappingExposure: 1.2,
        }}
        style={{ width: "100%", height: "100%" }}
      >
        {/* HDRI environment — biggest single realism upgrade */}
        <Environment
          files="/hdri/studio_small_08_1k.hdr"
          background={false}
          environmentIntensity={0.5}
        />

        {/* Simulated sunlight through windows */}
        <directionalLight
          position={[5, 8, 3]}
          intensity={2.5}
          castShadow
          shadow-mapSize={[2048, 2048] as [number, number]}
          shadow-bias={-0.0001}
          shadow-camera-far={50}
          shadow-camera-left={-10}
          shadow-camera-right={10}
          shadow-camera-top={10}
          shadow-camera-bottom={-10}
        />

        {/* Warm fill — simulates light bouncing off floor */}
        <hemisphereLight
          color={0xb1e1ff}
          groundColor={0xb97a20}
          intensity={0.3}
        />

        <color attach="background" args={["#c8dff0"]} />
        <fog attach="fog" args={["#c8dff0", 14, 40]} />

        <Model url={glbUrl} />
        <FPSController segs={segs} joystick={joystick} posOut={posRef} startPos={startPos} />
        <PointerLockControls onLock={() => setLocked(true)} onUnlock={() => setLocked(false)} />

        {/* Post-processing */}
        <EffectComposer multisampling={0}>
          <SSAO
            radius={0.4}
            intensity={30}
            luminanceInfluence={0.6}
            worldDistanceThreshold={10}
            worldDistanceFalloff={5}
            worldProximityThreshold={0.5}
            worldProximityFalloff={0.3}
          />
          <Bloom
            luminanceThreshold={0.9}
            luminanceSmoothing={0.025}
            intensity={0.15}
          />
          <ToneMapping mode={ToneMappingMode.ACES_FILMIC} />
          <Vignette offset={0.3} darkness={0.35} />
          <SMAA />
        </EffectComposer>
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
