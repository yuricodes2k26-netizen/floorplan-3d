"use client";

import { useEffect, useState } from "react";
import { useParams } from "next/navigation";
import { api, type Scene } from "@/lib/api";
import { buildCollisionSegments, type Seg } from "@/lib/collision";
import dynamic from "next/dynamic";

const Walkthrough = dynamic(() => import("@/components/Walkthrough"), { ssr: false });

const _SKIP = new Set(["background", "outdoor", "railing", "undefined"]);

function computeStartPos(sc: Scene): { x: number; z: number } {
  // Prefer a livable room (living_room → bedroom → any non-skip)
  const priority = ["living_room", "bedroom", "kitchen", "dining", "office"];
  const rooms = sc.rooms.filter(r => !_SKIP.has(r.type));
  const sorted = [
    ...priority.flatMap(t => rooms.filter(r => r.type === t)),
    ...rooms.filter(r => !priority.includes(r.type)),
  ];
  const room = sorted[0];
  if (!room || room.polygon.length === 0) return { x: 1, z: 1 };
  const xs = room.polygon.map(v => v.x);
  const ys = room.polygon.map(v => v.y);
  // GLB exporter: R_x(-π/2) maps internal y → Three.js -z
  return {
    x: xs.reduce((a, b) => a + b, 0) / xs.length,
    z: -(ys.reduce((a, b) => a + b, 0) / ys.length),
  };
}

export default function WalkthroughPage() {
  const { id } = useParams<{ id: string }>();
  const [segs, setSegs] = useState<Seg[] | null>(null);
  const [startPos, setStartPos] = useState<{ x: number; z: number } | undefined>();
  const [error, setError] = useState("");

  useEffect(() => {
    api.scene(id)
      .then((sc: Scene) => {
        setSegs(buildCollisionSegments(sc.walls));
        setStartPos(computeStartPos(sc));
      })
      .catch((e: unknown) => setError(e instanceof Error ? e.message : String(e)));
  }, [id]);

  if (error) {
    return (
      <main style={{ minHeight: "100vh", display: "flex", alignItems: "center", justifyContent: "center" }}>
        <p style={{ color: "#f87171" }}>Failed to load scene: {error}</p>
      </main>
    );
  }

  if (!segs) {
    return (
      <main style={{ minHeight: "100vh", display: "flex", alignItems: "center", justifyContent: "center" }}>
        <p style={{ color: "#94a3b8" }}>Loading scene…</p>
      </main>
    );
  }

  return (
    <div style={{ position: "fixed", inset: 0 }}>
      <Walkthrough glbUrl={api.glbUrl(id)} segs={segs} startPos={startPos} />
    </div>
  );
}
