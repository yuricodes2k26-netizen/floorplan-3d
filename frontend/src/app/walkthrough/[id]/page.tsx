"use client";

import { useEffect, useState } from "react";
import { useParams } from "next/navigation";
import { api, type Scene } from "@/lib/api";
import { buildCollisionSegments, type Seg } from "@/lib/collision";
import dynamic from "next/dynamic";

// Walkthrough uses WebGL + PointerLock — must be client-only, no SSR
const Walkthrough = dynamic(() => import("@/components/Walkthrough"), { ssr: false });

export default function WalkthroughPage() {
  const { id } = useParams<{ id: string }>();
  const [segs, setSegs] = useState<Seg[] | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api.scene(id)
      .then((sc: Scene) => setSegs(buildCollisionSegments(sc.walls)))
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
      <Walkthrough glbUrl={api.glbUrl(id)} segs={segs} />
    </div>
  );
}
