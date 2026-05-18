"use client";

import { useCallback, useRef, useState } from "react";
import { api, type Scene } from "@/lib/api";

interface Props {
  jobId: string;
  scene: Scene;
  skippable?: boolean;
  onDone: () => void;
}

export default function ScaleConfirm({ jobId, scene, skippable, onDone }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [pointA, setPointA] = useState<[number, number] | null>(null);
  const [pointB, setPointB] = useState<[number, number] | null>(null);
  const [distanceM, setDistanceM] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  // Build a scale factor to fit the scene bounds into a canvas
  const bounds = scene.bounds;
  const CANVAS_W = 560;
  const CANVAS_H = 400;

  const toCanvas = useCallback((x: number, y: number): [number, number] => {
    if (!bounds) return [x, y];
    const [lo, hi] = bounds;
    const scaleX = CANVAS_W / (hi.x - lo.x || 1);
    const scaleY = CANVAS_H / (hi.y - lo.y || 1);
    const scale = Math.min(scaleX, scaleY) * 0.9;
    const offX = (CANVAS_W - (hi.x - lo.x) * scale) / 2;
    const offY = (CANVAS_H - (hi.y - lo.y) * scale) / 2;
    return [offX + (x - lo.x) * scale, offY + (y - lo.y) * scale];
  }, [bounds]);

  const fromCanvas = useCallback((cx: number, cy: number): [number, number] => {
    if (!bounds) return [cx, cy];
    const [lo, hi] = bounds;
    const scaleX = CANVAS_W / (hi.x - lo.x || 1);
    const scaleY = CANVAS_H / (hi.y - lo.y || 1);
    const scale = Math.min(scaleX, scaleY) * 0.9;
    const offX = (CANVAS_W - (hi.x - lo.x) * scale) / 2;
    const offY = (CANVAS_H - (hi.y - lo.y) * scale) / 2;
    // Convert canvas → internal metres → back to pixels via 1/mpp
    const mx = (cx - offX) / scale + lo.x;
    const my = (cy - offY) / scale + lo.y;
    const mpp = scene.meters_per_pixel ?? 1;
    return [mx / mpp, my / mpp];
  }, [bounds, scene.meters_per_pixel]);

  const drawScene = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);
    ctx.fillStyle = "#0f1117";
    ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

    // Draw walls
    ctx.strokeStyle = "#4f6ef7";
    ctx.lineWidth = 2;
    for (const wall of scene.walls) {
      if (!wall.polygon.length) continue;
      ctx.beginPath();
      const [fx, fy] = toCanvas(wall.polygon[0].x, wall.polygon[0].y);
      ctx.moveTo(fx, fy);
      for (const v of wall.polygon.slice(1)) {
        const [vx, vy] = toCanvas(v.x, v.y);
        ctx.lineTo(vx, vy);
      }
      ctx.closePath();
      ctx.stroke();
    }

    // Draw click points
    const drawDot = (pt: [number, number], color: string) => {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(pt[0], pt[1], 6, 0, Math.PI * 2);
      ctx.fill();
    };
    if (pointA) drawDot(pointA, "#f59e0b");
    if (pointB) drawDot(pointB, "#f59e0b");
    if (pointA && pointB) {
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(pointA[0], pointA[1]);
      ctx.lineTo(pointB[0], pointB[1]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }, [scene, toCanvas, pointA, pointB]);

  // Redraw when state changes
  const canvasSetRef = useCallback((el: HTMLCanvasElement | null) => {
    (canvasRef as React.MutableRefObject<HTMLCanvasElement | null>).current = el;
    if (el) drawScene();
  }, [drawScene]);

  const onClick = useCallback((e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = (e.target as HTMLCanvasElement).getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;
    if (!pointA) { setPointA([cx, cy]); return; }
    if (!pointB) { setPointB([cx, cy]); return; }
    // Reset
    setPointA([cx, cy]);
    setPointB(null);
  }, [pointA, pointB]);

  const submit = async () => {
    if (!pointA || !pointB || !distanceM) { setError("Click two points and enter a distance."); return; }
    const d = parseFloat(distanceM);
    if (isNaN(d) || d <= 0) { setError("Enter a positive distance in metres."); return; }
    setSaving(true);
    setError("");
    try {
      await api.rescale(jobId, fromCanvas(pointA[0], pointA[1]), fromCanvas(pointB[0], pointB[1]), d);
      onDone();
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="card" style={{ maxWidth: 600, margin: "0 auto" }}>
      <h2 style={{ fontSize: "1.2rem", fontWeight: 600, marginBottom: ".5rem" }}>Confirm Scale</h2>
      <p style={{ color: "#94a3b8", fontSize: ".875rem", marginBottom: "1rem" }}>
        Click two points on the plan whose real-world distance you know, then enter that distance.
      </p>
      <canvas
        ref={canvasSetRef}
        width={CANVAS_W}
        height={CANVAS_H}
        onClick={onClick}
        style={{ width: "100%", borderRadius: ".5rem", cursor: "crosshair", display: "block" }}
      />
      <div style={{ display: "flex", gap: ".75rem", marginTop: "1rem", alignItems: "center", flexWrap: "wrap" }}>
        <input
          type="number"
          min="0"
          step="0.01"
          placeholder="Real-world distance (m)"
          value={distanceM}
          onChange={(e) => setDistanceM(e.target.value)}
          style={{ flex: 1, minWidth: 180, padding: ".5rem .75rem", borderRadius: ".4rem", background: "#1e2433", border: "1px solid #2d3748", color: "#e2e8f0", fontSize: ".9rem" }}
        />
        <button className="btn btn-primary" onClick={submit} disabled={saving || !pointA || !pointB || !distanceM}>
          {saving ? "Saving…" : "Apply scale"}
        </button>
        {skippable && (
          <button className="btn btn-secondary" onClick={onDone}>Skip</button>
        )}
      </div>
      {error && <p style={{ color: "#f87171", marginTop: ".5rem", fontSize: ".875rem" }}>{error}</p>}
    </div>
  );
}
