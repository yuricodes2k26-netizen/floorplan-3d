"use client";

import { useCallback, useRef, useState } from "react";
import { api, type Room, type Scene } from "@/lib/api";

const KNOWN_ROOM_TYPES = [
  "background","outdoor","kitchen","living_room","bedroom","bath","entry",
  "railing","storage","garage","undefined","dining","office","study",
  "laundry","pantry","walk_in_closet","mudroom","nursery","hallway",
  "closet","balcony","porch",
];

const ROOM_COLORS: Record<string, string> = {
  bedroom:     "#8b5cf6",
  living_room: "#3b82f6",
  kitchen:     "#f97316",
  dining:      "#ec4899",
  bath:        "#14b8a6",
  entry:       "#eab308",
  hallway:     "#6b7280",
  office:      "#06b6d4",
  study:       "#0ea5e9",
  laundry:     "#84cc16",
  garage:      "#64748b",
  balcony:     "#22c55e",
  storage:     "#a78bfa",
};

const roomColor = (type: string) => ROOM_COLORS[type] ?? "#475569";

interface Props {
  jobId: string;
  scene: Scene;
  onDone: () => void;
}

export default function RoomReview({ jobId, scene: initialScene, onDone }: Props) {
  const [scene, setScene] = useState(initialScene);
  const [selected, setSelected] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const CANVAS_W = 560;
  const CANVAS_H = 420;

  const toCanvas = useCallback((x: number, y: number): [number, number] => {
    const bounds = scene.bounds;
    if (!bounds) return [x, y];
    const [lo, hi] = bounds;
    const scale = Math.min(CANVAS_W / (hi.x - lo.x || 1), CANVAS_H / (hi.y - lo.y || 1)) * 0.88;
    const offX = (CANVAS_W - (hi.x - lo.x) * scale) / 2;
    const offY = (CANVAS_H - (hi.y - lo.y) * scale) / 2;
    return [offX + (x - lo.x) * scale, offY + (y - lo.y) * scale];
  }, [scene.bounds]);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);
    ctx.fillStyle = "#0f1117";
    ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

    for (const room of scene.rooms) {
      if (!room.polygon.length) continue;
      const skip = ["background", "outdoor", "undefined"].includes(room.type);
      const highlight = room.type_source !== "model" || room.model_confidence < 0.5;
      const isSelected = room.id === selected;

      ctx.beginPath();
      const [fx, fy] = toCanvas(room.polygon[0].x, room.polygon[0].y);
      ctx.moveTo(fx, fy);
      for (const v of room.polygon.slice(1)) {
        const [vx, vy] = toCanvas(v.x, v.y);
        ctx.lineTo(vx, vy);
      }
      ctx.closePath();

      ctx.globalAlpha = skip ? 0.15 : 0.35;
      ctx.fillStyle = roomColor(room.type);
      ctx.fill();
      ctx.globalAlpha = 1;

      ctx.strokeStyle = isSelected ? "#fff" : highlight ? "#f59e0b" : roomColor(room.type);
      ctx.lineWidth = isSelected ? 2.5 : highlight ? 1.5 : 1;
      ctx.stroke();

      // Label
      if (!skip) {
        const cx = room.polygon.reduce((s, v) => s + v.x, 0) / room.polygon.length;
        const cy = room.polygon.reduce((s, v) => s + v.y, 0) / room.polygon.length;
        const [lx, ly] = toCanvas(cx, cy);
        ctx.font = "11px system-ui";
        ctx.fillStyle = "#e2e8f0";
        ctx.textAlign = "center";
        ctx.fillText(room.type.replace("_", " "), lx, ly);
        if (highlight) {
          ctx.font = "10px system-ui";
          ctx.fillStyle = "#f59e0b";
          ctx.fillText(`(${Math.round(room.model_confidence * 100)}%)`, lx, ly + 13);
        }
      }
    }

    // Walls
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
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
  }, [scene, selected, toCanvas]);

  const canvasSetRef = useCallback((el: HTMLCanvasElement | null) => {
    (canvasRef as React.MutableRefObject<HTMLCanvasElement | null>).current = el;
    if (el) draw();
  }, [draw]);

  const hitTest = useCallback((cx: number, cy: number): Room | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const bounds = scene.bounds;
    if (!bounds) return null;
    const [lo, hi] = bounds;
    const scale = Math.min(CANVAS_W / (hi.x - lo.x || 1), CANVAS_H / (hi.y - lo.y || 1)) * 0.88;
    const offX = (CANVAS_W - (hi.x - lo.x) * scale) / 2;
    const offY = (CANVAS_H - (hi.y - lo.y) * scale) / 2;
    const mx = (cx - offX) / scale + lo.x;
    const my = (cy - offY) / scale + lo.y;

    // Point-in-polygon for each room
    for (const room of scene.rooms) {
      const poly = room.polygon;
      let inside = false;
      for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
        const xi = poly[i].x, yi = poly[i].y;
        const xj = poly[j].x, yj = poly[j].y;
        if ((yi > my) !== (yj > my) && mx < ((xj - xi) * (my - yi)) / (yj - yi) + xi) {
          inside = !inside;
        }
      }
      if (inside) return room;
    }
    return null;
  }, [scene]);

  const onCanvasClick = useCallback((e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = (e.target as HTMLCanvasElement).getBoundingClientRect();
    const scaleX = CANVAS_W / rect.width;
    const scaleY = CANVAS_H / rect.height;
    const cx = (e.clientX - rect.left) * scaleX;
    const cy = (e.clientY - rect.top) * scaleY;
    const room = hitTest(cx, cy);
    setSelected(room ? room.id : null);
  }, [hitTest]);

  const overrideType = async (roomId: string, newType: string) => {
    setSaving(true);
    try {
      await api.overrideRoomType(jobId, roomId, newType);
      setScene(prev => ({
        ...prev,
        rooms: prev.rooms.map(r => r.id === roomId ? { ...r, type: newType, type_source: "label" as const } : r),
      }));
      setSelected(null);
    } finally {
      setSaving(false);
    }
  };

  const selectedRoom = scene.rooms.find(r => r.id === selected);

  return (
    <div className="card" style={{ maxWidth: 620, margin: "0 auto" }}>
      <h2 style={{ fontSize: "1.2rem", fontWeight: 600, marginBottom: ".25rem" }}>Review Rooms</h2>
      <p style={{ color: "#94a3b8", fontSize: ".875rem", marginBottom: "1rem" }}>
        Click a room to verify or override its type.
        <span style={{ color: "#f59e0b" }}> Yellow border</span> = low confidence or label-derived.
      </p>

      <canvas
        ref={canvasSetRef}
        width={CANVAS_W}
        height={CANVAS_H}
        onClick={onCanvasClick}
        style={{ width: "100%", borderRadius: ".5rem", cursor: "pointer", display: "block" }}
      />

      {selectedRoom && (
        <div style={{ marginTop: "1rem", display: "flex", gap: ".75rem", alignItems: "center", flexWrap: "wrap" }}>
          <span style={{ color: "#94a3b8", fontSize: ".875rem" }}>
            Selected: <strong style={{ color: "#e2e8f0" }}>{selectedRoom.type}</strong>
            {" "}({Math.round(selectedRoom.model_confidence * 100)}% conf)
          </span>
          <select
            defaultValue=""
            disabled={saving}
            onChange={(e) => { if (e.target.value) overrideType(selectedRoom.id, e.target.value); }}
            style={{ padding: ".4rem .6rem", borderRadius: ".4rem", background: "#1e2433", border: "1px solid #2d3748", color: "#e2e8f0", fontSize: ".875rem" }}
          >
            <option value="" disabled>Change type…</option>
            {KNOWN_ROOM_TYPES.map(t => <option key={t} value={t}>{t}</option>)}
          </select>
        </div>
      )}

      <div style={{ marginTop: "1.25rem", display: "flex", justifyContent: "flex-end" }}>
        <button className="btn btn-primary" onClick={onDone}>
          Looks good — Enter walkthrough →
        </button>
      </div>
    </div>
  );
}
