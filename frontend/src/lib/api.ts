import axios from "axios";

const http = axios.create({ baseURL: "/api" });

export interface JobStatus {
  status: "queued" | "parsing" | "labeling" | "scaling" | "building" | "placing" | "done" | "failed";
  progress: number;
  error: string;
  warnings: string[];
}

export interface Vec2 { x: number; y: number }
export interface Vec3 { x: number; y: number; z: number }

export interface Room {
  id: string;
  polygon: Vec2[];
  type: string;
  type_source: "model" | "label" | "fused";
  model_confidence: number;
  label_text: string | null;
  ceiling_height: number;
}

export interface Wall { id: string; polygon: Vec2[]; height: number }
export interface Opening {
  id: string; wall_id: string;
  start: Vec2; end: Vec2;
  height: number; sill_height: number;
  type: "door" | "window";
}

export interface Scene {
  version: string;
  meters_per_pixel: number | null;
  bounds: [Vec2, Vec2] | null;
  walls: Wall[];
  openings: Opening[];
  rooms: Room[];
  furniture: unknown[];
  metadata: Record<string, unknown>;
}

export const api = {
  upload: async (file: File, metersPerPixel?: number) => {
    const fd = new FormData();
    fd.append("file", file);
    if (metersPerPixel != null) fd.append("meters_per_pixel", String(metersPerPixel));
    const r = await http.post<{ job_id: string }>("/upload", fd);
    return r.data.job_id;
  },

  jobStatus: async (jobId: string) => {
    const r = await http.get<JobStatus>(`/jobs/${jobId}`);
    return r.data;
  },

  scene: async (jobId: string) => {
    const r = await http.get<Scene>(`/scenes/${jobId}`);
    return r.data;
  },

  glbUrl: (jobId: string) => `/api/scenes/${jobId}/glb`,

  rescale: async (jobId: string, pointA: [number, number], pointB: [number, number], realWorldM: number) => {
    const r = await http.post(`/scenes/${jobId}/rescale`, {
      point_a: pointA,
      point_b: pointB,
      real_world_m: realWorldM,
    });
    return r.data;
  },

  overrideRoomType: async (jobId: string, roomId: string, type: string) => {
    const r = await http.post(`/scenes/${jobId}/rooms/${roomId}/type`, { type });
    return r.data;
  },
};
