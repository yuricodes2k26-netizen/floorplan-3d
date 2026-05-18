import { create } from "zustand";
import type { JobStatus, Scene } from "@/lib/api";

interface AppState {
  jobId: string | null;
  jobStatus: JobStatus | null;
  scene: Scene | null;
  setJobId: (id: string) => void;
  setJobStatus: (s: JobStatus) => void;
  setScene: (s: Scene) => void;
}

export const useStore = create<AppState>((set) => ({
  jobId: null,
  jobStatus: null,
  scene: null,
  setJobId: (id) => set({ jobId: id }),
  setJobStatus: (s) => set({ jobStatus: s }),
  setScene: (s) => set({ scene: s }),
}));
