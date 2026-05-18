"use client";

import { useEffect, useRef, useState } from "react";
import { useParams, useRouter } from "next/navigation";
import { api, type JobStatus, type Scene } from "@/lib/api";
import ScaleConfirm from "@/components/ScaleConfirm";
import RoomReview from "@/components/RoomReview";

const STAGES: JobStatus["status"][] = [
  "queued", "parsing", "labeling", "scaling", "building", "placing", "done",
];

const STAGE_LABELS: Record<string, string> = {
  queued:   "Queued",
  parsing:  "Parsing floor plan",
  labeling: "Labeling rooms",
  scaling:  "Resolving scale",
  building: "Building 3D shell",
  placing:  "Placing furniture",
  done:     "Done",
  failed:   "Failed",
};

type Step = "polling" | "scale" | "review";

export default function JobPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();

  const [status, setStatus] = useState<JobStatus | null>(null);
  const [scene, setScene] = useState<Scene | null>(null);
  const [step, setStep] = useState<Step>("polling");
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const needsScaleConfirm = (s: JobStatus) =>
    s.warnings?.some(w => w.includes("scale_unresolved") || w.includes("scale_inferred_from_door_width"));

  useEffect(() => {
    let cancelled = false;

    const poll = async () => {
      try {
        const s = await api.jobStatus(id);
        if (cancelled) return;
        setStatus(s);

        if (s.status === "failed") return;

        if (s.status === "done") {
          const sc = await api.scene(id);
          if (cancelled) return;
          setScene(sc);
          setStep(needsScaleConfirm(s) ? "scale" : "review");
          return;
        }

        timerRef.current = setTimeout(poll, 2000);
      } catch {
        if (!cancelled) timerRef.current = setTimeout(poll, 3000);
      }
    };

    poll();
    return () => {
      cancelled = true;
      if (timerRef.current) clearTimeout(timerRef.current);
    };
  }, [id]);

  const onScaleDone = async () => {
    const sc = await api.scene(id);
    setScene(sc);
    setStep("review");
  };

  const onReviewDone = () => {
    router.push(`/walkthrough/${id}`);
  };

  // ── Scale confirmation ────────────────────────────────────────────────────
  if (step === "scale" && scene && status) {
    return (
      <main style={{ minHeight: "100vh", display: "flex", alignItems: "center", justifyContent: "center", padding: "2rem" }}>
        <ScaleConfirm jobId={id} scene={scene} skippable onDone={onScaleDone} />
      </main>
    );
  }

  // ── Room review ───────────────────────────────────────────────────────────
  if (step === "review" && scene) {
    return (
      <main style={{ minHeight: "100vh", display: "flex", alignItems: "center", justifyContent: "center", padding: "2rem" }}>
        <RoomReview jobId={id} scene={scene} onDone={onReviewDone} />
      </main>
    );
  }

  // ── Progress view ─────────────────────────────────────────────────────────
  const stageIdx = status ? STAGES.indexOf(status.status) : -1;
  const pct = status?.status === "done" ? 100 : status ? status.progress : 0;

  return (
    <main style={{
      minHeight: "100vh",
      display: "flex", flexDirection: "column",
      alignItems: "center", justifyContent: "center",
      gap: "1.5rem", padding: "2rem",
    }}>
      <h1 style={{ fontSize: "1.5rem", fontWeight: 700 }}>Processing your floor plan</h1>

      <div className="card" style={{ width: "min(480px, 100%)", gap: "1.25rem", display: "flex", flexDirection: "column" }}>
        {/* Stage pills */}
        <div style={{ display: "flex", gap: ".4rem", flexWrap: "wrap" }}>
          {STAGES.filter(s => s !== "done").map((s, i) => {
            const done = stageIdx > i || status?.status === "done";
            const active = s === status?.status;
            return (
              <span key={s} style={{
                padding: ".2rem .6rem",
                borderRadius: "9999px",
                fontSize: ".75rem",
                background: done ? "#1e3a5f" : active ? "#1e40af" : "#1e2433",
                color: done ? "#93c5fd" : active ? "#e2e8f0" : "#475569",
                fontWeight: active ? 600 : 400,
              }}>
                {STAGE_LABELS[s]}
              </span>
            );
          })}
        </div>

        {/* Progress bar */}
        <div style={{ background: "#1e2433", borderRadius: "9999px", height: 8, overflow: "hidden" }}>
          <div style={{
            width: `${pct}%`,
            height: "100%",
            background: status?.status === "failed" ? "#f87171" : "#4f6ef7",
            transition: "width .4s ease",
            borderRadius: "9999px",
          }} />
        </div>

        <p style={{ color: "#94a3b8", fontSize: ".875rem", textAlign: "center" }}>
          {status?.status === "failed"
            ? `Error: ${status.error || "Pipeline failed"}`
            : status
              ? STAGE_LABELS[status.status] + "…"
              : "Connecting…"}
        </p>

        {status?.status === "failed" && (
          <button className="btn btn-secondary" style={{ alignSelf: "center" }} onClick={() => router.push("/")}>
            Try another image
          </button>
        )}
      </div>
    </main>
  );
}
