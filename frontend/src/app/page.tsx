"use client";

import { useCallback, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { api } from "@/lib/api";

export default function UploadPage() {
  const router = useRouter();
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");

  const submit = useCallback(async (file: File) => {
    setError("");
    setUploading(true);
    try {
      const jobId = await api.upload(file);
      router.push(`/jobs/${jobId}`);
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      setError(msg);
      setUploading(false);
    }
  }, [router]);

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) submit(file);
  }, [submit]);

  const onFileChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) submit(file);
  }, [submit]);

  return (
    <main style={{ display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", minHeight: "100vh", padding: "2rem", gap: "2rem" }}>
      <div style={{ textAlign: "center" }}>
        <h1 style={{ fontSize: "2rem", fontWeight: 700, marginBottom: ".5rem" }}>Floorplan 3D</h1>
        <p style={{ color: "#94a3b8" }}>Upload a floor plan image to generate a furnished 3D walkthrough</p>
      </div>

      <div
        className="card"
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        onClick={() => inputRef.current?.click()}
        style={{
          width: "min(480px, 100%)",
          minHeight: 220,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          gap: "1rem",
          cursor: uploading ? "wait" : "pointer",
          borderColor: dragging ? "#4f6ef7" : undefined,
          borderStyle: "dashed",
          transition: "border-color .15s",
        }}
      >
        <div style={{ fontSize: "3rem" }}>🏠</div>
        {uploading ? (
          <p style={{ color: "#94a3b8" }}>Uploading…</p>
        ) : (
          <>
            <p style={{ fontWeight: 500 }}>Drop a PNG or JPG here</p>
            <p style={{ color: "#94a3b8", fontSize: ".875rem" }}>or click to browse</p>
          </>
        )}
      </div>

      <input ref={inputRef} type="file" accept=".png,.jpg,.jpeg" style={{ display: "none" }} onChange={onFileChange} />

      {error && (
        <p style={{ color: "#f87171", maxWidth: 480, textAlign: "center" }}>{error}</p>
      )}

      <p style={{ color: "#475569", fontSize: ".8rem" }}>Max 10 MB · PNG / JPG</p>
    </main>
  );
}
