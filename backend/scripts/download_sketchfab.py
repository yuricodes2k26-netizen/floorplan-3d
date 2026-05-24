"""
Downloads furniture GLBs from Sketchfab using their download API.
Targets items not available on Poly Haven.
Usage: python download_sketchfab.py
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

SKETCHFAB_API = "https://api.sketchfab.com/v3"
OUT_DIR = Path(__file__).parent.parent.parent / "assets" / "furniture"

# Load token from .env
def _load_token() -> str:
    env_file = Path(__file__).parent.parent / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("SKETCHFAB_API_TOKEN="):
                return line.split("=", 1)[1].strip()
    return os.environ.get("SKETCHFAB_API_TOKEN", "")


# Items to download: output_filename → search query
WANTED = {
    # These are NOT available on Poly Haven
    "office_chair.glb":    "office chair ergonomic modern",
    "crib.glb":            "baby crib wooden modern",
    "changing_table.glb":  "baby changing table nursery",
    "television.glb":      "flat screen TV modern slim",
    "desk_chair.glb":      "desk chair adjustable",
    "floor_lamp_arc.glb":  "arc floor lamp modern",
    "table_lamp.glb":      "table lamp ceramic bedside",
    "wall_art.glb":        "framed wall art picture",
    "bookshelf_tall.glb":  "tall bookshelf modern wood",
    "sofa_sectional.glb":  "L shaped sectional sofa",
    "console_table.glb":   "console table entryway narrow",
    "bar_stool.glb":       "bar stool kitchen counter",
    "kitchen_island.glb":  "kitchen island counter modern",
    "wine_rack.glb":       "wine rack wooden",
    "bench_bedroom.glb":   "bedroom bench end of bed",
    "coat_rack.glb":       "coat rack wooden stand",
}


def search_top(query: str, token: str) -> dict | None:
    url = (
        f"{SKETCHFAB_API}/search"
        f"?type=models&q={urllib.parse.quote(query)}"
        "&downloadable=true&sort_by=-likeCount&count=5"
    )
    req = urllib.request.Request(url, headers={"Authorization": f"Token {token}"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            results = json.loads(r.read()).get("results", [])
        return results[0] if results else None
    except Exception as e:
        print(f"    search error: {e}")
        return None


def get_glb_url(uid: str, token: str) -> str | None:
    url = f"{SKETCHFAB_API}/models/{uid}/download"
    req = urllib.request.Request(url, headers={"Authorization": f"Token {token}"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read())
        # Prefer direct .glb if available
        if "glb" in data:
            return data["glb"]["url"]
        if "gltf" in data:
            return data["gltf"]["url"]  # zip, handled separately
        return None
    except Exception as e:
        print(f"    download URL error: {e}")
        return None


def download_glb(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        content = r.read()
    # If it's a zip, extract the GLB
    if content[:2] == b"PK":
        import zipfile, io
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            glb_names = [n for n in z.namelist() if n.lower().endswith(".glb")]
            if glb_names:
                dest.write_bytes(z.read(glb_names[0]))
                return
            # Try gltf → convert
            gltf_names = [n for n in z.namelist() if n.lower().endswith(".gltf")]
            if gltf_names:
                import tempfile
                with tempfile.TemporaryDirectory() as tmp:
                    z.extractall(tmp)
                    import trimesh, io as sio
                    scene = trimesh.load(
                        str(Path(tmp) / gltf_names[0]),
                        force="scene", process=False
                    )
                    buf = sio.BytesIO()
                    scene.export(buf, file_type="glb")
                    dest.write_bytes(buf.getvalue())
                return
        raise RuntimeError("No GLB or GLTF found in zip")
    dest.write_bytes(content)


def main() -> None:
    import urllib.parse
    token = _load_token()
    if not token:
        print("ERROR: No SKETCHFAB_API_TOKEN found in .env")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ok = skipped = failed = 0

    for filename, query in WANTED.items():
        out = OUT_DIR / filename
        if out.exists():
            print(f"  skip  {filename}")
            skipped += 1
            continue

        print(f"  ↓     {filename}: searching '{query}'...", end="", flush=True)
        result = search_top(query, token)
        if result is None:
            print(" NO RESULTS")
            failed += 1
            continue

        uid = result["uid"]
        name = result.get("name", "?")
        glb_url = get_glb_url(uid, token)
        if not glb_url:
            print(f" NO DOWNLOAD ({name})")
            failed += 1
            time.sleep(0.5)
            continue

        try:
            download_glb(glb_url, out)
            print(f" ✓  {out.stat().st_size // 1024}KB  [{name}]")
            ok += 1
        except Exception as e:
            print(f" FAIL: {e}")
            out.unlink(missing_ok=True)
            failed += 1

        time.sleep(0.8)  # rate limit: ~75 req/min

    print(f"\n✓ {ok} downloaded, {skipped} skipped, {failed} failed")


if __name__ == "__main__":
    main()
