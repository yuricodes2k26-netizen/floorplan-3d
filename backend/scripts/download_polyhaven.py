"""
Downloads furniture GLBs from Poly Haven using the files API.
The API provides direct CDN URLs for all associated files (bin, textures).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

HEADERS = {"User-Agent": "Mozilla/5.0 (floorplan-3d furniture downloader)"}

# Map: output_filename → poly_haven_slug
WANTED = {
    # Beds
    "bed_double.glb":           "GothicBed_01",
    # Sofas
    "sofa_02.glb":              "sofa_02",
    "sofa_03.glb":              "sofa_03",
    # Chairs
    "armchair_02.glb":          "ArmChair_01",
    "armchair_mid_century.glb": "mid_century_lounge_chair",
    "rocking_chair.glb":        "Rockingchair_01",
    "dining_chair_wooden.glb":  "dining_chair_02",
    "bar_stool.glb":            "bar_chair_round_01",
    # Tables
    "coffee_table_02.glb":      "modern_coffee_table_02",
    "coffee_table_round.glb":   "coffee_table_round_01",
    "dining_table_round.glb":   "round_wooden_table_02",
    "side_table.glb":           "side_table_01",
    "side_table_tall.glb":      "side_table_tall_01",
    # Storage / Shelving
    "nightstand_classic.glb":   "ClassicNightstand_01",
    "nightstand_painted.glb":   "painted_wooden_nightstand",
    "drawer_cabinet.glb":       "drawer_cabinet",
    "dresser.glb":              "painted_wooden_cabinet",
    "dresser_02.glb":           "painted_wooden_cabinet_02",
    "vintage_cabinet.glb":      "vintage_cabinet_01",
    # Lighting
    "floor_lamp_industrial.glb":"industrial_pipe_lamp",
    "floor_lamp_hanging.glb":   "hanging_industrial_lamp",
    "wall_lamp.glb":            "industrial_wall_lamp",
    "desk_lamp.glb":            "desk_lamp_arm_01",
    # Seating
    "ottoman.glb":              "Ottoman_01",
    "bench.glb":                "painted_wooden_bench",
    # Plants
    "plant_potted_01.glb":      "potted_plant_01",
    "plant_potted_02.glb":      "potted_plant_02",
    "plant_potted_04.glb":      "potted_plant_04",
    "plant_planter_clay.glb":   "planter_pot_clay",
    # Vases / Decor
    "vase_ceramic_01.glb":      "ceramic_vase_01",
    "vase_ceramic_02.glb":      "ceramic_vase_02",
    "vase_brass_01.glb":        "brass_vase_01",
    "mirror_ornate.glb":        "ornate_mirror_01",
}

OUT_DIR = Path(__file__).parent.parent.parent / "assets" / "furniture"


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r:
        dest.write_bytes(r.read())


def convert_to_glb(gltf_path: Path) -> bytes:
    """Load a .gltf + siblings and return binary .glb bytes."""
    import trimesh
    scene = trimesh.load(str(gltf_path), force="scene", process=False)
    import io
    buf = io.BytesIO()
    scene.export(buf, file_type="glb")
    return buf.getvalue()


def download_slug(slug: str, out_file: Path) -> None:
    # 1. Get file metadata from API
    meta = fetch_json(f"https://api.polyhaven.com/files/{slug}")

    gltf_block = meta.get("gltf", {}).get("1k", {}).get("gltf")
    if not gltf_block:
        raise RuntimeError(f"No gltf/1k/gltf block for {slug}")

    gltf_url = gltf_block["url"]
    included = gltf_block.get("include", {})

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        # 2. Download .gltf
        gltf_name = gltf_url.split("/")[-1]
        gltf_local = tmp_path / gltf_name
        download_file(gltf_url, gltf_local)

        # 3. Download all included files (bin, textures) using API-provided URLs
        for rel_path, file_info in included.items():
            file_url = file_info["url"]
            dest = tmp_path / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            download_file(file_url, dest)

        # 4. Convert .gltf → .glb
        glb_bytes = convert_to_glb(gltf_local)
        out_file.write_bytes(glb_bytes)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ok = skipped = failed = 0

    for filename, slug in WANTED.items():
        out = OUT_DIR / filename
        if out.exists():
            print(f"  skip  {filename}")
            skipped += 1
            continue

        print(f"  ↓     {filename} ({slug}) ...", end="", flush=True)
        try:
            download_slug(slug, out)
            print(f" ✓  ({out.stat().st_size // 1024} KB)")
            ok += 1
        except Exception as e:
            print(f" FAIL: {e}")
            failed += 1

    print(f"\n✓ {ok} downloaded, {skipped} skipped, {failed} failed")


if __name__ == "__main__":
    main()
