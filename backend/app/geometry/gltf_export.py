"""Milestone 3: GLB export.

Converts a trimesh.Scene (Z-up) to a GLB file (Y-up per glTF spec).
Embeds the Scene JSON as a glTF extra.

Coordinate flip: apply a -90° rotation around the X axis so that
  internal Z-up  →  glTF Y-up
  internal Y     →  glTF -Z  (depth)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import trimesh
import trimesh.transformations as tf

from app.schema.scene import Scene as PipelineScene

log = logging.getLogger(__name__)

# -90° around X: Z-up → Y-up (glTF convention)
_Z_UP_TO_Y_UP = tf.rotation_matrix(-np.pi / 2, [1, 0, 0])


def _apply_root_transform(ts: trimesh.Scene) -> trimesh.Scene:
    """Apply Z-up → Y-up root transform by baking it into every mesh vertex."""
    R = _Z_UP_TO_Y_UP[:3, :3]  # 3×3 rotation
    new_scene = trimesh.Scene()

    for name, geom in ts.geometry.items():
        if not isinstance(geom, trimesh.Trimesh):
            continue
        verts = geom.vertices.copy()
        verts = (R @ verts.T).T
        mesh = trimesh.Trimesh(
            vertices=verts,
            faces=geom.faces.copy(),
            visual=geom.visual,
            process=False,
        )
        new_scene.add_geometry(mesh, geom_name=name)

    return new_scene


def export_glb(
    shell: trimesh.Scene,
    scene: PipelineScene,
    output_path: str | Path,
) -> Path:
    """Export the 3D shell as a GLB file.

    Args:
        shell: trimesh.Scene from build_shell (Z-up coordinates)
        scene: PipelineScene whose JSON is embedded in glTF extras
        output_path: destination .glb path

    Returns:
        Resolved Path of the written file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Flip from Z-up to Y-up
    yup_scene = _apply_root_transform(shell)

    # Embed pipeline Scene JSON in glTF extras via tree_postprocessor
    scene_dict = json.loads(scene.model_dump_json())

    def _inject_extras(tree: dict) -> None:
        tree.setdefault("extras", {})["floorplan3d"] = {"scene": scene_dict}

    from trimesh.exchange.gltf import export_glb as _trimesh_export_glb
    glb_bytes: bytes = _trimesh_export_glb(yup_scene, tree_postprocessor=_inject_extras)

    output_path.write_bytes(glb_bytes)
    log.info("GLB exported: %s (%d bytes)", output_path, len(glb_bytes))
    return output_path
