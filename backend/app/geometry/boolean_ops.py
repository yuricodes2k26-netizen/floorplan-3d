"""Milestone 3: Opening cutouts via boolean difference.

Cuts door and window holes into wall meshes using manifold3d as the
boolean operations backend.

Strategy:
  For each wall, collect all openings assigned to it, build a cutter box
  per opening (spanning perpendicular to the wall face, from sill_height
  to sill_height+height), then apply a single boolean difference to avoid
  compounding errors.
"""
from __future__ import annotations

import logging

import numpy as np
import trimesh
import trimesh.boolean

from app.schema.scene import Opening, Scene, Wall

log = logging.getLogger(__name__)

# Extra perpendicular extent so the cutter fully penetrates the wall
_CUTTER_PADDING = 0.5  # metres


def _wall_bbox(wall: Wall) -> tuple[float, float, float, float]:
    """Return (xmin, ymin, xmax, ymax) of the wall polygon bounding box."""
    xs = [v.x for v in wall.polygon]
    ys = [v.y for v in wall.polygon]
    return min(xs), min(ys), max(xs), max(ys)


def _opening_cutter(opening: Opening, wall: Wall) -> trimesh.Trimesh | None:
    """Build an axis-aligned box that cuts through the wall for this opening.

    The box is aligned to the opening segment (start→end), extended by
    _CUTTER_PADDING in both perpendicular directions so it fully penetrates
    the wall thickness.
    """
    sx, sy = opening.start.x, opening.start.y
    ex, ey = opening.end.x, opening.end.y

    seg_len = float(np.hypot(ex - sx, ey - sy))
    if seg_len < 0.01:
        return None

    # Opening width along the wall
    width = seg_len

    # Height of the cut: from sill to top
    cut_height = opening.height
    if cut_height < 0.01:
        return None

    # Wall thickness from bounding box (thinner axis)
    xmin, ymin, xmax, ymax = _wall_bbox(wall)
    wall_w = xmax - xmin
    wall_h = ymax - ymin
    thickness = min(wall_w, wall_h) + _CUTTER_PADDING * 2

    # Create a box: x=width, y=thickness (penetrates wall), z=cut_height
    box = trimesh.creation.box(extents=[width, thickness, cut_height])

    # Translate to opening midpoint at correct sill height
    mid_x = (sx + ex) / 2
    mid_y = (sy + ey) / 2
    mid_z = opening.sill_height + cut_height / 2
    box.apply_translation([mid_x, mid_y, mid_z])

    # Rotate box to align with opening direction
    dx, dy = ex - sx, ey - sy
    angle = float(np.arctan2(dy, dx))
    rot = trimesh.transformations.rotation_matrix(angle, [0, 0, 1], point=[mid_x, mid_y, mid_z])
    box.apply_transform(rot)

    return box


def cut_openings(
    wall_meshes: dict[str, trimesh.Trimesh],
    scene: Scene,
) -> dict[str, trimesh.Trimesh]:
    """Apply boolean difference to cut opening holes into wall meshes.

    Args:
        wall_meshes: {wall_id → trimesh.Trimesh} from build_shell
        scene: Scene with openings assigned to wall_ids

    Returns:
        Modified dict (same keys, replaced meshes where cuts were applied).
    """
    # Group openings by wall_id
    by_wall: dict[str, list[Opening]] = {}
    for opening in scene.openings:
        by_wall.setdefault(opening.wall_id, []).append(opening)

    wall_map: dict[str, Wall] = {w.id: w for w in scene.walls}
    result: dict[str, trimesh.Trimesh] = dict(wall_meshes)

    for wall_id, openings in by_wall.items():
        if wall_id not in result:
            continue
        wall_obj = wall_map.get(wall_id)
        if wall_obj is None:
            continue

        cutters: list[trimesh.Trimesh] = []
        for opening in openings:
            cutter = _opening_cutter(opening, wall_obj)
            if cutter is not None:
                cutters.append(cutter)

        if not cutters:
            continue

        # Union all cutters for this wall into one mesh, then diff
        if len(cutters) == 1:
            cutter_union = cutters[0]
        else:
            try:
                cutter_union = trimesh.boolean.union(cutters, engine="manifold")
            except Exception as e:
                log.warning("Cutter union failed for wall %s: %s — skipping", wall_id, e)
                continue

        wall_mesh = result[wall_id]
        try:
            cut = trimesh.boolean.difference([wall_mesh, cutter_union], engine="manifold")
            if cut is not None and len(cut.faces) > 0:
                # Preserve material from original wall mesh
                cut.visual = wall_mesh.visual
                result[wall_id] = cut
                log.debug("Cut %d opening(s) into wall %s", len(openings), wall_id[:8])
            else:
                log.warning("Boolean difference produced empty mesh for wall %s", wall_id[:8])
        except Exception as e:
            log.warning("Boolean difference failed for wall %s: %s — keeping uncut", wall_id[:8], e)

    return result
