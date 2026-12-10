"""Render the per-patient CAF trajectory landscapes in Blender.

Reproduces the rendering style of the Blender script used for Fig. 6 of the
submitted manuscript: the STORIES potential is turned into
a 3D landscape by RBF interpolation over the Isomap embedding, cells are drawn as
spheres coloured by timepoint, and the scene is rendered with Cycles on a
transparent background.

Difference from the original: one landscape per (patient, cell definition), with
three timepoints — Pre, JustAfter and Resection — instead of two.

Run with the `bpy` environment:
    python r1_05d_blender_render.py
"""

from __future__ import annotations

import os
import sys

import bpy  # noqa: I001  -- must be imported before bmesh/mathutils
import bmesh
import blender_plots as bplt
import numpy as np
import pandas as pd
from mathutils import Vector
from scipy.interpolate import RBFInterpolator

# path registry at the repository root (config.py / paths.example.yml)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

RESULTS_DIR = config.out_dir("revision", "results")
FIGURES_DIR = config.out_dir("revision", "figures")
CELLS_CSV = os.path.join(RESULTS_DIR, "perpatient_trajectory_cells.csv")

# timepoint colours, saturated versions of the matplotlib palette used elsewhere
PALETTE = {
    "Pre":       (0.08, 0.32, 0.88),
    "JustAfter": (1.00, 0.45, 0.03),
    "Resection": (0.88, 0.10, 0.12),
}
RADIUS = 0.02
# The three timepoints differ enormously in cell number.  Spheres are therefore
# sized per timepoint so that sparse timepoints remain visible.
RADIUS_MIN, RADIUS_MAX = 0.020, 0.075
N_GRID = 100
SMOOTHING = 0.6
EPSILON = 1.5
VIEW_ANGLES = (235,)
# for the axis basis the camera looks along -y so the Pre->Resection axis
# runs left to right across the image
AXIS_VIEW_ANGLES = (270,)
RESOLUTION = 1600
SAMPLES = 96


def clear_scene() -> None:
    for name in ["Cube", "landscape", "landscape_grid", "points", "points_Pre",
                 "points_JustAfter", "points_Resection", "Sun", "Camera"]:
        obj = bpy.data.objects.get(name)
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
    for block in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                  bpy.data.cameras):
        for item in list(block):
            if item.users == 0:
                block.remove(item)


def enable_gpu() -> str:
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs is None:
        return "CPU (cycles add-on unavailable)"
    cprefs = prefs.preferences
    for device_type in ("OPTIX", "CUDA"):
        try:
            cprefs.compute_device_type = device_type
        except TypeError:
            continue
        cprefs.get_devices()
        found = False
        for dev in cprefs.devices:
            dev.use = dev.type in (device_type, "CPU")
            found |= dev.type == device_type
        if found:
            bpy.context.scene.cycles.device = "GPU"
            return device_type
    return "CPU"


def look_at(obj, target: Vector) -> None:
    direction = (target - obj.location).normalized()
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_config(df: pd.DataFrame, patient: str, definition: str,
                  basis: str = "isomap") -> None:
    """basis='isomap'  reproduces the published layout (Fig. 6);
    basis='axis'    puts the Pre->Resection direction on the horizontal axis, so
                    the position of JustAfter can be read off the figure directly.
                    The Isomap embedding is an arbitrary non-linear 2-D layout and
                    is not aligned with that direction, which is why the two views
                    can look very different.
    """
    clear_scene()

    if basis == "axis":
        x_raw = df["axis_position"].to_numpy(float)
        y_raw = df["isomap_2"].to_numpy(float)
    else:
        x_raw = df["isomap_1"].to_numpy(float)
        y_raw = df["isomap_2"].to_numpy(float)
    z_raw = df["potential"].to_numpy(float)

    x0, y0 = x_raw - x_raw.mean(), y_raw - y_raw.mean()
    if basis == "axis":
        # the two coordinates have unrelated units, so scale them independently
        x = x0 * (8.0 / (x0.max() - x0.min()))
        y = y0 * (5.0 / (y0.max() - y0.min()))
    else:
        extent = max(x0.max() - x0.min(), y0.max() - y0.min())
        sc = 8.0 / extent if extent > 0 else 1.0
        x, y = x0 * sc, y0 * sc

    z0 = z_raw - np.median(z_raw)
    zq1, zq2 = np.quantile(z0, [0.05, 0.95])
    z = np.clip(z0, zq1, zq2) * (2.0 / (zq2 - zq1) if zq2 > zq1 else 1.0)
    points = np.column_stack([x, y, z])

    labels = df["Timepoint"].astype(str).to_numpy()

    interp = RBFInterpolator(points[:, :2], points[:, 2],
                             smoothing=SMOOTHING, kernel="gaussian",
                             epsilon=EPSILON)
    xmin, xmax = points[:, 0].min(), points[:, 0].max()
    ymin, ymax = points[:, 1].min(), points[:, 1].max()
    mx, my = (xmax - xmin) * 0.02, (ymax - ymin) * 0.02
    xg = np.linspace(xmin - mx, xmax + mx, N_GRID)
    yg = np.linspace(ymin - my, ymax + my, N_GRID)
    xx, yy = np.meshgrid(xg, yg)
    zz = interp(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    zlo, zhi = np.quantile(points[:, 2], [0.001, 0.999])
    zz = np.clip(zz, zlo, zhi)
    points[:, 2] = np.clip(interp(points[:, :2]), zlo, zhi) + RADIUS * 1.5

    bplt.Surface(xx, yy, zz, color=(1, 1, 1), name="landscape")
    for tp in ("Resection", "JustAfter", "Pre"):   # rarest drawn last, on top
        sel = labels == tp
        n = int(sel.sum())
        if n == 0:
            continue
        r = float(np.clip(0.02 * np.sqrt(1000.0 / max(n, 1)),
                          RADIUS_MIN, RADIUS_MAX))
        pts = points[sel].copy()
        pts[:, 2] += r  # sit on the surface rather than in it
        bplt.Scatter(pts, color=PALETTE[tp], marker_type="spheres", radius=r,
                     name=f"points_{tp}")
        print(f"    {tp}: n = {n}, sphere radius = {r:.3f}", flush=True)

    all_x = np.concatenate([points[:, 0], xx.ravel()])
    all_y = np.concatenate([points[:, 1], yy.ravel()])
    all_z = np.concatenate([points[:, 2], zz.ravel()])
    center = Vector((0.5 * (all_x.min() + all_x.max()),
                     0.5 * (all_y.min() + all_y.max()),
                     0.5 * (all_z.min() + all_z.max())))
    max_extent = max(all_x.ptp(), all_y.ptp(), all_z.ptp())
    distance = max_extent * 1.6

    cam_data = bpy.data.cameras.new("Camera")
    cam = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    cam.data.lens = 35
    cam.data.clip_start = 0.1
    cam.data.clip_end = distance * 20.0

    light_data = bpy.data.lights.new("Sun", type="SUN")
    sun = bpy.data.objects.new("Sun", light_data)
    bpy.context.collection.objects.link(sun)
    sun.location = center + Vector((-max_extent, -max_extent, max_extent * 2.0))
    sun.data.energy = 3.0
    sun.data.angle = np.deg2rad(5.0)

    # solid sides and a wireframe copy for the grid lines
    land = bpy.data.objects.get("landscape")
    grid = None
    if land is not None:
        bpy.context.view_layer.objects.active = land
        bpy.ops.object.shade_smooth()
        grid = land.copy()
        grid.data = land.data.copy()
        grid.name = "landscape_grid"
        bpy.context.collection.objects.link(grid)
        grid.location.z += max_extent * 0.001

        me = land.data
        bm = bmesh.new()
        bm.from_mesh(me)
        res = bmesh.ops.extrude_edge_only(
            bm, edges=[e for e in bm.edges if e.is_boundary])
        verts = [v for v in res["geom"] if isinstance(v, bmesh.types.BMVert)]
        z_bottom = float(all_z.min()) - max_extent * 0.1
        for v in verts:
            v.co.z = z_bottom
        bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary])
        bm.to_mesh(me)
        bm.free()

    world = bpy.data.worlds["World"]
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)

    mat_base = bpy.data.materials.new("LandscapeBase")
    mat_base.use_nodes = True
    b = mat_base.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (1, 1, 1, 1)
    b.inputs["Roughness"].default_value = 0.8
    mat_grid = bpy.data.materials.new("LandscapeGrid")
    mat_grid.use_nodes = True
    g = mat_grid.node_tree.nodes["Principled BSDF"]
    g.inputs["Base Color"].default_value = (0.3, 0.3, 0.3, 1)
    g.inputs["Roughness"].default_value = 0.6

    if land is not None:
        land.data.materials.clear()
        land.data.materials.append(mat_base)
    if grid is not None:
        grid.data.materials.clear()
        grid.data.materials.append(mat_grid)
        wire = grid.modifiers.new("Wireframe", type="WIREFRAME")
        wire.thickness = max_extent * 0.001
        wire.use_replace = True
        wire.material_offset = 0
        wire.use_boundary = True

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = SAMPLES
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.compression = 0   # lossless
    scene.render.resolution_x = RESOLUTION
    scene.render.resolution_y = RESOLUTION
    scene.render.resolution_percentage = 100

    elev = 40.0 if basis == "isomap" else 30.0
    r_xy = distance * np.cos(np.deg2rad(elev))
    z_const = center.z + distance * np.sin(np.deg2rad(elev))
    angles = VIEW_ANGLES if basis == "isomap" else AXIS_VIEW_ANGLES
    for angle in angles:
        a = np.deg2rad(angle)
        cam.location = Vector((center.x + r_xy * np.cos(a),
                               center.y + r_xy * np.sin(a), z_const))
        look_at(cam, center)
        tag = "" if basis == "isomap" else f"_{basis}basis"
        out = os.path.join(
            FIGURES_DIR,
            f"R1-5d_trajectory_{patient}_{definition}{tag}_view{angle}.png")
        scene.render.filepath = out
        print(f"  rendering {out}", flush=True)
        bpy.ops.render.render(write_still=True)


def main() -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    cells = pd.read_csv(CELLS_CSV, index_col=0)
    print(f"loaded {len(cells):,} cells")
    device = enable_gpu()
    print(f"Cycles device: {device}")

    only = sys.argv[1] if len(sys.argv) > 1 else None
    for (patient, definition), df in cells.groupby(["Patient", "definition"],
                                                   observed=True):
        if only and only not in (patient, definition):
            continue
        print(f"{patient} / {definition}: {len(df):,} cells "
              f"({df['Timepoint'].value_counts().to_dict()})", flush=True)
        for basis in ("isomap", "axis"):
            print(f"  basis = {basis}", flush=True)
            render_config(df, patient, definition, basis=basis)
    print("done")


if __name__ == "__main__":
    main()
