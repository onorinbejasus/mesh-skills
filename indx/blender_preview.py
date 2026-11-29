"""Headless Blender render of the filament-mapped model.

Usage: Blender -b -P blender_preview.py -- in.glb out.png
Renders front / side / back side by side with flat filament colors.
"""
import math
import sys

import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
src, out = args[:2]
# optional: "x,y,z,zoom,az" close-up for the 4th panel (model mm, zoom = share of the model size)
focus = [float(v) for v in args[2].split(",")] if len(args) > 2 else None

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]

scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
shading = scene.display.shading
shading.light = "STUDIO"
shading.color_type = "VERTEX"
shading.show_cavity = True
shading.cavity_type = "WORLD"
scene.render.film_transparent = False
scene.world = bpy.data.worlds.new("w")
scene.world.color = (0.92, 0.92, 0.92)
scene.view_settings.view_transform = "Standard"

# Bounding box of everything (glTF import converts back to Blender Z-up).
pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
center = (lo + hi) / 2
size = max(hi - lo)

cam_data = bpy.data.cameras.new("cam")
cam_data.type = "ORTHO"
cam_data.ortho_scale = size * 1.15
cam_data.clip_start = 0.1
cam_data.clip_end = max(3000.0, size * 10.0)
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
scene.render.resolution_x = 700
scene.render.resolution_y = 900

frames = []
height = hi.z - lo.z
# Front, side, back, then a front close-up of the top of the model (faces on figurines).
views = [(0, center, 1.15), (90, center, 1.15), (180, center, 1.15),
         (0, Vector((center.x, center.y, hi.z - height * 0.1)), 0.28)]
if focus:
    views[3] = (focus[4] if len(focus) > 4 else 0, Vector(focus[:3]), focus[3])
for i, (ang, target, zoom) in enumerate(views):
    cam_data.ortho_scale = size * zoom
    a = math.radians(ang)
    d = size * 3
    cam.location = target + Vector((d * math.sin(a), -d * math.cos(a), size * 0.25 * zoom))
    direction = target - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    path = out.replace(".png", f"_{i}.png")
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    frames.append(path)

# Stitch the views side by side using NumPy (avoids 10M-float Python list copies).
import numpy as np

imgs = [bpy.data.images.load(p) for p in frames]
w, h = imgs[0].size
panels = []
for im in imgs:
    buf = np.empty(w * h * 4, dtype=np.float32)
    im.pixels.foreach_get(buf)
    panels.append(buf.reshape(h, w, 4))
stitched = np.concatenate(panels, axis=1)
sheet = bpy.data.images.new("sheet", width=w * len(imgs), height=h)
sheet.pixels.foreach_set(stitched.ravel())
sheet.filepath_raw = out
sheet.file_format = "PNG"
sheet.save()
