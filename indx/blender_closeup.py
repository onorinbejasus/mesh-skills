"""Headless orthographic renders with flat per-face colors.

Usage: Blender -b -P blender_closeup.py -- in.glb shots.json
shots.json: [{"out", "center": [x,y,z], "dir": [dx,dy,dz], "up": [ux,uy,uz], "size", "res"}, ...]
center is in model mm (Z-up); dir points from the target to the camera. Each square image
spans exactly `size` mm, so pixel <-> mm mapping is known to the caller.
"""
import json
import sys

import bpy
from mathutils import Matrix, Vector

a = sys.argv[sys.argv.index("--") + 1:]
src, spec = a[0], a[1]
shots = json.load(open(spec))

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)

scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
sh = scene.display.shading
sh.light = "FLAT"            # true filament colors, no shading tint
sh.color_type = "VERTEX"
sh.show_cavity = True        # cavity edges keep the form readable
sh.cavity_type = "SCREEN"
sh.show_backface_culling = False
scene.world = bpy.data.worlds.new("w")
scene.world.color = (1, 1, 1)
scene.view_settings.view_transform = "Standard"

cam_data = bpy.data.cameras.new("cam")
cam_data.type = "ORTHO"
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

for s in shots:
    size = float(s["size"])
    scene.render.resolution_x = scene.render.resolution_y = int(s["res"])
    cam_data.ortho_scale = size
    cam_data.clip_start = 0.01
    cam_data.clip_end = 3000.0
    target = Vector(s["center"])
    z = Vector(s["dir"]).normalized()          # camera looks along -Z
    up = Vector(s["up"])
    x = up.cross(z).normalized()
    y = z.cross(x).normalized()
    rot = Matrix((x, y, z)).transposed()
    cam.matrix_world = Matrix.Translation(target + z * 1000.0) @ rot.to_4x4()
    scene.render.filepath = s["out"]
    bpy.ops.render.render(write_still=True)
