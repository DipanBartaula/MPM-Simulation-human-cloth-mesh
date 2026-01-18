"""
Blender Script - Load MPM Cloth v27 (Kinematic Attachment Solution)

How to use:
1. Open Blender
2. Go to Scripting workspace (top tabs)
3. Click "New" to create a new script
4. Paste this entire script
5. Click "Run Script" (or press Alt+P)
"""


import bpy
import os
import glob

# ============== CONFIGURATION ==============
OUTPUT_DIR = r"F:\mpm\output\running_v27"
FPS = 30  # Higher FPS for running motion
# ============================================


def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()


def create_cloth_material(name, base_color=(0.15, 0.35, 0.65, 1.0)):
    """Standard cloth material"""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.use_backface_culling = False

    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    output = nodes.new('ShaderNodeOutputMaterial')
    output.location = (400, 0)

    principled = nodes.new('ShaderNodeBsdfPrincipled')
    principled.location = (100, 0)
    principled.inputs['Base Color'].default_value = base_color
    principled.inputs['Roughness'].default_value = 0.8

    links.new(principled.outputs['BSDF'], output.inputs['Surface'])
    return mat


def create_skin_material(name, base_color=(0.8, 0.6, 0.5, 1.0)):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.blend_method = 'BLEND'

    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    output = nodes.new('ShaderNodeOutputMaterial')
    output.location = (400, 0)

    principled = nodes.new('ShaderNodeBsdfPrincipled')
    principled.location = (100, 0)
    principled.inputs['Base Color'].default_value = base_color
    principled.inputs['Roughness'].default_value = 0.4
    principled.inputs['Alpha'].default_value = 0.8

    links.new(principled.outputs['BSDF'], output.inputs['Surface'])
    return mat


def load_cloth(filepath, name, color=(0.15, 0.35, 0.65, 1.0)):
    bpy.ops.wm.obj_import(filepath=filepath)
    obj = bpy.context.selected_objects[0]
    obj.name = name

    # Smooth shading
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.shade_smooth()

    mat = create_cloth_material(f"{name}_mat", base_color=color)
    obj.data.materials.append(mat)
    return obj


def load_body(filepath, name, color=(0.8, 0.6, 0.5, 1.0)):
    bpy.ops.wm.obj_import(filepath=filepath)
    obj = bpy.context.selected_objects[0]
    obj.name = name

    mat = create_skin_material(f"{name}_mat", base_color=color)
    obj.data.materials.append(mat)

    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.shade_smooth()
    return obj


def setup_lighting():
    bpy.ops.object.light_add(type='AREA', location=(2, -2, 3))
    key = bpy.context.object
    key.data.energy = 500
    key.data.size = 2

    bpy.ops.object.light_add(type='AREA', location=(-2, -1, 2))
    fill = bpy.context.object
    fill.data.energy = 200
    fill.data.size = 3

    bpy.ops.object.light_add(type='AREA', location=(0, 3, 2.5))
    back = bpy.context.object
    back.data.energy = 300

    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get('Background')
    if bg:
        bg.inputs['Color'].default_value = (0.3, 0.3, 0.3, 1.0)


def main():
    print("=" * 50)
    print("Loading MPM Cloth v27 (Kinematic Attachment)")
    print("=" * 50)

    clear_scene()

    cloth_files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "cloth_*.obj")))
    body_files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "body_*.obj")))

    if not cloth_files:
        print("ERROR: No cloth files in", OUTPUT_DIR)
        print("Run mpm_cloth_v27.py first to generate the simulation output.")
        return

    print(f"Found {len(cloth_files)} cloth, {len(body_files)} body frames")

    cloth_coll = bpy.data.collections.new("Cloth")
    body_coll = bpy.data.collections.new("Body")
    bpy.context.scene.collection.children.link(cloth_coll)
    bpy.context.scene.collection.children.link(body_coll)

    cloth_objs = []
    print("Loading cloth...")
    for i, fp in enumerate(cloth_files):
        obj = load_cloth(fp, f"Cloth_{i:03d}")
        for c in obj.users_collection:
            c.objects.unlink(obj)
        cloth_coll.objects.link(obj)
        cloth_objs.append(obj)
        if i % 10 == 0:
            print(f"  Cloth frame {i}/{len(cloth_files)}")

    body_objs = []
    print("Loading body...")
    for i, fp in enumerate(body_files):
        obj = load_body(fp, f"Body_{i:03d}")
        for c in obj.users_collection:
            c.objects.unlink(obj)
        body_coll.objects.link(obj)
        body_objs.append(obj)
        if i % 10 == 0:
            print(f"  Body frame {i}/{len(body_files)}")

    print("Setting up animation...")
    for fi, cloth in enumerate(cloth_objs):
        frame = fi + 1
        for i, obj in enumerate(cloth_objs):
            vis = (i == fi)
            obj.hide_viewport = not vis
            obj.hide_render = not vis
            obj.keyframe_insert(data_path="hide_viewport", frame=frame)
            obj.keyframe_insert(data_path="hide_render", frame=frame)

    for fi, body in enumerate(body_objs):
        frame = fi + 1
        for i, obj in enumerate(body_objs):
            vis = (i == fi)
            obj.hide_viewport = not vis
            obj.hide_render = not vis
            obj.keyframe_insert(data_path="hide_viewport", frame=frame)
            obj.keyframe_insert(data_path="hide_render", frame=frame)

    n_frames = max(len(cloth_objs), len(body_objs))
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = n_frames
    bpy.context.scene.frame_current = 1
    bpy.context.scene.render.fps = FPS

    bpy.ops.object.camera_add(location=(2.5, -2.5, 1.5))
    cam = bpy.context.object
    cam.rotation_euler = (1.2, 0, 0.8)
    bpy.context.scene.camera = cam

    setup_lighting()

    for area in bpy.context.screen.areas:
        if area.type == 'VIEW_3D':
            for space in area.spaces:
                if space.type == 'VIEW_3D':
                    space.shading.type = 'MATERIAL'

    bpy.context.scene.render.engine = 'CYCLES'
    bpy.context.scene.cycles.samples = 128

    print("\n" + "=" * 50)
    print("DONE!")
    print(f"Frames: 1-{n_frames} at {FPS} FPS")
    print("Press Space to play animation")
    print("=" * 50)


if __name__ == "__main__":
    main()
