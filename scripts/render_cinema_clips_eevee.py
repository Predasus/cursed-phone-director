"""
scripts/render_cinema_clips_eevee.py — Blender 4.5 EEVEE Next Cinema Clip Generator
===================================================================================

Renders the 10 moderately-cursed, 24 FPS vertical (480x854) starter clips for
Cursed Phone Director using the upgraded 65-FACS Blonde Mandy GLB rig:
  - Hardware EEVEE Next Raytraced GI + Soft Shadows + Volumetric Haze + 85mm/35mm DoF
  - Real Subsurface Scattering skin + Digital Emily 2K pores + 3-Tier Balayage Hair Cards
  - Catmull-Clark subdivided sculpted hands (5 RigAction morph targets)
  - 65-FACS subtle acting: Kubrick stare, silent lip-reading whispers, Darwin's grief,
    asymmetric ptosis, chin quiver, nostril breathing, Venetian blinds gobo & doorway props
"""

import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bpy
from mathutils import Euler, Vector

GLB_PATH = Path(r"C:\Users\chris\.gemini\antigravity\scratch\gta6-phone-tracker\scratch_rt_tex\mandy_realtime.glb")
OUT_DIR = Path(r"C:\Users\chris\.gemini\antigravity\scratch\cursed-phone-director\clips")
OUT_DIR.mkdir(parents=True, exist_ok=True)

W, H = 480, 854
FPS = 24
FRAMES = 96  # 4.0s @ 24fps seamless moody shots


def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def smoothstep(e0, e1, x):
    t = clamp((x - e0) / max(1e-6, e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def setup_scene_and_rig():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(GLB_PATH))

    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE_NEXT"
    sc.eevee.taa_render_samples = 16
    sc.eevee.use_raytracing = True
    sc.eevee.use_shadows = True
    sc.eevee.use_volumetric_shadows = True
    sc.eevee.volumetric_tile_size = "4"
    sc.render.resolution_x = W
    sc.render.resolution_y = H
    sc.render.resolution_percentage = 100
    sc.render.fps = FPS
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"

    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    sc.view_settings.exposure = 0.15

    # World with subtle volumetric dust scatter
    world = bpy.data.worlds.new("CinemaWorld")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.008, 0.010, 0.014, 1.0)
    bg.inputs["Strength"].default_value = 0.22
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = (0.72, 0.78, 0.86, 1.0)
    vol.inputs["Density"].default_value = 0.018
    vol.inputs["Anisotropy"].default_value = 0.58
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])

    # Upgrade imported materials specifically for Blender 4.5 EEVEE Next photorealism
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            continue
        n = mat.name

        if "Mandy_FaceSkin" in n or "Mandy_BackSkin" in n or "Mandy_HandSkin" in n:
            if "Subsurface Weight" in bsdf.inputs:
                bsdf.inputs["Subsurface Weight"].default_value = 0.85 if "Face" in n else 0.55
            if "Subsurface Scale" in bsdf.inputs:
                bsdf.inputs["Subsurface Scale"].default_value = 0.009
            if "Subsurface Radius" in bsdf.inputs:
                bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.34, 0.18)
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 0.14 if "Face" in n else 0.06
            if "Coat Roughness" in bsdf.inputs:
                bsdf.inputs["Coat Roughness"].default_value = 0.28
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.46
            for node in nt.nodes:
                if node.type == "NORMAL_MAP":
                    node.inputs["Strength"].default_value = 1.12

        elif "Mandy_HairCard" in n:
            mat.surface_render_method = "DITHERED"
            if "Roughness" in bsdf.inputs:
                bsdf.inputs["Roughness"].default_value = 0.36
            if "Anisotropic" in bsdf.inputs:
                bsdf.inputs["Anisotropic"].default_value = 0.65
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.55
            # Ensure sRGB image alpha drives BSDF Alpha cleanly
            tex_img = next((nd for nd in nt.nodes if nd.type == "TEX_IMAGE" and nd.image and nd.image.name.endswith(".png")), None)
            if tex_img:
                nt.links.new(tex_img.outputs["Alpha"], bsdf.inputs["Alpha"])

        elif "Mandy_ScalpCapMat" in n:
            mat.surface_render_method = "DITHERED"
            bsdf.inputs["Base Color"].default_value = (0.075, 0.052, 0.036, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.88
            vc = nt.nodes.new("ShaderNodeVertexColor")
            sep = nt.nodes.new("ShaderNodeSeparateColor")
            ramp = nt.nodes.new("ShaderNodeMapRange")
            ramp.inputs["From Min"].default_value = 0.32
            ramp.inputs["From Max"].default_value = 0.90
            nt.links.new(vc.outputs["Color"], sep.inputs["Color"])
            nt.links.new(sep.outputs["Red"], ramp.inputs["Value"])
            nt.links.new(ramp.outputs["Result"], bsdf.inputs["Alpha"])

        elif "Mandy_TaupeBrows" in n:
            mat.surface_render_method = "DITHERED"
            bsdf.inputs["Base Color"].default_value = (0.125, 0.088, 0.062, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.58
            bsdf.inputs["Alpha"].default_value = 0.54

        elif "Mandy_DarkLashes" in n:
            mat.surface_render_method = "DITHERED"
            bsdf.inputs["Base Color"].default_value = (0.015, 0.012, 0.011, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.30
            vc = nt.nodes.new("ShaderNodeVertexColor")
            sep = nt.nodes.new("ShaderNodeSeparateColor")
            mr = nt.nodes.new("ShaderNodeMapRange")
            mr.inputs["From Min"].default_value = 0.25
            mr.inputs["From Max"].default_value = 1.0
            mr.inputs["To Min"].default_value = 0.24
            mr.inputs["To Max"].default_value = 0.88
            nt.links.new(vc.outputs["Color"], sep.inputs["Color"])
            nt.links.new(sep.outputs["Blue"], mr.inputs["Value"])
            nt.links.new(mr.outputs["Result"], bsdf.inputs["Alpha"])

        elif "Mandy_Cornea" in n or "Mandy_Lacrimal" in n:
            mat.surface_render_method = "BLENDED"
            bsdf.inputs["Roughness"].default_value = 0.01
            bsdf.inputs["Coat Weight"].default_value = 1.0
            bsdf.inputs["Alpha"].default_value = 0.08 if "Cornea" in n else 0.20

        elif "Mandy_EyeOcclusion" in n:
            mat.surface_render_method = "BLENDED"
            bsdf.inputs["Base Color"].default_value = (0.03, 0.015, 0.018, 1.0)
            bsdf.inputs["Alpha"].default_value = 0.34

        elif "Mandy_HiddenSlot" in n:
            mat.surface_render_method = "BLENDED"
            bsdf.inputs["Alpha"].default_value = 0.0

        elif "Mandy_GoldChain" in n:
            bsdf.inputs["Base Color"].default_value = (0.88, 0.68, 0.28, 1.0)
            bsdf.inputs["Metallic"].default_value = 0.94
            bsdf.inputs["Roughness"].default_value = 0.20

        elif "Mandy_CoralTop" in n:
            bsdf.inputs["Base Color"].default_value = (0.42, 0.13, 0.09, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.88

        elif "Mandy_HandNails" in n:
            bsdf.inputs["Base Color"].default_value = (0.16, 0.02, 0.03, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.08
            bsdf.inputs["Coat Weight"].default_value = 1.0

    # Disable harsh shadows on brows, lashes, scalp cap & cornea
    for obj in bpy.data.objects:
        if obj.type == "MESH":
            nm = obj.name
            if any(k in nm for k in ("Brow", "Lash", "ScalpCap", "Tear")):
                obj.visible_shadow = False

    # Locate key rig objects
    head_piv = bpy.data.objects.get("HeadPivot")
    torso_piv = bpy.data.objects.get("TorsoPivot")
    tears_piv = bpy.data.objects.get("Mandy_TearsPivot")
    hand_l = bpy.data.objects.get("Mandy_L_HandGroup")
    hand_r = bpy.data.objects.get("Mandy_R_HandGroup")
    morph_objs = [o for o in bpy.data.objects if o.type == "MESH" and o.data.shape_keys]

    # Hide tears and hands offscreen by default
    if tears_piv:
        for ch in tears_piv.children:
            ch.hide_render = True
    for hg in (hand_l, hand_r):
        if hg:
            hg.scale = (0.78, 0.78, 0.78)
            hg.location = (0.5, -0.35, -1.2)

    # Architectural Environment Props (Back wall, Cracked Wooden Doorway, Venetian Blinds Gobo!)
    # 1. Matte Back Wall
    bpy.ops.mesh.primitive_plane_add(size=3.2, location=(0.0, 0.58, 0.0), rotation=(math.radians(90), 0, 0))
    wall = bpy.context.active_object
    wall.name = "Env_BackWall"
    w_mat = bpy.data.materials.new("Env_WallMat")
    w_mat.use_nodes = True
    w_bsdf = w_mat.node_tree.nodes["Principled BSDF"]
    w_bsdf.inputs["Base Color"].default_value = (0.025, 0.028, 0.034, 1.0)
    w_bsdf.inputs["Roughness"].default_value = 0.92
    wall.data.materials.append(w_mat)

    # 2. Cracked Doorway Slab + Brass Knob
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-1.4, -0.25, -0.02))
    door = bpy.context.active_object
    door.name = "Env_Door"
    door.scale = (0.46, 0.045, 1.65)
    d_mat = bpy.data.materials.new("Env_DoorMat")
    d_mat.use_nodes = True
    d_bsdf = d_mat.node_tree.nodes["Principled BSDF"]
    d_bsdf.inputs["Base Color"].default_value = (0.07, 0.042, 0.024, 1.0)
    d_bsdf.inputs["Roughness"].default_value = 0.72
    door.data.materials.append(d_mat)
    door.hide_render = True

    # 3. Venetian Blinds Slats (real 3D light-casting gobo slats!)
    blinds_col = bpy.data.collections.new("Env_Blinds")
    sc.collection.children.link(blinds_col)
    b_mat = bpy.data.materials.new("Env_BlindsMat")
    b_mat.use_nodes = True
    b_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.01, 0.01, 0.01, 1.0)
    blinds = []
    for i in range(11):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.55, -0.45, -0.28 + i * 0.055))
        slat = bpy.context.active_object
        slat.scale = (0.04, 0.95, 0.016)
        slat.rotation_euler = (0, math.radians(18), 0)
        slat.data.materials.append(b_mat)
        slat.hide_render = True
        blinds.append(slat)

    # Cinema Camera with dynamic eye-locked shallow depth of field
    cam_d = bpy.data.cameras.new("CinemaCam")
    cam_d.lens = 68.0
    cam_d.dof.use_dof = True
    cam_d.dof.focus_distance = 0.90
    cam_d.dof.aperture_fstop = 3.5
    cam = bpy.data.objects.new("CinemaCam", cam_d)
    sc.collection.objects.link(cam)
    sc.camera = cam

    # 5 Cinema Lights (Key Spot, Rim Area, Back Rim Area, Phone Fill Point, Overhead Volumetric Spot)
    def mk_light(name, ltype, loc, rot_deg, color, energy, size=0.35, spot_deg=42):
        ld = bpy.data.lights.new(name, type=ltype)
        ld.color = color
        ld.energy = energy
        if ltype == "AREA":
            ld.size = size
        elif ltype == "SPOT":
            ld.spot_size = math.radians(spot_deg)
            ld.spot_blend = 0.45
            ld.shadow_soft_size = size
        elif ltype == "POINT":
            ld.shadow_soft_size = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        sc.collection.objects.link(lo)
        return lo

    lights = {
        "key": mk_light("L_Key", "SPOT", (0.72, -0.78, 0.36), (68, 0, 42), (1.0, 0.86, 0.72), 45.0, 0.14, 48),
        "rim": mk_light("L_Rim", "AREA", (0.64, 0.42, 0.30), (74, 0, 134), (1.0, 0.42, 0.18), 38.0, 0.35),
        "back": mk_light("L_Back", "AREA", (-0.64, 0.38, 0.24), (78, 0, -132), (0.22, 0.62, 1.0), 26.0, 0.35),
        "phone": mk_light("L_Phone", "POINT", (0.0, -0.52, -0.14), (0, 0, 0), (0.58, 0.78, 1.0), 3.2, 0.18),
        "top": mk_light("L_Top", "SPOT", (0.0, -0.06, 1.15), (6, 0, 0), (0.92, 0.96, 1.0), 28.0, 0.12, 34),
    }

    return {
        "scene": sc, "world": world, "cam": cam, "lights": lights,
        "head_piv": head_piv, "torso_piv": torso_piv, "tears_piv": tears_piv,
        "hand_l": hand_l, "hand_r": hand_r, "morph_objs": morph_objs,
        "wall": wall, "door": door, "blinds": blinds,
    }


def set_morphs(rig, weights):
    for obj in rig["morph_objs"]:
        sk = obj.data.shape_keys.key_blocks
        for kb in sk:
            if kb.name == "Basis":
                continue
            kb.value = clamp(weights.get(kb.name, 0.0), 0.0, 1.25)


def set_hand(hg, visible, loc, rot_deg, pose_key=None, pose_val=1.0):
    if not hg:
        return
    if not visible:
        hg.location = (0.5, -0.35, -1.2)
        return
    hg.location = loc
    hg.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    for ch in hg.children:
        if ch.type == "MESH" and ch.data.shape_keys:
            for kb in ch.data.shape_keys.key_blocks:
                if kb.name == "Basis":
                    continue
                kb.value = pose_val if kb.name == pose_key else 0.0


def set_tears(rig, show, t):
    tp = rig["tears_piv"]
    if not tp:
        return
    for idx, ch in enumerate(tp.children):
        ch.hide_render = not show
        if show:
            slide = (t * 0.30 + idx * 0.27) % 1.0
            ch.location.z = -0.008 - slide * 0.022


def configure_shot_lighting(rig, cfg):
    sc = rig["scene"]
    sc.view_settings.exposure = cfg.get("exposure", 0.15)
    bg = rig["world"].node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*cfg.get("bg", (0.008, 0.010, 0.014)), 1.0)
    bg.inputs["Strength"].default_value = cfg.get("bg_str", 0.22)
    vol = rig["world"].node_tree.nodes["Principled Volume"]
    vol.inputs["Density"].default_value = cfg.get("vol_density", 0.018)

    w_bsdf = rig["wall"].data.materials[0].node_tree.nodes["Principled BSDF"]
    w_bsdf.inputs["Base Color"].default_value = (*cfg.get("wall_col", (0.022, 0.025, 0.032)), 1.0)

    rig["door"].hide_render = not cfg.get("show_door", False)
    if cfg.get("show_door"):
        rig["door"].location = (-0.235, -0.25, -0.02)
        rig["door"].rotation_euler = (0, 0, math.radians(-10))

    show_blinds = cfg.get("show_blinds", False)
    for slat in rig["blinds"]:
        slat.hide_render = not show_blinds

    for k, lo in rig["lights"].items():
        lc = cfg.get("lights", {}).get(k)
        if lc:
            lo.data.energy = lc["e"]
            lo.data.color = lc["c"]
            if "loc" in lc:
                lo.location = lc["loc"]
            if "rot" in lc:
                lo.rotation_euler = tuple(math.radians(a) for a in lc["rot"])
        else:
            lo.data.energy = 0.0


def render_clip(rig, filename, shot_cfg, frame_fn):
    t0 = time.time()
    configure_shot_lighting(rig, shot_cfg)
    cam = rig["cam"]
    cam.data.lens = shot_cfg.get("lens", 68.0)

    tmp_dir = Path(tempfile.mkdtemp(prefix="cpd_shot_"))
    sc = rig["scene"]
    for f in range(FRAMES):
        u = f / float(FRAMES - 1)
        t = f / float(FPS)
        frame_fn(rig, f, u, t)
        # Dynamic eye-locked autofocus: keeps Mandy's eyes razor-sharp while foreground hands/wall stay silky bokeh!
        cam.data.dof.focus_distance = max(0.35, abs(cam.location.y) - 0.09)
        sc.render.filepath = str(tmp_dir / f"f_{f:04d}.png")
        bpy.ops.render.render(write_still=True)

    out_mp4 = OUT_DIR / filename
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", str(FPS),
        "-i", str(tmp_dir / "f_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    for p in tmp_dir.glob("*.png"):
        p.unlink()
    tmp_dir.rmdir()
    mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
    print(f"[CINEMA] Rendered {filename:32s} ({FRAMES}f @ {FPS}fps, {mb:.2f} MB) in {time.time()-t0:.1f}s!", flush=True)


def make_shots():
    """10 cohesive, moderately-cursed GTA VI/A24 65-FACS cinema shots spanning Acts I -> V."""
    shots = []

    # 1. Bedroom Doorway Peek (Warm sodium hallway shaft, subtle Kubrick tilt, hand on doorframe)
    def fn_01(rig, f, u, t):
        s = smoothstep(0.10, 0.88, u)
        breath = math.sin(t * 1.9)
        rig["head_piv"].location = (lerp(-0.045, 0.012, s), -0.012, 0.092 + breath * 0.002)
        rig["head_piv"].rotation_euler = Euler((math.radians(-4), math.radians(lerp(-14, -3, s)), math.radians(lerp(12, 18, s))), "XYZ")
        rig["cam"].location = (0.0, lerp(-1.12, -0.96, s), 0.015)
        rig["cam"].rotation_euler = Euler((math.radians(90), 0, 0), "XYZ")
        set_morphs(rig, {
            "eyeBlink_L": 0.14 + (0.85 if 42 <= f <= 45 else 0.0),
            "eyeBlink_R": 0.14 + (0.85 if 42 <= f <= 45 else 0.0),
            "eyeWide_L": 0.35, "eyeWide_R": 0.32,
            "EyePitch_Up": 0.25, "eyeLookUp_L": 0.22, "eyeLookUp_R": 0.22,
            "Micro_NostrilFlare": 0.22 + 0.18 * max(0.0, breath),
            "Micro_Ptosis_L": 0.16,
            "mouthSmile_L": s * 0.38, "mouthSmile_R": s * 0.32, "cheekRaiser_L": s * 0.28,
            "Cursed_NeckElongate": s * 0.26, "Cursed_SkibidiGrin": s * 0.12,
        })
        set_hand(rig["hand_r"], True, (-0.055, -0.24, -0.10), (88, -14, -46), "Pose_Claw", 0.72)
        set_hand(rig["hand_l"], False, (0, 0, 0), (0, 0, 0))
        set_tears(rig, False, t)

    shots.append(("01_bedroom_doorway.mp4", {
        "exposure": 0.25, "show_door": True, "vol_density": 0.028, "lens": 68.0,
        "lights": {
            "key": {"e": 34.0, "c": (1.0, 0.74, 0.44), "loc": (0.82, -0.45, 0.34), "rot": (72, 0, 62)},
            "rim": {"e": 42.0, "c": (1.0, 0.56, 0.26), "loc": (0.58, 0.44, 0.26), "rot": (76, 0, 134)},
            "back": {"e": 14.0, "c": (0.18, 0.40, 0.85), "loc": (-0.65, 0.35, 0.22), "rot": (78, 0, -132)},
            "phone": {"e": 1.4, "c": (0.52, 0.72, 1.0)},
        },
    }, fn_01))

    # 2. Peephole Hallway (Tight bust framing — zero floating bust cutoff! Warm corridor bulb + Kubrick gaze + lip bite)
    def fn_02(rig, f, u, t):
        s = smoothstep(0.05, 0.92, u)
        breath = math.sin(t * 1.6)
        rig["head_piv"].location = (math.sin(t * 0.6) * 0.010, -0.012, 0.092 + breath * 0.002)
        rig["head_piv"].rotation_euler = Euler((math.radians(-7.5), math.radians(math.sin(t * 0.7) * 5), math.radians(lerp(-6, 9, s))), "XYZ")
        rig["cam"].location = (0.0, lerp(-1.02, -0.88, s), 0.015)
        rig["cam"].rotation_euler = Euler((math.radians(89), 0, 0), "XYZ")
        bite = smoothstep(0.35, 0.58, u) * (1.0 - smoothstep(0.76, 0.94, u))
        set_morphs(rig, {
            "browDown_L": 0.36, "browDown_R": 0.30,
            "eyeWide_L": 0.46, "eyeWide_R": 0.42,
            "EyePitch_Up": 0.44, "eyeLookUp_L": 0.38, "eyeLookUp_R": 0.38,
            "Micro_LipBite": bite * 0.65, "mouthRollLower": bite * 0.48, "mouthShrugLower": bite * 0.28,
            "jawLeft": 0.14 * s, "Micro_NostrilFlare": 0.18 + 0.16 * max(0.0, breath),
            "Micro_Ptosis_R": 0.14,
        })
        set_hand(rig["hand_l"], False, (0, 0, 0), (0, 0, 0))
        set_hand(rig["hand_r"], False, (0, 0, 0), (0, 0, 0))
        set_tears(rig, False, t)

    shots.append(("02_peephole_hallway.mp4", {
        "exposure": 0.30, "vol_density": 0.032, "lens": 64.0,
        "lights": {
            "top": {"e": 52.0, "c": (1.0, 0.82, 0.54), "loc": (0.0, -0.10, 1.05), "rot": (8, 0, 0)},
            "rim": {"e": 24.0, "c": (0.95, 0.62, 0.30), "loc": (0.58, 0.45, 0.28), "rot": (74, 0, 134)},
            "back": {"e": 16.0, "c": (0.28, 0.56, 0.72), "loc": (-0.60, 0.42, 0.24), "rot": (78, 0, -132)},
            "phone": {"e": 1.2, "c": (0.72, 0.80, 0.92)},
        },
    }, fn_02))

    # 3. 03:17 AM Porch IR Security Cam (Tighter doorbell framing — zero floating bust cutoff! Monochrome IR flood)
    def fn_03(rig, f, u, t):
        tick = 1.0 if (56 <= f <= 61) else 0.0
        rig["head_piv"].location = (0.0, -0.012, 0.092)
        rig["head_piv"].rotation_euler = Euler((math.radians(7.0), math.radians(tick * 6.5 + math.sin(t * 0.7) * 3), math.radians(-7.5 + tick * 5.0)), "XYZ")
        rig["cam"].location = (0.0, lerp(-0.94, -0.84, smoothstep(0.1, 0.9, u)), 0.075)
        rig["cam"].rotation_euler = Euler((math.radians(85), 0, 0), "XYZ")
        set_morphs(rig, {
            "eyeWide_L": 0.65, "eyeWide_R": 0.62,
            "EyePitch_Up": 0.30, "eyeLookUp_L": 0.28, "eyeLookUp_R": 0.28,
            "PupilDilate_L": 0.75, "PupilDilate_R": 0.75,
            "mouthSmile_L": 0.46 + tick * 0.18, "mouthSmile_R": 0.40 + tick * 0.14,
            "Cursed_SkibidiGrin": 0.14 + tick * 0.14,
            "jawOpen": 0.08 + tick * 0.18, "Micro_NostrilFlare": 0.28,
        })
        set_hand(rig["hand_l"], True, (0.115, -0.34, -0.105), (96, 12, 16), "Pose_Press", 0.75)
        set_hand(rig["hand_r"], False, (0, 0, 0), (0, 0, 0))
        set_tears(rig, False, t)

    shots.append(("03_porch_ir_0317.mp4", {
        "exposure": 0.35, "vol_density": 0.022, "lens": 64.0,
        "lights": {
            "key": {"e": 36.0, "c": (0.76, 1.0, 0.80), "loc": (0.14, -0.88, 0.34), "rot": (74, 0, 8)},
            "rim": {"e": 18.0, "c": (0.62, 0.92, 0.68), "loc": (0.60, 0.36, 0.34), "rot": (74, 0, 134)},
            "phone": {"e": 2.4, "c": (0.70, 1.0, 0.78)},
        },
    }, fn_03))

    # 4. Phone Glass Watcher (Replaces old clay hands! Both subdivided hands gently touch inside of phone glass)
    def fn_04(rig, f, u, t):
        s = smoothstep(0.12, 0.78, u)
        breath = math.sin(t * 2.0)
        rig["head_piv"].location = (0.0, -0.012, 0.092 + breath * 0.002)
        rig["head_piv"].rotation_euler = Euler((math.radians(-3.5), math.radians(math.sin(t * 1.1) * 5.5), math.radians(math.cos(t * 0.9) * 4.5)), "XYZ")
        rig["cam"].location = (0.0, lerp(-1.06, -0.94, s), -0.01)
        rig["cam"].rotation_euler = Euler((math.radians(90), 0, 0), "XYZ")
        set_morphs(rig, {
            "browInnerUp_L": 0.34, "browInnerUp_R": 0.30,
            "eyeBlink_L": 0.16 + (0.9 if 30 <= f <= 33 else 0.0),
            "eyeBlink_R": 0.16 + (0.9 if 30 <= f <= 33 else 0.0),
            "EyePitch_Down": 0.24 * (1.0 - s), "eyeLookDown_L": 0.22 * (1.0 - s), "eyeLookDown_R": 0.22 * (1.0 - s),
            "jawOpen": 0.10 + 0.08 * s, "mouthUpperUp_L": 0.08, "mouthLowerDown_L": 0.10,
            "cheekPuff_L": 0.12 * max(0.0, -breath), "cheekPuff_R": 0.12 * max(0.0, -breath),
            "Micro_NostrilFlare": 0.25 * max(0.0, breath),
        })
        set_hand(rig["hand_l"], True, (0.118, lerp(-0.24, -0.34, s), lerp(-0.22, -0.11, s)), (92, 14, 14), "Pose_Press", 0.85)
        set_hand(rig["hand_r"], True, (-0.118, lerp(-0.24, -0.34, s), lerp(-0.24, -0.12, s)), (92, -14, -14), "Pose_Press", 0.85)
        set_tears(rig, False, t)

    shots.append(("04_phone_glass_watcher.mp4", {
        "exposure": 0.22, "vol_density": 0.020, "lens": 64.0,
        "lights": {
            "phone": {"e": 9.5, "c": (0.58, 0.80, 1.0), "loc": (0.0, -0.52, -0.10)},
            "rim": {"e": 34.0, "c": (0.28, 0.70, 1.0), "loc": (0.62, 0.42, 0.28), "rot": (74, 0, 134)},
            "back": {"e": 22.0, "c": (0.96, 0.42, 0.24), "loc": (-0.62, 0.40, 0.24), "rot": (78, 0, -132)},
        },
    }, fn_04))

    # 5. Smile Clinical Bright Dread (Sterile white kitchen light, razor-sharp pores & balayage, serene barely-too-wide smile!)
    def fn_05(rig, f, u, t):
        s = smoothstep(0.10, 0.88, u)
        rig["head_piv"].location = (0.0, -0.012, 0.092)
        rig["head_piv"].rotation_euler = Euler((math.radians(lerp(2.0, -6.5, s)), math.radians(math.sin(t * 0.5) * 3.0), math.radians(lerp(-2.0, 16.5, s))), "XYZ")
        rig["cam"].location = (0.0, lerp(-1.04, -0.88, s), 0.01)
        rig["cam"].rotation_euler = Euler((math.radians(90), 0, 0), "XYZ")
        set_morphs(rig, {
            "cheekSquint_L": 0.48, "cheekSquint_R": 0.44,
            "cheekRaiser_L": 0.44, "cheekRaiser_R": 0.40,
            "eyeSquint_L": 0.22, "eyeSquint_R": 0.20,
            "eyeWide_L": 0.36, "eyeWide_R": 0.34,
            "mouthSmile_L": 0.64, "mouthSmile_R": 0.58,
            "mouthDimple_L": 0.28, "mouthDimple_R": 0.24,
            "Cursed_SkibidiGrin": 0.08 + s * 0.16,
            "Micro_Ptosis_L": 0.08,
        })
        set_hand(rig["hand_l"], False, (0, 0, 0), (0, 0, 0))
        set_hand(rig["hand_r"], False, (0, 0, 0), (0, 0, 0))
        set_tears(rig, False, t)

    shots.append(("05_clinical_smile_dread.mp4", {
        "exposure": 0.10, "bg": (0.36, 0.40, 0.42), "bg_str": 0.85, "wall_col": (0.76, 0.80, 0.82),
        "vol_density": 0.004, "lens": 74.0,
        "lights": {
            "key": {"e": 32.0, "c": (0.96, 0.99, 1.0), "loc": (0.32, -0.92, 0.24), "rot": (78, 0, 18)},
            "top": {"e": 42.0, "c": (0.95, 0.99, 1.0), "loc": (0.0, -0.16, 1.08), "rot": (10, 0, 0)},
            "rim": {"e": 22.0, "c": (0.90, 0.96, 1.0), "loc": (0.62, 0.42, 0.30), "rot": (74, 0, 134)},
            "back": {"e": 18.0, "c": (0.92, 0.97, 1.0), "loc": (-0.62, 0.42, 0.28), "rot": (76, 0, -132)},
        },
    }, fn_05))

    # 6. Silent Lip-Reading Whisper ("Ja-son... look at me..." using 12 ARKit visemes + throat swallow!)
    def fn_06(rig, f, u, t):
        vis_seq = [
            (0.00, {"jawOpen": 0.04, "mouthClose": 0.30}),
            (0.14, {"jawOpen": 0.14, "mouthStretch_L": 0.32, "mouthStretch_R": 0.30, "mouthUpperUp_L": 0.14}),  # Ja-
            (0.28, {"jawOpen": 0.26, "mouthFunnel": 0.48, "mouthPucker": 0.24}),                                 # -son
            (0.42, {"jawOpen": 0.02, "mouthClose": 0.52, "mouthPress_L": 0.42, "mouthPress_R": 0.40, "Micro_ThroatSwallow": 0.68}),
            (0.56, {"jawOpen": 0.18, "mouthFunnel": 0.54, "mouthPucker": 0.50, "jawForward": 0.10}),             # look
            (0.70, {"jawOpen": 0.28, "mouthLowerDown_L": 0.26, "mouthLowerDown_R": 0.24}),                       # at
            (0.84, {"jawOpen": 0.12, "mouthStretch_L": 0.34, "mouthStretch_R": 0.32, "mouthSmile_L": 0.22}),     # me...
            (1.00, {"jawOpen": 0.02, "mouthClose": 0.28, "Micro_LipBite": 0.32}),
        ]
        # Linear interpolate between keyframes
        k0, k1 = vis_seq[0], vis_seq[-1]
        for i in range(len(vis_seq) - 1):
            if vis_seq[i][0] <= u <= vis_seq[i + 1][0]:
                k0, k1 = vis_seq[i], vis_seq[i + 1]
                break
        a = smoothstep(k0[0], k1[0], u)
        w = {
            "eyeBlink_L": 0.15 + (0.88 if 64 <= f <= 67 else 0.0),
            "eyeBlink_R": 0.15 + (0.88 if 64 <= f <= 67 else 0.0),
            "browInnerUp_L": 0.26, "browInnerUp_R": 0.22,
            "Micro_NostrilFlare": 0.24 + 0.18 * math.sin(t * 2.4),
            "cheekPuff_L": 0.16 * max(0.0, math.sin(t * 1.8)), "cheekPuff_R": 0.16 * max(0.0, math.sin(t * 1.8)),
        }
        for key in set(k0[1]) | set(k1[1]):
            w[key] = lerp(k0[1].get(key, 0.0), k1[1].get(key, 0.0), a)

        rig["head_piv"].location = (0.0, -0.012, 0.092)
        rig["head_piv"].rotation_euler = Euler((math.radians(-2.5), math.radians(math.sin(t * 0.8) * 4.0), math.radians(math.sin(t * 0.5) * 5.0)), "XYZ")
        rig["cam"].location = (0.0, lerp(-0.98, -0.84, smoothstep(0.05, 0.92, u)), 0.005)
        rig["cam"].rotation_euler = Euler((math.radians(90), 0, 0), "XYZ")
        set_morphs(rig, w)
        set_hand(rig["hand_l"], False, (0, 0, 0), (0, 0, 0))
        set_hand(rig["hand_r"], False, (0, 0, 0), (0, 0, 0))
        set_tears(rig, False, t)

    shots.append(("06_silent_whisper_glass.mp4", {
        "exposure": 0.22, "vol_density": 0.024, "lens": 76.0,
        "lights": {
            "key": {"e": 24.0, "c": (0.82, 0.90, 1.0), "loc": (-0.42, -0.85, 0.20), "rot": (76, 0, -26)},
            "rim": {"e": 48.0, "c": (1.0, 0.44, 0.18), "loc": (0.60, 0.42, 0.28), "rot": (74, 0, 134)},
            "back": {"e": 34.0, "c": (0.16, 0.72, 1.0), "loc": (-0.62, 0.38, 0.24), "rot": (78, 0, -132)},
            "phone": {"e": 3.5, "c": (0.55, 0.76, 1.0)},
        },
    }, fn_06))

    # 7. Venetian Blinds Shush (Real 3D blind slats casting hard shadow bars + crimson rim + sculpted shush hand!)
    def fn_07(rig, f, u, t):
        s = smoothstep(0.15, 0.65, u)
        rig["head_piv"].location = (0.0, -0.012, 0.092)
        rig["head_piv"].rotation_euler = Euler((math.radians(-4.5), math.radians(math.sin(t * 0.9) * 4.0), math.radians(-6.5)), "XYZ")
        rig["cam"].location = (0.0, lerp(-1.04, -0.92, s), 0.0)
        rig["cam"].rotation_euler = Euler((math.radians(90), 0, 0), "XYZ")
        set_morphs(rig, {
            "browDown_L": 0.48, "browDown_R": 0.44,
            "eyeSquint_L": 0.26, "eyeSquint_R": 0.22,
            "mouthPucker": 0.34 * s, "mouthFunnel": 0.18 * s,
            "Micro_Ptosis_L": 0.14, "Micro_NostrilFlare": 0.24,
        })
        set_hand(rig["hand_r"], True, (-0.012, -0.265, lerp(-0.24, -0.105, s)), (94, -4, 146), "Pose_Shush", 1.0)
        set_hand(rig["hand_l"], False, (0, 0, 0), (0, 0, 0))
        set_tears(rig, False, t)

    shots.append(("07_venetian_blinds_shush.mp4", {
        "exposure": 0.28, "show_blinds": True, "vol_density": 0.026, "lens": 68.0,
        "lights": {
            "key": {"e": 68.0, "c": (1.0, 0.24, 0.20), "loc": (1.05, -0.62, 0.26), "rot": (76, 0, 56)},
            "rim": {"e": 34.0, "c": (1.0, 0.32, 0.18), "loc": (0.64, 0.42, 0.28), "rot": (74, 0, 134)},
            "back": {"e": 18.0, "c": (0.20, 0.48, 0.92), "loc": (-0.64, 0.38, 0.24), "rot": (78, 0, -132)},
            "phone": {"e": 1.6, "c": (0.58, 0.74, 0.98)},
        },
    }, fn_07))

    # 8. Hereditary Dark-Corner Adaptation (Near-black lurker slowly emerging into cold phone glint)
    def fn_08(rig, f, u, t):
        emerge = smoothstep(0.18, 0.86, u)
        rig["lights"]["phone"].data.energy = lerp(0.5, 5.2, smoothstep(0.55, 0.85, u))
        rig["head_piv"].location = (lerp(-0.055, -0.008, emerge), -0.012, 0.092)
        rig["head_piv"].rotation_euler = Euler((math.radians(lerp(-7, 2, emerge)), math.radians(lerp(-16, -2, emerge)), math.radians(lerp(8, -10, emerge))), "XYZ")
        rig["cam"].location = (0.0, lerp(-1.18, -0.88, emerge), 0.01)
        rig["cam"].rotation_euler = Euler((math.radians(90), 0, 0), "XYZ")
        set_morphs(rig, {
            "eyeWide_L": 0.44 + emerge * 0.24, "eyeWide_R": 0.40 + emerge * 0.22,
            "PupilDilate_L": 0.72, "PupilDilate_R": 0.72,
            "mouthSmile_L": emerge * 0.36, "mouthSmile_R": emerge * 0.28,
            "mouthDimple_L": emerge * 0.28, "Cursed_SkibidiGrin": emerge * 0.12,
        })
        set_hand(rig["hand_l"], False, (0, 0, 0), (0, 0, 0))
        set_hand(rig["hand_r"], False, (0, 0, 0), (0, 0, 0))
        set_tears(rig, False, t)

    shots.append(("08_hereditary_corner_shadow.mp4", {
        "exposure": 0.10, "bg": (0.002, 0.003, 0.005), "bg_str": 0.06, "vol_density": 0.025, "lens": 66.0,
        "lights": {
            "rim": {"e": 22.0, "c": (0.36, 0.54, 0.88), "loc": (0.66, 0.46, 0.32), "rot": (74, 0, 134)},
            "phone": {"e": 0.6, "c": (0.64, 0.82, 1.0), "loc": (0.0, -0.50, -0.10)},
        },
    }, fn_08))

    # 9. Rainy Leonida Grief -> Hollow Stare (3D Tears, Darwin's Grief Muscle AU1+AU4, Chin Quiver AU17!)
    def fn_09(rig, f, u, t):
        shift = smoothstep(0.54, 0.82, u)
        cry = 1.0 - shift
        quiver = 0.5 + 0.5 * math.sin(t * 28.0)
        rig["head_piv"].location = (0.0, -0.012, 0.092)
        rig["head_piv"].rotation_euler = Euler((math.radians(lerp(-5.5, 3.0, shift)), math.radians(math.sin(t * 0.9) * 4.5), math.radians(lerp(5.0, -11.0, shift))), "XYZ")
        rig["cam"].location = (0.0, lerp(-1.02, -0.88, shift), 0.005)
        rig["cam"].rotation_euler = Euler((math.radians(90), 0, 0), "XYZ")
        set_morphs(rig, {
            "browInnerUp_L": cry * 0.66, "browInnerUp_R": cry * 0.60,
            "browDown_L": cry * 0.42, "browDown_R": cry * 0.38,
            "mouthFrown_L": cry * 0.52, "mouthFrown_R": cry * 0.46,
            "mouthShrugLower": cry * (0.32 + 0.22 * quiver),
            "mouthSmile_L": shift * 0.54, "mouthSmile_R": shift * 0.48,
            "cheekRaiser_L": shift * 0.42, "cheekRaiser_R": shift * 0.38,
            "eyeWide_L": shift * 0.42, "eyeWide_R": shift * 0.38,
            "Cursed_SkibidiGrin": shift * 0.16,
            "Micro_NostrilFlare": cry * 0.35,
        })
        set_hand(rig["hand_l"], False, (0, 0, 0), (0, 0, 0))
        set_hand(rig["hand_r"], False, (0, 0, 0), (0, 0, 0))
        set_tears(rig, True, t)

    shots.append(("09_rainy_grief_quiver.mp4", {
        "exposure": 0.24, "vol_density": 0.022, "lens": 72.0,
        "lights": {
            "key": {"e": 22.0, "c": (0.76, 0.88, 1.0), "loc": (-0.54, -0.82, 0.28), "rot": (72, 0, -32)},
            "rim": {"e": 48.0, "c": (1.0, 0.50, 0.20), "loc": (0.60, 0.42, 0.30), "rot": (74, 0, 134)},
            "back": {"e": 34.0, "c": (0.14, 0.68, 1.0), "loc": (-0.64, 0.38, 0.24), "rot": (78, 0, -132)},
            "phone": {"e": 3.4, "c": (0.48, 0.78, 1.0)},
        },
    }, fn_09))

    # 10. Overhead Interrogation Cone (Volumetric top spotlight + Hitchcock dolly-zoom + restrained tense jaw!)
    def fn_10(rig, f, u, t):
        b = smoothstep(0.16, 0.78, u)
        rig["cam"].data.lens = lerp(52.0, 82.0, b)
        rig["cam"].location = (0.0, lerp(-0.88, -1.24, b), 0.0)
        rig["cam"].rotation_euler = Euler((math.radians(90), 0, 0), "XYZ")
        rig["head_piv"].location = (0.0, -0.012, 0.092)
        rig["head_piv"].rotation_euler = Euler((math.radians(lerp(-4, 6.5, b)), math.radians(math.sin(t * 1.1) * 3.0), math.radians(math.sin(t * 0.8) * 5.0)), "XYZ")
        set_morphs(rig, {
            "browInnerUp_L": b * 0.54, "browInnerUp_R": b * 0.50,
            "browOuterUp_L": b * 0.44, "browOuterUp_R": b * 0.46,
            "eyeWide_L": 0.42 + b * 0.32, "eyeWide_R": 0.38 + b * 0.30,
            "jawOpen": b * 0.56, "mouthStretch_L": b * 0.48, "mouthStretch_R": b * 0.44,
            "mouthUpperUp_L": b * 0.22, "mouthUpperUp_R": b * 0.22,
            "mouthLowerDown_L": b * 0.32, "mouthLowerDown_R": b * 0.32,
            "Cursed_UncannyScream": b * 0.36, "Cursed_NeckElongate": b * 0.18,
            "PupilDilate_L": 0.82, "PupilDilate_R": 0.82,
        })
        set_hand(rig["hand_l"], True, (0.118, -0.33, -0.12 + b * 0.025), (92, 14, 16), "Pose_Press", 0.90)
        set_hand(rig["hand_r"], True, (-0.118, -0.33, -0.12 + b * 0.025), (92, -14, -16), "Pose_Press", 0.90)
        set_tears(rig, False, t)

    shots.append(("10_interrogation_cone_signal.mp4", {
        "exposure": 0.32, "vol_density": 0.042, "lens": 52.0,
        "lights": {
            "top": {"e": 92.0, "c": (0.86, 0.94, 1.0), "loc": (0.0, -0.08, 1.12), "rot": (6, 0, 0)},
            "rim": {"e": 24.0, "c": (0.98, 0.38, 0.20), "loc": (0.64, 0.40, 0.26), "rot": (76, 0, 134)},
            "phone": {"e": 1.8, "c": (0.58, 0.78, 1.0)},
        },
    }, fn_10))

    return shots


def main():
    t_all = time.time()
    only = set()
    if "--only" in sys.argv:
        idx = sys.argv.index("--only")
        if idx + 1 < len(sys.argv):
            only = {p.strip() for p in sys.argv[idx + 1].split(",") if p.strip()}

    print("[CINEMA] Setting up Blender 4.5 EEVEE Next Raytraced Pipeline + 65-FACS Blonde Mandy...", flush=True)
    rig = setup_scene_and_rig()

    if not only:
        for old in OUT_DIR.glob("*.mp4"):
            old.unlink()

    for fname, cfg, fn in make_shots():
        if only and not any(fname.startswith(tok) for tok in only):
            continue
        render_clip(rig, fname, cfg, fn)
    print(f"[CINEMA] Selected cinema clips rendered cleanly in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
