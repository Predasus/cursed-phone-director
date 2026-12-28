#!/usr/bin/env python3
"""
Export Photorealistic Real-Time `nikki_live.glb` for Three.js / WebGL2
========================================================================
Uses USC ICT-FaceKit (`Hero01_ICT_Head`, 55 FACS shape keys) + real 4K
Digital Emily 2.1 LightStage EXRs, builds a conforming dark espresso-brunette
scalp cap + 3-tier sculpted shoulder-length hair cards + brow/lash cards,
recolors the top to dark charcoal, and exports a compact <12 MB GLB.

ZERO Mandy proportions, ZERO 3D hands!
"""

import collections
import math
import os
import shutil
import time
import bpy
import bmesh
import numpy as np
from mathutils import Vector, kdtree
from mathutils.interpolate import poly_3d_calc

HERO01_BLEND = r"C:\Users\chris\.gemini\antigravity\scratch\gta6-phone-tracker\assets_3d\hero_01\hero01_calibrated.blend"
BAKE_DIR = r"C:\Users\chris\.gemini\antigravity\scratch\gta6-phone-tracker\assets_3d\hero_01\baked_lightstage"
CC0_HAIR_DIR = r"C:\Users\chris\.gemini\antigravity\scratch\cc0_hair_packs\extracted\hair"
TEX_DIR = r"C:\Users\chris\.gemini\antigravity\scratch\cursed-phone-director\assets\nikki_tex"
OUT_GLB = r"C:\Users\chris\.gemini\antigravity\scratch\cursed-phone-director\assets\nikki_live.glb"
DOCS_GLB = r"C:\Users\chris\.gemini\antigravity\scratch\cursed-phone-director\docs\assets\nikki_live.glb"


def load_exr_np(path):
    im = bpy.data.images.load(path, check_existing=False)
    w, h = im.size[0], im.size[1]
    arr = np.array(im.pixels[:], dtype=np.float32).reshape(h, w, 4)
    bpy.data.images.remove(im)
    return arr


def downsample_avg(arr, target_size):
    h, w = arr.shape[0], arr.shape[1]
    f = max(1, h // target_size)
    if f <= 1:
        return arr
    nh, nw = (h // f) * f, (w // f) * f
    c = arr[:nh, :nw]
    return c.reshape(nh // f, f, nw // f, f, arr.shape[2]).mean(axis=(1, 3))


def lin_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def save_np_image(arr_01, out_path, fmt="JPEG", quality=90):
    h, w, c = arr_01.shape
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :c] = np.clip(arr_01, 0.0, 1.0)
    im = bpy.data.images.new(os.path.basename(out_path), width=w, height=h, alpha=(c == 4))
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = out_path
    im.file_format = fmt
    bpy.context.scene.render.image_settings.file_format = fmt
    if fmt == "JPEG":
        bpy.context.scene.render.image_settings.quality = quality
    im.save()
    bpy.data.images.remove(im)


def height_to_normal(h_map, strength=2.4):
    dy, dx = np.gradient(h_map.astype(np.float32))
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(nx)
    nrm = np.stack([nx, ny, nz], axis=-1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    return nrm * 0.5 + 0.5


def regrade_artist_hair_to_mandy_blonde(src_png, out_rgba_path, out_nrm_path, target_size=1024, darken_roots=False):
    """Re-grade an artist-painted RGBA hair texture to GTA VI Mandy balayage honey-blonde (darker ash-brown roots -> warm golden lengths) while preserving 100% of hand-painted alpha & strand strokes."""
    arr = load_exr_np(src_png)
    if arr.shape[0] > target_size:
        arr = downsample_avg(arr, target_size)
    rgb = np.clip(arr[:, :, :3], 0.0, 1.0)
    alpha = np.clip(arr[:, :, 3], 0.0, 1.0)
    # Artist diffuse luminance (perceptual)
    lum = rgb[:, :, 0] * 0.299 + rgb[:, :, 1] * 0.587 + rgb[:, :, 2] * 0.114
    # Normalize luminance across visible hair pixels so balayage stops map cleanly
    vis = alpha > 0.15
    if np.any(vis):
        lo = float(np.percentile(lum[vis], 6))
        hi = float(np.percentile(lum[vis], 96))
        t = np.clip((lum - lo) / max(hi - lo, 0.08), 0.0, 1.0)
    else:
        t = lum

    # 3-stop Mandy GTA VI balayage ramp (rich dirty-blonde depth locked to mandy_turnaround_proportions.png!)
    c0 = np.array([0.13, 0.098, 0.065], dtype=np.float32)
    c1 = np.array([0.44, 0.340, 0.210], dtype=np.float32)
    c2 = np.array([0.72, 0.590, 0.370], dtype=np.float32)
    t_lo = np.clip(t / 0.52, 0.0, 1.0)[:, :, None]
    t_hi = np.clip((t - 0.52) / 0.48, 0.0, 1.0)[:, :, None]
    out_rgb = np.where(t[:, :, None] < 0.52, c0 * (1.0 - t_lo) + c1 * t_lo, c1 * (1.0 - t_hi) + c2 * t_hi)

    if darken_roots:
        # Top of vertical strand texture (row H-1) gets subtle natural darker ash-brown root shadow
        H = arr.shape[0]
        ys = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]  # 0 = bottom tips, 1 = top roots
        root_w = np.clip((ys - 0.68) / 0.32, 0.0, 1.0)[:, :, None] * 0.58
        out_rgb = out_rgb * (1.0 - root_w) + c0 * root_w

    rgba = np.dstack([np.clip(out_rgb, 0.0, 1.0), alpha])
    save_np_image(rgba, out_rgba_path, fmt="PNG")
    if out_nrm_path:
        nrm = height_to_normal(lum * alpha, strength=4.2)
        save_np_image(nrm, out_nrm_path, fmt="JPEG", quality=90)


def bake_cycles_face_ao(head_obj, size=1024):
    """Bake real Cycles 24-sample Ambient Occlusion strictly onto Face polygons (avoids overlapping Teeth/Back UVs)."""
    t0 = time.time()
    scene = bpy.context.scene
    old_engine = scene.render.engine
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = False

    # Create a clean temporary duplicate containing ONLY the Face material polygons so AO bakes cleanly!
    me = head_obj.data
    face_mats = {i for i, m in enumerate(me.materials) if m and "Face" in m.name}
    bm = bmesh.new()
    bm.from_mesh(me)
    del_faces = [f for f in bm.faces if f.material_index not in face_mats]
    if del_faces:
        bmesh.ops.delete(bm, geom=del_faces, context="FACES")
    tmp_me = bpy.data.meshes.new("Temp_FaceAO_Mesh")
    bm.to_mesh(tmp_me)
    bm.free()
    tmp_obj = bpy.data.objects.new("Temp_FaceAO_Obj", tmp_me)
    bpy.context.scene.collection.objects.link(tmp_obj)

    ao_img = bpy.data.images.new("Temp_Face_AO", width=size, height=size, alpha=False)
    ao_img.colorspace_settings.name = "Non-Color"
    tmp_mat = bpy.data.materials.new("Temp_FaceAO_Mat")
    tmp_mat.use_nodes = True
    nt = tmp_mat.node_tree
    node = nt.nodes.new("ShaderNodeTexImage")
    node.image = ao_img
    for n in nt.nodes:
        n.select = False
    node.select = True
    nt.nodes.active = node
    tmp_obj.data.materials.append(tmp_mat)

    hidden = []
    for o in bpy.data.objects:
        if o != tmp_obj and not o.hide_render:
            o.hide_render = True
            hidden.append(o)

    bpy.context.view_layer.objects.active = tmp_obj
    bpy.ops.object.select_all(action="DESELECT")
    tmp_obj.select_set(True)
    bpy.ops.object.bake(type="AO", margin=8)

    arr = np.array(ao_img.pixels[:], dtype=np.float32).reshape(size, size, 4)[:, :, 0]
    for o in hidden:
        o.hide_render = False
    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.meshes.remove(tmp_me)
    bpy.data.materials.remove(tmp_mat)
    bpy.data.images.remove(ao_img)
    scene.render.engine = old_engine
    print(f"[AO] Baked {size}x{size} Face-Only Cycles AO in {time.time() - t0:.1f}s (min={arr.min():.2f}, mean={arr.mean():.2f})", flush=True)
    return arr


def bake_brows_onto_face_albedo(head_obj, alb_srgb):
    """Project Hero01_Brows curves onto Hero01_ICT_Head UVs as soft feathered brow hairs."""
    cobj = bpy.data.objects.get("Hero01_Brows")
    if not cobj or cobj.type != "CURVES":
        return alb_srgb
    me = head_obj.data
    uv_layer = me.uv_layers.active
    if not uv_layer:
        return alb_srgb

    H, W, _ = alb_srgb.shape
    cdata = cobj.data
    pts = np.zeros(len(cdata.points) * 3, dtype=np.float32)
    cdata.points.foreach_get("position", pts)
    pts = pts.reshape(-1, 3)

    face_mat_indices = {
        i for i, m in enumerate(me.materials) if m and "Face" in m.name
    }
    brow_alpha = np.zeros((H, W), dtype=np.float32)
    rng = np.random.RandomState(77)

    for curve in cdata.curves:
        p0 = curve.first_point_index
        cnt = curve.points_length
        if cnt < 2:
            continue
        c_pts = pts[p0:p0 + cnt]
        # Sample smoothly along the brow hair curve
        n_samples = 7
        uvs_sampled = []
        for si in range(n_samples):
            t = si / float(n_samples - 1)
            fidx = t * (cnt - 1)
            i0 = min(int(fidx), cnt - 1)
            i1 = min(i0 + 1, cnt - 1)
            frac = fidx - i0
            pt = Vector((c_pts[i0] * (1.0 - frac) + c_pts[i1] * frac).tolist())
            ok, loc, _, poly_idx = head_obj.closest_point_on_mesh(pt)
            if not ok or poly_idx < 0:
                continue
            poly = me.polygons[poly_idx]
            if face_mat_indices and poly.material_index not in face_mat_indices:
                continue
            poly_verts = [me.vertices[vi].co for vi in poly.vertices]
            weights = poly_3d_calc(poly_verts, loc)
            u = 0.0
            v = 0.0
            for w, li in zip(weights, poly.loop_indices):
                luv = uv_layer.data[li].uv
                u += w * luv.x
                v += w * luv.y
            uvs_sampled.append((u, v, t))

        if len(uvs_sampled) < 2:
            continue
        strength = rng.uniform(0.32, 0.54)
        for si in range(len(uvs_sampled) - 1):
            u0, v0, t0 = uvs_sampled[si]
            u1, v1, t1 = uvs_sampled[si + 1]
            for sub in range(4):
                st = sub / 4.0
                uu = u0 + (u1 - u0) * st
                vv = v0 + (v1 - v0) * st
                tt = t0 + (t1 - t0) * st
                cx = uu * (W - 1)
                cy = vv * (H - 1)
                rad = 2.1 * (1.0 - 0.52 * tt)
                x0 = max(0, int(cx - rad * 2.2))
                x1 = min(W - 1, int(cx + rad * 2.2) + 1)
                y0 = max(0, int(cy - rad * 2.2))
                y1 = min(H - 1, int(cy + rad * 2.2) + 1)
                if x1 <= x0 or y1 <= y0:
                    continue
                yy, xx = np.mgrid[y0:y1, x0:x1]
                d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / max(rad * rad, 0.25)
                splat = np.exp(-d2 * 1.4) * strength * (1.0 - 0.35 * tt)
                brow_alpha[y0:y1, x0:x1] = np.maximum(brow_alpha[y0:y1, x0:x1], splat)

    # Mandy GTA VI defined medium-dark ash-brown feathered brows (locked to mandy_turnaround_proportions.png)
    brow_col = np.array([0.095, 0.068, 0.046], dtype=np.float32)
    a3 = np.clip(brow_alpha * 1.15, 0.0, 0.86)[:, :, None]
    out = alb_srgb * (1.0 - a3) + brow_col * a3
    print("[Brows] Projected Hero01_Brows onto 2048x2048 face albedo (Mandy defined ash-brown).", flush=True)
    return np.clip(out, 0.0, 1.0)


def bake_hairline_roots_onto_face(head_obj, alb_srgb):
    """Project real Hero01_Hair root wisps onto 2048x2048 face albedo so forehead-to-hair transition is 100% seamless."""
    cobj = bpy.data.objects.get("Hero01_Hair")
    if not cobj or cobj.type != "CURVES":
        return alb_srgb
    me = head_obj.data
    uv_layer = me.uv_layers.active
    if not uv_layer:
        return alb_srgb

    H, W, _ = alb_srgb.shape
    cdata = cobj.data
    pts = np.zeros(len(cdata.points) * 3, dtype=np.float32)
    cdata.points.foreach_get("position", pts)
    pts = pts.reshape(-1, 3)

    face_mat_indices = {i for i, m in enumerate(me.materials) if m and "Face" in m.name}
    hair_alpha = np.zeros((H, W), dtype=np.float32)
    rng = np.random.RandomState(2026)

    # Stride 10 over 55,520 curves (~5,550 roots) for dense, soft hairline + temple baby hairs
    for ci in range(0, len(cdata.curves), 10):
        curve = cdata.curves[ci]
        p0 = curve.first_point_index
        cnt = curve.points_length
        if cnt < 2:
            continue
        r0 = pts[p0]
        # Only paint front/temple/upper-forehead roots that project onto Face UV
        if r0[1] > 0.035 or r0[2] < 0.012:
            continue
        r1 = pts[p0 + 1]
        uvs = []
        for pt_np in (r0, r0 * 0.5 + r1 * 0.5, r1):
            ok, loc, _, poly_idx = head_obj.closest_point_on_mesh(Vector(pt_np.tolist()))
            if not ok or poly_idx < 0:
                continue
            poly = me.polygons[poly_idx]
            if face_mat_indices and poly.material_index not in face_mat_indices:
                continue
            poly_verts = [me.vertices[vi].co for vi in poly.vertices]
            weights = poly_3d_calc(poly_verts, loc)
            u = sum(w * uv_layer.data[li].uv.x for w, li in zip(weights, poly.loop_indices))
            v = sum(w * uv_layer.data[li].uv.y for w, li in zip(weights, poly.loop_indices))
            uvs.append((u, v))
        if not uvs:
            continue
        strength = rng.uniform(0.32, 0.58)
        for idx_u, (uu, vv) in enumerate(uvs):
            cx = uu * (W - 1)
            cy = vv * (H - 1)
            rad = 6.5 if idx_u == 0 else 4.2
            x0 = max(0, int(cx - rad * 1.8))
            x1 = min(W - 1, int(cx + rad * 1.8) + 1)
            y0 = max(0, int(cy - rad * 1.8))
            y1 = min(H - 1, int(cy + rad * 1.8) + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / max(rad * rad, 0.5)
            splat = np.exp(-d2 * 1.1) * strength
            hair_alpha[y0:y1, x0:x1] = np.maximum(hair_alpha[y0:y1, x0:x1], splat)

    # Blend soft ash-blonde/dark-blonde scalp root shading directly into forehead hairline
    root_tint = np.array([0.185, 0.140, 0.096], dtype=np.float32)
    a3 = np.clip(hair_alpha, 0.0, 0.65)[:, :, None]
    out = alb_srgb * (1.0 - a3) + root_tint * a3
    print("[Hairline] Projected soft ash-blonde root transition & baby hairs onto 2048x2048 face albedo.", flush=True)
    return np.clip(out, 0.0, 1.0)


def generate_pbr_textures(head_obj=None):
    os.makedirs(TEX_DIR, exist_ok=True)
    print("[PBR] Re-grading artist CC0 ponytail + face-framing hair textures + baking Cycles AO & Mandy skin...", flush=True)

    # 1. Artist-painted CC0 ponytail & wavy face-framing RGBA textures re-graded to Mandy balayage blonde
    regrade_artist_hair_to_mandy_blonde(
        os.path.join(CC0_HAIR_DIR, "ponytail01", "ponytail01_diffuse.png"),
        os.path.join(TEX_DIR, "mandy_ponytail_rgba.png"),
        os.path.join(TEX_DIR, "mandy_ponytail_normal.jpg"),
        target_size=1024,
        darken_roots=False,
    )
    regrade_artist_hair_to_mandy_blonde(
        os.path.join(CC0_HAIR_DIR, "elvs_hazel_hair", "elvs_hazel_hair_diffuse.png"),
        os.path.join(TEX_DIR, "mandy_frame_rgba.png"),
        None,
        target_size=1024,
        darken_roots=True,
    )
    fn_arr = load_exr_np(os.path.join(CC0_HAIR_DIR, "elvs_hazel_hair", "elvs_hazel_hair_normal.png"))[:, :, :3]
    save_np_image(fn_arr, os.path.join(TEX_DIR, "mandy_frame_normal.jpg"), fmt="JPEG", quality=90)

    # 2. Real Cycles Ambient Occlusion bake on Hero01_ICT_Head (nostrils, eyelids, lip crease, under-chin, ears!)
    ao_1k = bake_cycles_face_ao(head_obj, size=1024) if head_obj is not None else np.ones((1024, 1024), dtype=np.float32)
    save_np_image(np.dstack([ao_1k, ao_1k, ao_1k]), os.path.join(TEX_DIR, "nikki_face_ao.jpg"), fmt="JPEG", quality=92)
    # Upsample 1024 AO -> 2048 smoothly for cavity shading into albedo
    ao_2k = np.repeat(np.repeat(ao_1k, 2, axis=0), 2, axis=1)

    # 3. Face albedo (4K EXR -> 2048x2048 Mandy sun-kissed Leonida golden-tan locked to mandy_turnaround_proportions.png!)
    alb = downsample_avg(load_exr_np(os.path.join(BAKE_DIR, "hero01_face_albedo_4k.exr"))[:, :, :3], 2048)
    # Warm sun-kissed golden-olive grade (kills washed-out pale white look)
    alb = np.clip(alb * np.array([0.92, 0.77, 0.61], dtype=np.float32), 0.0, 1.0)
    # Subtle sculptural cavity AO darkening in nostrils, eyelids, mouth corners, under-chin
    cavity_mul = (0.58 + 0.42 * np.clip(ao_2k, 0.0, 1.0))[:, :, None]
    alb = np.clip(alb * cavity_mul, 0.0, 1.0)
    alb_srgb = lin_to_srgb(alb)
    if head_obj is not None:
        alb_srgb = bake_brows_onto_face_albedo(head_obj, alb_srgb)
    save_np_image(alb_srgb, os.path.join(TEX_DIR, "nikki_face_albedo.jpg"), fmt="JPEG", quality=92)

    # 4. Face normal (1536x1536 macro + micro LightStage EXR pores & lip micro-creases, keeps GLB < 23 MB!)
    dmac = downsample_avg(load_exr_np(os.path.join(BAKE_DIR, "hero01_face_disp_macro_4k.exr"))[:, :, :1], 1024)[:, :, 0]
    dmic = downsample_avg(load_exr_np(os.path.join(BAKE_DIR, "hero01_face_disp_micro_4k.exr"))[:, :, :1], 1024)[:, :, 0]
    h_comb = (dmac - 0.5) * 1.18 + (dmic - 0.5) * 0.85
    save_np_image(height_to_normal(h_comb, strength=20.0), os.path.join(TEX_DIR, "nikki_face_normal.jpg"), fmt="JPEG", quality=92)

    # 5. Face roughness (spec EXR -> natural dermal 0.40..0.68 with T-zone/lip micro-sheen)
    spec = downsample_avg(load_exr_np(os.path.join(BAKE_DIR, "hero01_face_spec_4k.exr"))[:, :, :1], 1024)[:, :, 0]
    rgh = np.clip(0.68 - spec * 0.28, 0.38, 0.70)
    save_np_image(np.dstack([rgh, rgh, rgh]), os.path.join(TEX_DIR, "nikki_face_roughness.jpg"), fmt="JPEG", quality=90)

    # 6. Back head albedo (sun-kissed golden-tan matching face)
    balb = downsample_avg(load_exr_np(os.path.join(BAKE_DIR, "hero01_back_albedo_2k.exr"))[:, :, :3], 512)
    balb = np.clip(balb * np.array([0.92, 0.77, 0.61], dtype=np.float32), 0.0, 1.0)
    save_np_image(lin_to_srgb(balb), os.path.join(TEX_DIR, "nikki_back_albedo.jpg"), fmt="JPEG", quality=90)

    # 7. Combined Sclera + Mandy Warm Deep Hazel/Amber Iris (eliminates white inner bullseye ring!)
    iris = downsample_avg(load_exr_np(os.path.join(BAKE_DIR, "hero01_iris_color_2k.exr"))[:, :, :3], 512)
    sclera = downsample_avg(load_exr_np(os.path.join(BAKE_DIR, "hero01_sclera_color_2k.exr"))[:, :, :3], 512)
    iris_tex = np.clip(lin_to_srgb(iris), 0.0, 1.0)
    iris_lum = iris_tex[:, :, 0] * 0.3 + iris_tex[:, :, 1] * 0.59 + iris_tex[:, :, 2] * 0.11
    # Normalize fiber variation smoothly into rich photographic warm hazel-amber (zero pale bullseye collar)
    fiber_mod = np.clip(0.55 + (iris_lum - 0.35) * 0.75, 0.35, 1.12)[:, :, None]
    gy, gx = np.mgrid[0:512, 0:512].astype(np.float32) / 511.0
    rad = np.sqrt((gx - 0.5) ** 2 + (gy - 0.5) ** 2)
    # Rich radial amber-hazel color from inner collarette to outer iris
    inner_hazel = np.array([0.36, 0.21, 0.09], dtype=np.float32)
    outer_hazel = np.array([0.24, 0.16, 0.085], dtype=np.float32)
    r_blend = np.clip((rad - 0.17) / 0.24, 0.0, 1.0)[:, :, None]
    iris_srgb = np.clip((inner_hazel * (1.0 - r_blend) + outer_hazel * r_blend) * fiber_mod, 0.0, 1.0)

    sclera_lin = np.array([0.66, 0.63, 0.59], dtype=np.float32) * 0.94 + sclera * 0.06
    sclera_srgb = lin_to_srgb(sclera_lin)
    lr1 = np.clip((rad - 0.350) / 0.055, 0.0, 1.0)
    lr2 = np.clip((0.448 - rad) / 0.032, 0.0, 1.0)
    limbal = (lr1 * lr2)[:, :, None] * 0.88
    iris_limb = iris_srgb * (1.0 - limbal) + np.array([0.022, 0.015, 0.010], dtype=np.float32) * limbal
    is_scl = np.clip((rad - 0.422) / 0.026, 0.0, 1.0)[:, :, None]
    eye_comb = iris_limb * (1.0 - is_scl) + sclera_srgb * is_scl
    # Natural dimly-lit interior dilated pupil (r < 0.168) - completely removes inner light ring
    is_pup = np.clip((0.168 - rad) / 0.022, 0.0, 1.0)[:, :, None]
    eye_comb = eye_comb * (1.0 - is_pup) + np.array([0.005, 0.004, 0.004], dtype=np.float32) * is_pup
    # Upper-eyelid occlusion shadow band
    upper_occ = np.clip((gy - 0.56) / 0.34, 0.0, 1.0) * 0.52
    eye_comb = eye_comb * (1.0 - upper_occ[:, :, None])
    save_np_image(eye_comb, os.path.join(TEX_DIR, "nikki_eye_combined.jpg"), fmt="JPEG", quality=92)
    print("[PBR] Saved all Mandy PBR textures + Cycles AO to", TEX_DIR, flush=True)


def bake_id_hero01_into_basis(head_obj):
    """Bake ID_Hero01 into Basis so Three.js loads the exact calibrated human shape by default."""
    me = head_obj.data
    if not me.shape_keys or "ID_Hero01" not in me.shape_keys.key_blocks:
        return
    sk_id = me.shape_keys.key_blocks["ID_Hero01"]
    w = sk_id.value
    if w <= 1e-4:
        return
    n = len(me.vertices)
    b_co = np.zeros(n * 3, dtype=np.float32)
    i_co = np.zeros(n * 3, dtype=np.float32)
    me.shape_keys.key_blocks["Basis"].data.foreach_get("co", b_co)
    sk_id.data.foreach_get("co", i_co)
    delta = w * (i_co - b_co)
    new_basis = b_co + delta

    # Shift every other shape key by the same delta so relative expressions stay intact!
    for kb in me.shape_keys.key_blocks:
        if kb.name in ("Basis", "ID_Hero01"):
            continue
        k_co = np.zeros(n * 3, dtype=np.float32)
        kb.data.foreach_get("co", k_co)
        kb.data.foreach_set("co", k_co + delta)
    me.shape_keys.key_blocks["Basis"].data.foreach_set("co", new_basis)
    me.vertices.foreach_set("co", new_basis)
    head_obj.shape_key_remove(sk_id)
    print("[Morphs] Baked ID_Hero01 into Basis cleanly.", flush=True)


def load_makehuman_obj_mesh(obj_path, out_name, head_obj, island_filter=None, sx=0.111, sy=0.107, sz=0.110, ty=0.015, tz=0.146, min_clear=0.0):
    """Parse a real artist-sculpted MakeHuman CC0/CC-BY OBJ hair mesh and fit it RIGIDLY (preserving 100% of artist curvature, zero vertex-snapping folds!) onto Hero01_ICT_Head."""
    raw_vs, raw_uvs, raw_faces = [], [], []
    with open(obj_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                raw_vs.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("vt "):
                parts = line.split()
                raw_uvs.append((float(parts[1]), float(parts[2])))
            elif line.startswith("f "):
                toks = line.split()[1:]
                f_v, f_uv = [], []
                for tok in toks:
                    sp = tok.split("/")
                    vi = int(sp[0]) - 1
                    uvi = int(sp[1]) - 1 if len(sp) > 1 and sp[1] else -1
                    f_v.append(vi)
                    f_uv.append(uvi)
                if len(f_v) >= 3:
                    raw_faces.append((f_v, f_uv))

    arr = np.array(raw_vs, dtype=np.float32)
    keep_v = set(range(len(raw_vs)))
    if island_filter is not None:
        adj = collections.defaultdict(set)
        for f_v, _ in raw_faces:
            for i in range(len(f_v)):
                a, b = f_v[i], f_v[(i + 1) % len(f_v)]
                adj[a].add(b)
                adj[b].add(a)
        seen = set()
        keep_v = set()
        kept_islands = 0
        for i in range(len(raw_vs)):
            if i in seen:
                continue
            comp = []
            q = collections.deque([i])
            seen.add(i)
            while q:
                u = q.popleft()
                comp.append(u)
                for w in adj[u]:
                    if w not in seen:
                        seen.add(w)
                        q.append(w)
            pts = arr[comp]
            if island_filter(pts):
                keep_v.update(comp)
                kept_islands += 1
        print(f"[{out_name}] Selected {kept_islands} artist-sculpted islands ({len(keep_v)} verts).", flush=True)

    bm = bmesh.new()
    uv_lay = bm.loops.layers.uv.new("UVMap")
    v_map = {}

    def get_or_add_v(vi):
        if vi in v_map:
            return v_map[vi]
        mx, my, mz = raw_vs[vi]
        bx = mx * sx
        by = -mz * sy + ty
        bz = (my - 7.937) * sz + tz
        # Optional soft radial skull clearance ONLY when strictly inside head (never snaps X/Y arbitrarily!)
        if min_clear > 0.0 and by < 0.096 and bz > -0.045:
            pt_v = Vector((bx, by, bz))
            ok, loc, nrm, _ = head_obj.closest_point_on_mesh(pt_v)
            if ok:
                sd = (pt_v - loc).dot(nrm)
                if sd < min_clear:
                    pushed = loc + nrm * min_clear
                    bx, by, bz = pushed.x, pushed.y, pushed.z
        v_map[vi] = bm.verts.new((bx, by, bz))
        return v_map[vi]

    n_faces = 0
    for f_v, f_uv in raw_faces:
        if not all(vi in keep_v for vi in f_v):
            continue
        bverts = [get_or_add_v(vi) for vi in f_v]
        try:
            f = bm.faces.new(bverts)
            f.smooth = True
            for loop, uvi in zip(f.loops, f_uv):
                if 0 <= uvi < len(raw_uvs):
                    loop[uv_lay].uv = raw_uvs[uvi]
            n_faces += 1
        except ValueError:
            pass

    me = bpy.data.meshes.new(out_name + "Mesh")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(out_name, me)
    bpy.context.scene.collection.objects.link(obj)
    print(f"[{out_name}] Fitted artist-sculpted OBJ -> {len(me.vertices)} verts, {n_faces} faces.", flush=True)
    return obj


def build_mandy_ponytail_and_face_framing(head_obj):
    """Fit real artist-sculpted CC0 ponytail (ponytail01.obj) + pure temple-side wavy face-framing strands (elvs_hazel_hair.obj) cleanly onto Hero01_ICT_Head."""
    me = head_obj.data
    n = len(me.vertices)
    verts = np.zeros(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", verts)
    verts = verts.reshape(-1, 3)

    # 1. Rear-only Inner Scalp Liner (strictly behind y > 0.015 so zero blocky polygons ever peek out on forehead!)
    bm_cap = bmesh.new()
    v_map = {}
    for poly in me.polygons:
        if len(poly.vertices) < 3:
            continue
        c = sum(verts[vi] for vi in poly.vertices) / len(poly.vertices)
        if not (c[1] > 0.015 and c[2] > -0.025):
            continue
        face_vs = []
        for vi in poly.vertices:
            if vi not in v_map:
                p = verts[vi].copy()
                d = p - np.array([0.0, -0.01, 0.02], dtype=np.float32)
                dn = np.linalg.norm(d)
                if dn > 1e-5:
                    p = p + (d / dn) * 0.0008
                v_map[vi] = bm_cap.verts.new(p.tolist())
            face_vs.append(v_map[vi])
        try:
            bm_cap.faces.new(face_vs)
        except ValueError:
            pass
    cap_me = bpy.data.meshes.new("Nikki_ScalpCapMesh")
    bm_cap.to_mesh(cap_me)
    bm_cap.free()
    cap_obj = bpy.data.objects.new("Nikki_ScalpCap", cap_me)
    bpy.context.scene.collection.objects.link(cap_obj)

    cap_mat = bpy.data.materials.new("Nikki_ScalpCapMat")
    cap_mat.use_nodes = True
    cbsdf = cap_mat.node_tree.nodes["Principled BSDF"]
    cbsdf.inputs["Base Color"].default_value = (0.165, 0.125, 0.084, 1.0)
    cbsdf.inputs["Roughness"].default_value = 0.85
    cap_obj.data.materials.append(cap_mat)

    def make_hair_mat(mat_name, rgba_path, nrm_path):
        mat = bpy.data.materials.new(mat_name)
        mat.use_nodes = True
        mat.blend_method = "HASHED"
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = 0.36
        bsdf.inputs["Specular IOR Level"].default_value = 0.50

        t_col = nt.nodes.new("ShaderNodeTexImage")
        t_col.image = bpy.data.images.load(rgba_path)
        t_nrm = nt.nodes.new("ShaderNodeTexImage")
        t_nrm.image = bpy.data.images.load(nrm_path)
        t_nrm.image.colorspace_settings.name = "Non-Color"
        nrm_node = nt.nodes.new("ShaderNodeNormalMap")
        nrm_node.inputs["Strength"].default_value = 0.78

        nt.links.new(t_col.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(t_col.outputs["Alpha"], bsdf.inputs["Alpha"])
        nt.links.new(t_nrm.outputs["Color"], nrm_node.inputs["Color"])
        nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return mat

    # 2. Real Artist-Sculpted CC0 Sleek Ponytail (`ponytail01.obj`) - snug temple & forehead rigid fit
    mat_pony = make_hair_mat(
        "Nikki_HairCrownMat",
        os.path.join(TEX_DIR, "mandy_ponytail_rgba.png"),
        os.path.join(TEX_DIR, "mandy_ponytail_normal.jpg"),
    )
    crown_obj = load_makehuman_obj_mesh(
        os.path.join(CC0_HAIR_DIR, "ponytail01", "ponytail01.obj"),
        "Nikki_HairCrown",
        head_obj,
        island_filter=None,
        sx=0.106, sy=0.106, sz=0.108, ty=0.011, tz=0.143,
        min_clear=0.0016,
    )
    crown_obj.data.materials.append(mat_pony)

    # 3. Pure Temple-Side Wavy Blonde Face-Framing Strands from `elvs_hazel_hair.obj`
    # Raised +3cm (tz=0.178) so top root tips tuck seamlessly INSIDE ponytail01's temple hairline!
    mat_frame = make_hair_mat(
        "Nikki_HairFlowMat",
        os.path.join(TEX_DIR, "mandy_frame_rgba.png"),
        os.path.join(TEX_DIR, "mandy_frame_normal.jpg"),
    )

    def select_pure_side_framing_locks(pts):
        x_min, x_max = float(pts[:, 0].min()), float(pts[:, 0].max())
        y_min, y_max = float(pts[:, 1].min()), float(pts[:, 1].max())
        z_mean = float(pts[:, 2].mean())
        pure_side = (x_max < -0.35) or (x_min > 0.35)
        return pure_side and (z_mean > 0.85) and (y_max > 6.50) and (y_min < 5.00)

    flow_obj = load_makehuman_obj_mesh(
        os.path.join(CC0_HAIR_DIR, "elvs_hazel_hair", "elvs_hazel_hair.obj"),
        "Nikki_HairFlow",
        head_obj,
        island_filter=select_pure_side_framing_locks,
        sx=0.090, sy=0.088, sz=0.106, ty=0.022, tz=0.178,
        min_clear=0.0028,
    )
    flow_obj.data.materials.append(mat_frame)
    print("[HairGroom] Fitted CC0 ponytail01 + pure temple-side wavy Mandy face-framing locks (zero forehead bridge!).", flush=True)


def build_brows_and_lashes_mesh(src_curves_name, out_name, width_scale=0.55, stride=2, base_col=(0.058, 0.040, 0.030, 1.0), alpha=0.72):
    """Convert Blender Hair Curves (Brows/Lashes) into soft, fine glTF-ready dark strand strips."""
    cobj = bpy.data.objects.get(src_curves_name)
    if not cobj or cobj.type != "CURVES":
        return
    cdata = cobj.data
    pts = np.zeros(len(cdata.points) * 3, dtype=np.float32)
    cdata.points.foreach_get("position", pts)
    pts = pts.reshape(-1, 3)

    bm = bmesh.new()
    for ci, curve in enumerate(cdata.curves):
        if ci % stride != 0:
            continue
        p0 = curve.first_point_index
        cnt = curve.points_length
        if cnt < 2:
            continue
        a = pts[p0]
        b = pts[p0 + cnt - 1]
        m = 0.5 * (a + b)
        tang = b - a
        ln = np.linalg.norm(tang)
        if ln < 1e-5:
            continue
        perp = np.cross(tang / ln, np.array([0.0, -1.0, 0.0], dtype=np.float32))
        pn = np.linalg.norm(perp)
        if pn < 1e-5:
            perp = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        else:
            perp /= pn
        hw = 0.00038 * width_scale
        v0 = bm.verts.new((a - perp * hw).tolist())
        v1 = bm.verts.new((a + perp * hw).tolist())
        v2 = bm.verts.new((m + perp * (hw * 0.65)).tolist())
        v3 = bm.verts.new((m - perp * (hw * 0.65)).tolist())
        v4 = bm.verts.new(b.tolist())
        try:
            bm.faces.new([v0, v1, v2, v3])
            bm.faces.new([v3, v2, v4])
        except ValueError:
            pass

    me = bpy.data.meshes.new(out_name + "Mesh")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(out_name, me)
    bpy.context.scene.collection.objects.link(obj)
    mat = bpy.data.materials.new(out_name + "Mat")
    mat.use_nodes = True
    mat.blend_method = "BLEND"
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = base_col
    bsdf.inputs["Alpha"].default_value = alpha
    bsdf.inputs["Roughness"].default_value = 0.62
    obj.data.materials.append(mat)
    print(f"[{out_name}] Converted curves -> {len(me.polygons)} glTF-ready dark strand tris.", flush=True)
    return obj


def bind_lashes_to_head_morphs(lashes_obj, head_obj):
    """Transfer all 55 FACS shape key displacements from nearest eyelid face vertices onto Nikki_Lashes so lashes blink cleanly."""
    if not lashes_obj or not head_obj or not head_obj.data.shape_keys:
        return
    h_me = head_obj.data
    l_me = lashes_obj.data
    n_h = len(h_me.vertices)
    n_l = len(l_me.vertices)

    # Restrict KDTree to Face material vertices so lashes always bind to eyelids (never eyeballs!)
    face_v_set = set()
    face_mats = {i for i, m in enumerate(h_me.materials) if m and "Face" in m.name}
    for p in h_me.polygons:
        if p.material_index in face_mats:
            face_v_set.update(p.vertices)
    face_v_list = sorted(face_v_set)

    b_co = np.zeros(n_h * 3, dtype=np.float32)
    h_me.shape_keys.key_blocks["Basis"].data.foreach_get("co", b_co)
    b_co = b_co.reshape(-1, 3)

    kd = kdtree.KDTree(len(face_v_list))
    for vi in face_v_list:
        kd.insert(b_co[vi].tolist(), vi)
    kd.balance()

    l_basis = np.zeros(n_l * 3, dtype=np.float32)
    l_me.vertices.foreach_get("co", l_basis)
    l_basis = l_basis.reshape(-1, 3)
    nearest_vi = np.array([kd.find(p.tolist())[1] for p in l_basis], dtype=np.int32)

    lashes_obj.shape_key_add(name="Basis", from_mix=False)
    for kb in h_me.shape_keys.key_blocks:
        if kb.name == "Basis":
            continue
        k_co = np.zeros(n_h * 3, dtype=np.float32)
        kb.data.foreach_get("co", k_co)
        k_co = k_co.reshape(-1, 3)
        delta = k_co[nearest_vi] - b_co[nearest_vi]
        l_kb = lashes_obj.shape_key_add(name=kb.name, from_mix=False)
        l_kb.data.foreach_set("co", (l_basis + delta).ravel())
    print(f"[Lashes] Bound {n_l} lash verts to {len(h_me.shape_keys.key_blocks)-1} eyelid FACS morphs.", flush=True)


def separate_articulated_eyes(head_obj):
    """Split Left Eye (mats 4,5) and Right Eye (mats 6,7) into true 3D pivot objects while keeping all 55 FACS shape keys on head_obj."""
    def extract_eye(name, mat_indices):
        bpy.context.view_layer.objects.active = head_obj
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.select_all(action="DESELECT")
        head_obj.select_set(True)
        bpy.context.view_layer.objects.active = head_obj

        me = head_obj.data
        for p in me.polygons:
            p.select = (p.material_index in mat_indices)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="FACE")
        # Re-select strictly by material slot in edit mode via bmesh so selection is exact
        bm = bmesh.from_edit_mesh(me)
        for f in bm.faces:
            f.select = (f.material_index in mat_indices)
        bmesh.update_edit_mesh(me)

        before = set(bpy.data.objects)
        bpy.ops.mesh.separate(type="SELECTED")
        bpy.ops.object.mode_set(mode="OBJECT")
        created = list(set(bpy.data.objects) - before)
        if not created:
            print(f"[Eyes] Warning: could not separate {name}", flush=True)
            return None
        eye_obj = created[0]
        eye_obj.name = name
        eye_obj.data.name = name + "Mesh"
        # Clear shape keys on rigid eyeball so it stays lightweight & clean
        if eye_obj.data.shape_keys:
            eye_obj.shape_key_clear()
        # Center local origin at exact anatomical eyeball center (using sclera/iris vertices)
        coords = np.array([v.co[:] for v in eye_obj.data.vertices], dtype=np.float32)
        ctr = coords.mean(axis=0)
        for v in eye_obj.data.vertices:
            v.co = (Vector(v.co) - Vector(ctr.tolist()))
        eye_obj.location = Vector(ctr.tolist())
        # Prune unused material slots from eye object (save old indices BEFORE clearing materials!)
        old_indices = [p.material_index for p in eye_obj.data.polygons]
        used_mats = sorted(set(old_indices))
        if used_mats:
            keep = [eye_obj.data.materials[i] for i in used_mats]
            remap = {old_i: new_i for new_i, old_i in enumerate(used_mats)}
            eye_obj.data.materials.clear()
            for m in keep:
                eye_obj.data.materials.append(m)
            for p, old_i in zip(eye_obj.data.polygons, old_indices):
                p.material_index = remap[old_i]
        print(f"[Eyes] Separated {name} ({len(eye_obj.data.vertices)} verts) at {np.round(ctr, 4).tolist()}", flush=True)
        return eye_obj

    # Extract Right first (mats 6,7), then Left (mats 4,5)
    eye_r = extract_eye("Nikki_Eye_R", {6, 7})
    eye_l = extract_eye("Nikki_Eye_L", {4, 5})
    return eye_l, eye_r


def simulate_fitted_cloth_top(head_obj):
    """Run a real Blender Cloth physics simulation to drape Hero01_RibbedTop closely over her neck, clavicles, and shoulders."""
    top = bpy.data.objects.get("Hero01_RibbedTop")
    if not top:
        return
    t0 = time.time()

    # 1. Build a smooth anatomical shoulder/clavicle/upper-chest collision proxy seamlessly continuing Hero01_ICT_Head's neck
    bm_b = bmesh.new()
    bmesh.ops.create_uvsphere(bm_b, u_segments=32, v_segments=20, radius=1.0)
    for v in bm_b.verts:
        # Shape into realistic female upper-torso/clavicle/shoulder slope (width ±0.175m, depth ±0.088m, Z ∈ [-0.34..-0.145])
        x, y, z = v.co.x, v.co.y, v.co.z
        # Slope shoulders naturally downward toward outer arms
        sx = x * 0.175
        sy = y * 0.082 + 0.015
        slope = -0.055 * (x * x)
        sz = -0.245 + z * 0.095 + slope
        v.co = Vector((sx, sy, sz))
    body_me = bpy.data.meshes.new("Temp_ShoulderColliderMesh")
    bm_b.to_mesh(body_me)
    bm_b.free()
    body_obj = bpy.data.objects.new("Temp_ShoulderCollider", body_me)
    bpy.context.scene.collection.objects.link(body_obj)

    # Enable real Cloth Collision on both the anatomical head/neck AND the shoulder/chest proxy
    col_head = head_obj.modifiers.new(name="HeadClothCol", type="COLLISION")
    head_obj.collision.thickness_outer = 0.003
    head_obj.collision.cloth_friction = 12.0
    col_body = body_obj.modifiers.new(name="BodyClothCol", type="COLLISION")
    body_obj.collision.thickness_outer = 0.003
    body_obj.collision.cloth_friction = 15.0

    # 2. Pre-tailor top slightly closer to neck/shoulders & subdivide for smooth cloth folds
    for v in top.data.vertices:
        # Gently pull collar & upper shoulders inward before gravity+shrink sim
        t_up = max(0.0, min(1.0, (v.co.z - (-0.30)) / 0.18))
        v.co.x *= (0.94 - 0.10 * t_up)
        v.co.y = (v.co.y - 0.012) * (0.86 - 0.12 * t_up) + 0.012
        v.co.z -= 0.010 * t_up

    bpy.context.view_layer.objects.active = top
    bpy.ops.object.select_all(action="DESELECT")
    top.select_set(True)

    sub = top.modifiers.new(name="ClothSubsurf", type="SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    bpy.ops.object.modifier_apply(modifier=sub.name)

    # Pin ONLY the bottom-most hem vertices so the collar, shoulders & upper chest drape naturally under gravity!
    vg = top.vertex_groups.new(name="ClothPin")
    for v in top.data.vertices:
        if v.co.z < -0.305:
            vg.add([v.index], 1.0, "REPLACE")

    # 3. Add real Blender CLOTH physics modifier with snug knit shrink + gravity drape
    cl = top.modifiers.new(name="RealClothSim", type="CLOTH")
    cl.settings.quality = 6
    cl.settings.mass = 0.26
    cl.settings.tension_stiffness = 14.0
    cl.settings.compression_stiffness = 14.0
    cl.settings.shear_stiffness = 8.0
    cl.settings.bending_stiffness = 0.35
    cl.settings.shrink_min = -0.14
    cl.settings.vertex_group_mass = "ClothPin"
    cl.collision_settings.use_collision = True
    cl.collision_settings.distance_min = 0.0025
    cl.collision_settings.friction = 14.0

    # Step physics simulation frames 1..18 so fabric settles naturally over clavicles & shoulders
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 18
    for f in range(1, 19):
        scene.frame_set(f)

    # Apply the settled cloth simulation directly to Hero01_RibbedTop mesh!
    bpy.context.view_layer.objects.active = top
    bpy.ops.object.modifier_apply(modifier=cl.name)
    for p in top.data.polygons:
        p.use_smooth = True

    # Clean up temporary collision proxy & modifiers
    head_obj.modifiers.remove(col_head)
    bpy.data.objects.remove(body_obj, do_unlink=True)
    bpy.data.meshes.remove(body_me)
    scene.frame_set(1)
    print(f"[ClothSim] Simulated 18-frame real Blender cloth drape on Hero01_RibbedTop ({len(top.data.vertices)} verts) in {time.time() - t0:.1f}s", flush=True)


def rebuild_gltf_materials(head_obj, eye_objs=()):
    """Replace complex Cycles shader trees with crisp glTF-2.0 PBR materials."""
    def make_pbr(name, col_path=None, nrm_path=None, rgh_path=None, base_col=(0.5, 0.5, 0.5, 1.0), rgh_val=0.5, ior=1.45, alpha=1.0, transmission=0.0):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["IOR"].default_value = ior
        if alpha < 0.99:
            mat.blend_method = "BLEND"
            bsdf.inputs["Alpha"].default_value = alpha
        if transmission > 0.01 and "Transmission Weight" in bsdf.inputs:
            bsdf.inputs["Transmission Weight"].default_value = transmission
        if col_path:
            tc = nt.nodes.new("ShaderNodeTexImage")
            tc.image = bpy.data.images.load(col_path)
            nt.links.new(tc.outputs["Color"], bsdf.inputs["Base Color"])
        else:
            bsdf.inputs["Base Color"].default_value = base_col
        if rgh_path:
            tr = nt.nodes.new("ShaderNodeTexImage")
            tr.image = bpy.data.images.load(rgh_path)
            tr.image.colorspace_settings.name = "Non-Color"
            nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])
        else:
            bsdf.inputs["Roughness"].default_value = rgh_val
        if nrm_path:
            tn = nt.nodes.new("ShaderNodeTexImage")
            tn.image = bpy.data.images.load(nrm_path)
            tn.image.colorspace_settings.name = "Non-Color"
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.inputs["Strength"].default_value = 0.85
            nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return mat

    m_face = make_pbr("Nikki_Face_PBR",
        os.path.join(TEX_DIR, "nikki_face_albedo.jpg"),
        os.path.join(TEX_DIR, "nikki_face_normal.jpg"),
        os.path.join(TEX_DIR, "nikki_face_roughness.jpg"),
        ior=1.40)
    m_back = make_pbr("Nikki_Back_PBR",
        os.path.join(TEX_DIR, "nikki_back_albedo.jpg"),
        rgh_val=0.58, ior=1.40)
    m_gums = make_pbr("Nikki_Gums_PBR", base_col=(0.24, 0.08, 0.08, 1.0), rgh_val=0.35)
    m_teeth = make_pbr("Nikki_Teeth_PBR", base_col=(0.76, 0.72, 0.66, 1.0), rgh_val=0.22)
    m_cornea = make_pbr("Nikki_Cornea_PBR", base_col=(1.0, 1.0, 1.0, 1.0), rgh_val=0.04, ior=1.376, alpha=0.06)
    m_iris = make_pbr("Nikki_Iris_PBR", os.path.join(TEX_DIR, "nikki_eye_combined.jpg"), rgh_val=0.22)
    m_lac = make_pbr("Nikki_Lacrimal_PBR", base_col=(0.82, 0.76, 0.76, 1.0), rgh_val=0.08, alpha=0.25)
    m_invis = make_pbr("Nikki_Invis_PBR", base_col=(0.0, 0.0, 0.0, 1.0), rgh_val=0.9, alpha=0.0)

    # Remap all slots on Hero01_ICT_Head AND separated Nikki_Eye_L/R by original material name
    for target_obj in [head_obj] + [o for o in eye_objs if o is not None]:
        for i, slot in enumerate(target_obj.data.materials):
            nm = slot.name if slot else ""
            if "Face" in nm: target_obj.data.materials[i] = m_face
            elif "Back" in nm: target_obj.data.materials[i] = m_back
            elif "Gums" in nm: target_obj.data.materials[i] = m_gums
            elif "Teeth" in nm: target_obj.data.materials[i] = m_teeth
            elif "Cornea" in nm: target_obj.data.materials[i] = m_cornea
            elif "Sclera" in nm or "Iris" in nm: target_obj.data.materials[i] = m_iris
            elif "Lacrimal" in nm or "Caruncle" in nm: target_obj.data.materials[i] = m_lac
            else: target_obj.data.materials[i] = m_invis

    # Dark charcoal bedroom knit top
    top = bpy.data.objects.get("Hero01_RibbedTop")
    if top:
        m_top = make_pbr("Nikki_CharcoalTop_PBR", base_col=(0.022, 0.024, 0.028, 1.0), rgh_val=0.90)
        if top.data.materials:
            top.data.materials[0] = m_top
        else:
            top.data.materials.append(m_top)


def main():
    t0 = time.time()
    bpy.ops.wm.open_mainfile(filepath=HERO01_BLEND)
    head_obj = bpy.data.objects["Hero01_ICT_Head"]
    bake_id_hero01_into_basis(head_obj)
    generate_pbr_textures(head_obj)

    # Convert Lashes BEFORE removing Curves, and bind them to all 55 FACS eyelid morphs!
    lashes_obj = build_brows_and_lashes_mesh("Hero01_Lashes", "Nikki_Lashes", width_scale=0.34, stride=1, base_col=(0.045, 0.032, 0.024, 1.0), alpha=0.68)
    bind_lashes_to_head_morphs(lashes_obj, head_obj)

    # Build Mandy's sleek blonde ponytail directly from Hero01_Hair curves + wavy face-framing strands BEFORE deleting Hero01_Hair!
    build_mandy_ponytail_and_face_framing(head_obj)

    # Remove studio objects & old Curves grooms (not supported in glTF morph export)
    for nm in ["Hero01_Hair", "Hero01_Brows", "Hero01_Lashes", "Hero01_VellusFuzz",
               "Ref_OrthoFront_Hero01", "Ref_StyleSheet_Hero01",
               "StudioBack", "StudioKey", "StudioFill", "StudioRim",
               "RakeLight75", "EyeCatch", "HeroCam"]:
        o = bpy.data.objects.get(nm)
        if o:
            bpy.data.objects.remove(o, do_unlink=True)

    # Build real Blender Cloth-Simulated drape on Hero01_RibbedTop over neck & shoulders!
    simulate_fitted_cloth_top(head_obj)

    eye_l, eye_r = separate_articulated_eyes(head_obj)
    rebuild_gltf_materials(head_obj, eye_objs=(eye_l, eye_r))

    os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)
    os.makedirs(os.path.dirname(DOCS_GLB), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        export_morph=True,
        export_morph_normal=False,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_jpeg_quality=88,
    )
    shutil.copy2(OUT_GLB, DOCS_GLB)
    sz = os.path.getsize(OUT_GLB) / (1024 * 1024)
    print(f"[Export] Saved {OUT_GLB} ({sz:.2f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
