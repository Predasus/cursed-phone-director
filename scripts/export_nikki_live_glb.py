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

import math
import os
import shutil
import time
import bpy
import bmesh
import numpy as np
from mathutils import Vector, kdtree

HERO01_BLEND = r"C:\Users\chris\.gemini\antigravity\scratch\gta6-phone-tracker\assets_3d\hero_01\hero01_calibrated.blend"
BAKE_DIR = r"C:\Users\chris\.gemini\antigravity\scratch\gta6-phone-tracker\assets_3d\hero_01\baked_lightstage"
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


def build_dark_brunette_hair_atlas(tex_dir):
    """Synthesize a 1024x1024 dark espresso-brunette multi-strand hair card atlas."""
    W = H = 1024
    rng = np.random.RandomState(108)
    alpha = np.zeros((H, W), dtype=np.float32)
    depth = np.zeros((H, W), dtype=np.float32)
    col = np.zeros((H, W, 3), dtype=np.float32)

    ys = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]  # row 0 = bottom (tips), row H-1 = top (roots)
    v_tip = 1.0 - ys  # 0 at root (top), 1 at tip (bottom)

    # 4 UV columns: [0..0.25] dense base, [0.25..0.50] mid lock, [0.50..0.75] face frame, [0.75..1.0] wispy flyaway
    strips = [
        (0, 420, (0.02, 0.23), 0.96, 1.00, 0.0040),
        (1, 360, (0.27, 0.48), 0.92, 0.98, 0.0045),
        (2, 320, (0.52, 0.73), 0.88, 0.96, 0.0052),
        (3, 180, (0.77, 0.98), 0.62, 0.85, 0.0065),
    ]
    xs = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    for _, n_strands, (u0, u1), root_cov, max_len, wave_a in strips:
        for _ in range(n_strands):
            cx = rng.uniform(u0 + 0.008, u1 - 0.008)
            width = rng.uniform(0.0014, 0.0032)
            ph = rng.uniform(0.0, 6.283)
            freq = rng.uniform(6.0, 12.0)
            slen = rng.uniform(max_len * 0.72, max_len)
            shade = rng.uniform(0.65, 1.25)
            # Rich dark espresso-brunette sRGB tone
            base_rgb = np.array([0.052, 0.034, 0.024], dtype=np.float32) * shade

            # Mask horizontal window to keep work fast
            x_min = max(0, int((cx - wave_a - width * 3) * W))
            x_max = min(W, int((cx + wave_a + width * 3) * W) + 1)
            if x_max <= x_min:
                continue
            xw = xs[:, x_min:x_max]
            curve_x = cx + np.sin(v_tip * freq + ph) * wave_a * (0.25 + 0.75 * v_tip)
            d = np.abs(xw - curve_x) / width
            s_a = np.exp(-d * d * 2.2)
            # Feathered tip taper near slen
            tip_fade = np.clip((slen - v_tip) / 0.14, 0.0, 1.0)
            root_fade = np.clip(v_tip / 0.03, 0.0, 1.0) * 0.25 + 0.75
            s_a *= tip_fade * root_fade * root_cov

            cur_a = alpha[:, x_min:x_max]
            mask = s_a > cur_a * 0.35
            w_blend = np.where(mask, np.clip(s_a, 0.0, 1.0), 0.0)
            alpha[:, x_min:x_max] = np.maximum(cur_a, s_a)
            depth[:, x_min:x_max] = np.maximum(depth[:, x_min:x_max], s_a * (0.7 + 0.3 * shade))
            for ch in range(3):
                col[:, x_min:x_max, ch] = col[:, x_min:x_max, ch] * (1.0 - w_blend) + base_rgb[ch] * w_blend

    # Solid dark root band at top (v_tip < 0.09) so scalp transitions seamlessly
    root_fill = np.clip((0.10 - v_tip) / 0.06, 0.0, 1.0) * 0.92
    for ch, val in enumerate([0.032, 0.021, 0.015]):
        col[:, :, ch] = col[:, :, ch] * (1.0 - root_fill) + val * root_fill
    alpha = np.maximum(alpha, root_fill)

    rgba = np.dstack([np.clip(col, 0.0, 1.0), np.clip(alpha, 0.0, 1.0)])
    save_np_image(rgba, os.path.join(tex_dir, "nikki_hair_atlas_rgba.png"), fmt="PNG")
    nrm = height_to_normal(depth, strength=3.4)
    save_np_image(nrm, os.path.join(tex_dir, "nikki_hair_atlas_normal.jpg"), fmt="JPEG", quality=90)


def generate_pbr_textures():
    os.makedirs(TEX_DIR, exist_ok=True)
    print("[PBR] Baking compact 1024x1024 LightStage maps + dark brunette hair atlas...", flush=True)
    build_dark_brunette_hair_atlas(TEX_DIR)

    # Face albedo (4K EXR -> 1024x1024 warm living sRGB JPG)
    alb = downsample_avg(load_exr_np(os.path.join(BAKE_DIR, "hero01_face_albedo_4k.exr"))[:, :, :3], 1024)
    alb = np.clip(alb * np.array([1.03, 0.97, 0.91], dtype=np.float32), 0.0, 1.0)
    save_np_image(lin_to_srgb(alb), os.path.join(TEX_DIR, "nikki_face_albedo.jpg"), fmt="JPEG", quality=92)

    # Face normal (macro + micro EXR displacement -> 1024x1024 tangent normal)
    dmac = downsample_avg(load_exr_np(os.path.join(BAKE_DIR, "hero01_face_disp_macro_4k.exr"))[:, :, :1], 1024)[:, :, 0]
    dmic = downsample_avg(load_exr_np(os.path.join(BAKE_DIR, "hero01_face_disp_micro_4k.exr"))[:, :, :1], 1024)[:, :, 0]
    h_comb = (dmac - 0.5) * 1.15 + (dmic - 0.5) * 0.70
    save_np_image(height_to_normal(h_comb, strength=18.0), os.path.join(TEX_DIR, "nikki_face_normal.jpg"), fmt="JPEG", quality=92)

    # Face roughness (spec EXR -> natural matte 0.48..0.74, zero plastic shine)
    spec = downsample_avg(load_exr_np(os.path.join(BAKE_DIR, "hero01_face_spec_4k.exr"))[:, :, :1], 1024)[:, :, 0]
    rgh = np.clip(0.74 - spec * 0.28, 0.48, 0.76)
    save_np_image(np.dstack([rgh, rgh, rgh]), os.path.join(TEX_DIR, "nikki_face_roughness.jpg"), fmt="JPEG", quality=90)

    # Back head albedo
    balb = downsample_avg(load_exr_np(os.path.join(BAKE_DIR, "hero01_back_albedo_2k.exr"))[:, :, :3], 512)
    save_np_image(lin_to_srgb(balb), os.path.join(TEX_DIR, "nikki_back_albedo.jpg"), fmt="JPEG", quality=90)

    # Combined Sclera + Deep Espresso Iris (exact ICT-FaceKit eyeball UV from build_hero_01.py:
    # pupil r < 0.092, iris r <= 0.425, limbal ring r in [0.36..0.445], sclera r > 0.445)
    iris = downsample_avg(load_exr_np(os.path.join(BAKE_DIR, "hero01_iris_color_2k.exr"))[:, :, :3], 512)
    sclera = downsample_avg(load_exr_np(os.path.join(BAKE_DIR, "hero01_sclera_color_2k.exr"))[:, :, :3], 512)
    iris_srgb = np.clip(lin_to_srgb(iris) * np.array([0.68, 0.48, 0.34], dtype=np.float32), 0.0, 1.0)
    sclera_lin = np.array([0.74, 0.72, 0.69], dtype=np.float32) * 0.96 + sclera * 0.04
    sclera_srgb = lin_to_srgb(sclera_lin)
    gy, gx = np.mgrid[0:512, 0:512].astype(np.float32) / 511.0
    rad = np.sqrt((gx - 0.5) ** 2 + (gy - 0.5) ** 2)
    lr1 = np.clip((rad - 0.36) / 0.055, 0.0, 1.0)
    lr2 = np.clip((0.445 - rad) / 0.030, 0.0, 1.0)
    limbal = (lr1 * lr2)[:, :, None] * 0.85
    iris_limb = iris_srgb * (1.0 - limbal) + np.array([0.02, 0.014, 0.010], dtype=np.float32) * limbal
    is_scl = np.clip((rad - 0.425) / 0.025, 0.0, 1.0)[:, :, None]
    eye_comb = iris_limb * (1.0 - is_scl) + sclera_srgb * is_scl
    is_pup = np.clip((0.095 - rad) / 0.016, 0.0, 1.0)[:, :, None]
    eye_comb = eye_comb * (1.0 - is_pup) + np.array([0.004, 0.004, 0.004], dtype=np.float32) * is_pup
    save_np_image(eye_comb, os.path.join(TEX_DIR, "nikki_eye_combined.jpg"), fmt="JPEG", quality=92)
    print("[PBR] Saved all PBR textures to", TEX_DIR, flush=True)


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


def build_scalp_cap_and_hair_cards(head_obj):
    """Build conforming dark brunette scalp cap + 3-tier sculpted shoulder-length hair cards."""
    me = head_obj.data
    n = len(me.vertices)
    verts = np.zeros(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", verts)
    verts = verts.reshape(-1, 3)

    def is_scalp(p):
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        hl_z = max(0.056, min(0.072, 0.072 - 0.14 * (x * x) * 16.0))
        if y < -0.055:
            return z >= hl_z and abs(x) < 0.086
        elif y < 0.015:
            return z >= (0.024 if abs(x) > 0.058 else hl_z)
        return z >= -0.032

    # 1. Conforming Inner Scalp Cap (tucked cleanly under crown z > 0.088 or back y > 0.005)
    bm_cap = bmesh.new()
    v_map = {}
    for poly in me.polygons:
        if len(poly.vertices) < 3:
            continue
        c = sum(verts[vi] for vi in poly.vertices) / len(poly.vertices)
        if not (is_scalp(c) and (c[2] > 0.088 or c[1] > 0.005)):
            continue
        face_vs = []
        for vi in poly.vertices:
            if vi not in v_map:
                p = verts[vi].copy()
                d = p - np.array([0.0, -0.01, 0.02], dtype=np.float32)
                dn = np.linalg.norm(d)
                if dn > 1e-5:
                    p = p + (d / dn) * 0.0014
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

    # Dark matte root scalp material
    cap_mat = bpy.data.materials.new("Nikki_ScalpCapMat")
    cap_mat.use_nodes = True
    cbsdf = cap_mat.node_tree.nodes["Principled BSDF"]
    cbsdf.inputs["Base Color"].default_value = (0.024, 0.016, 0.012, 1.0)
    cbsdf.inputs["Roughness"].default_value = 0.85
    cap_obj.data.materials.append(cap_mat)

    # 2. Emit cards in 4 concentric crown/part rings draping smoothly straight down around temples & cheeks!
    kd_s = kdtree.KDTree(len(verts))
    for i_v, v_co in enumerate(verts):
        kd_s.insert(v_co.tolist(), i_v)
    kd_s.balance()

    rng = np.random.RandomState(42)
    part_x = 0.010

    def push_outside_body(p):
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        cx, cy, cz = 0.0, -0.012, 0.028
        rx, ry, rz = 0.080, 0.104, 0.119
        if z < 0.02:
            t_j = min(1.0, (0.02 - z) / 0.11)
            rx *= (1.0 - 0.14 * t_j)
            ry *= (1.0 - 0.12 * t_j)
        dx, dy, dz = (x - cx) / rx, (y - cy) / ry, (z - cz) / rz
        d2 = dx * dx + dy * dy + dz * dz
        if d2 < 1.03 and z > -0.095:
            s = math.sqrt(1.03 / max(d2, 1e-6))
            x = cx + (x - cx) * s
            y = cy + (y - cy) * s
            z = cz + (z - cz) * s
        if z < -0.082:
            neck_r = 0.058 + max(0.0, (-0.082 - z) * 0.72)
            nr = math.hypot(x, y - 0.004)
            if nr < neck_r:
                s = neck_r / max(nr, 1e-5)
                x *= s
                y = 0.004 + (y - 0.004) * s
        return np.array([x, y, z], dtype=np.float32)

    bm = bmesh.new()
    uv_lay = bm.loops.layers.uv.new("UVMap")
    n_segs = 12

    def add_card(r0, width, length, strip_col):
        x0, y0, z0 = float(r0[0]), float(r0[1]), float(r0[2])
        side = 1.0 if x0 >= part_x else -1.0
        is_front = y0 < -0.015
        is_back = y0 > 0.025

        pts = [r0.copy()]
        cur = r0.copy()
        # Start smoothly outward from part/crown, then drop straight down vertically!
        out_x = side * (0.28 if abs(x0 - part_x) < 0.03 else 0.42)
        out_y = -0.10 if is_front else (0.24 if is_back else 0.0)
        vel = np.array([out_x, out_y, 0.14 if z0 > 0.10 else -0.45], dtype=np.float32)
        vel /= max(np.linalg.norm(vel), 1e-6)
        ph = rng.uniform(0.0, 6.283)
        step = length / float(n_segs - 1)
        for j in range(1, n_segs):
            tj = j / float(n_segs - 1)
            grav = np.array([side * 0.04, (-0.04 if is_front else (0.08 if is_back else 0.0)), -0.98], dtype=np.float32)
            grav /= np.linalg.norm(grav)
            # Rapidly align to vertical gravity by segment 2 so cards NEVER sweep horizontally across forehead!
            blend = 0.72 if j == 1 else 0.65
            vel = vel * (1.0 - blend) + grav * blend
            vel /= np.linalg.norm(vel)
            cur = cur + vel * step
            cur[0] += math.sin(tj * 4.5 + ph) * 0.0038 * (tj ** 1.3)
            if cur[2] > -0.055 and cur[1] < -0.035 and abs(cur[0]) < 0.065:
                cur[0] = side * max(abs(cur[0]), 0.065 + 0.006 * tj)
            if j >= 1:
                cur = push_outside_body(cur)
            pts.append(cur.copy())

        u0 = strip_col * 0.25 + 0.01
        u1 = (strip_col + 1) * 0.25 - 0.01
        rows = []
        for j, p in enumerate(pts):
            tj = j / float(n_segs - 1)
            out = np.array([p[0], p[1] + 0.01, 0.0], dtype=np.float32)
            on = np.linalg.norm(out)
            out = out / on if on > 1e-5 else np.array([side, 0.0, 0.0], dtype=np.float32)
            tang = np.array([-out[1], out[0], 0.0], dtype=np.float32)
            hw = width * (0.65 if j == 0 else (1.0 - 0.15 * tj))
            vL = bm.verts.new((p - tang * hw - out * (hw * 0.16)).tolist())
            vM = bm.verts.new((p + out * (hw * 0.12)).tolist())
            vR = bm.verts.new((p + tang * hw - out * (hw * 0.16)).tolist())
            rows.append((vL, vM, vR, 1.0 - tj))

        for j in range(n_segs - 1):
            L0, M0, R0, v0 = rows[j]
            L1, M1, R1, v1 = rows[j + 1]
            for a, b, c, d, ua, ub in [(L0, M0, M1, L1, u0, 0.5 * (u0 + u1)), (M0, R0, R1, M1, 0.5 * (u0 + u1), u1)]:
                f = bm.faces.new([a, b, c, d])
                f.smooth = True
                uvs = [(ua, v0), (ub, v0), (ub, v1), (ua, v1)]
                for loop, uv in zip(f.loops, uvs):
                    loop[uv_lay].uv = uv

    # 4 concentric crown/part azimuth rings (280 cards total, smooth temple & cheek drape)
    for ring_r, z_bias, n_cards, w_rng, sc in [
        (0.018, 0.140, 52, (0.022, 0.030), 0),
        (0.042, 0.124, 76, (0.024, 0.032), 1),
        (0.068, 0.098, 92, (0.020, 0.028), 2),
        (0.076, 0.076, 60, (0.014, 0.022), 3),
    ]:
        for i_c in range(n_cards):
            ang = (i_c / float(n_cards)) * 6.28318 + rng.uniform(-0.08, 0.08)
            qx = part_x + math.cos(ang) * ring_r
            qy = -0.018 + math.sin(ang) * (ring_r * 1.18)
            if qy < -0.095:
                continue
            probe = [qx, qy, z_bias]
            co_hit, _, _ = kd_s.find(probe)
            r0 = np.array(co_hit, dtype=np.float32) + np.array([0.0, 0.0, 0.002], dtype=np.float32)
            # Keep forehead center clear above z=0.072 so cards frame cleanly to left/right
            if r0[1] < -0.055 and abs(r0[0] - part_x) < 0.016:
                r0[0] += 0.016 if r0[0] >= part_x else -0.016
            add_card(r0, rng.uniform(w_rng[0], w_rng[1]), rng.uniform(0.25, 0.32), sc)

    h_me = bpy.data.meshes.new("Nikki_HairCardsMesh")
    bm.to_mesh(h_me)
    bm.free()
    h_obj = bpy.data.objects.new("Nikki_HairCards", h_me)
    bpy.context.scene.collection.objects.link(h_obj)

    h_mat = bpy.data.materials.new("Nikki_HairCardsMat")
    h_mat.use_nodes = True
    h_mat.blend_method = "HASHED"
    nt = h_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.42
    bsdf.inputs["Specular IOR Level"].default_value = 0.45

    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.image = bpy.data.images.load(os.path.join(TEX_DIR, "nikki_hair_atlas_rgba.png"))
    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = bpy.data.images.load(os.path.join(TEX_DIR, "nikki_hair_atlas_normal.jpg"))
    t_nrm.image.colorspace_settings.name = "Non-Color"
    nrm_node = nt.nodes.new("ShaderNodeNormalMap")
    nrm_node.inputs["Strength"].default_value = 0.75

    nt.links.new(t_col.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(t_col.outputs["Alpha"], bsdf.inputs["Alpha"])
    nt.links.new(t_nrm.outputs["Color"], nrm_node.inputs["Color"])
    nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    h_obj.data.materials.append(h_mat)
    print("[HairCards] Built Nikki_ScalpCap + 206 sculpted dark-brunette hair cards.", flush=True)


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


def rebuild_gltf_materials(head_obj):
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

    # Remap all slots on Hero01_ICT_Head by original material name
    for i, slot in enumerate(head_obj.data.materials):
        nm = slot.name if slot else ""
        if "Face" in nm: head_obj.data.materials[i] = m_face
        elif "Back" in nm: head_obj.data.materials[i] = m_back
        elif "Gums" in nm: head_obj.data.materials[i] = m_gums
        elif "Teeth" in nm: head_obj.data.materials[i] = m_teeth
        elif "Cornea" in nm: head_obj.data.materials[i] = m_cornea
        elif "Sclera" in nm or "Iris" in nm: head_obj.data.materials[i] = m_iris
        elif "Lacrimal" in nm or "Caruncle" in nm: head_obj.data.materials[i] = m_lac
        else: head_obj.data.materials[i] = m_invis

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
    generate_pbr_textures()

    # Convert Brows & Lashes Curves into soft glTF-ready dark strand strips BEFORE removing Curves
    build_brows_and_lashes_mesh("Hero01_Brows", "Nikki_Brows", width_scale=0.58, stride=2, base_col=(0.058, 0.040, 0.030, 1.0), alpha=0.72)
    build_brows_and_lashes_mesh("Hero01_Lashes", "Nikki_Lashes", width_scale=0.50, stride=1, base_col=(0.025, 0.018, 0.015, 1.0), alpha=0.82)

    # Remove studio objects & old Curves grooms (not supported in glTF morph export)
    for nm in ["Hero01_Hair", "Hero01_Brows", "Hero01_Lashes", "Hero01_VellusFuzz",
               "Ref_OrthoFront_Hero01", "Ref_StyleSheet_Hero01",
               "StudioBack", "StudioKey", "StudioFill", "StudioRim",
               "RakeLight75", "EyeCatch", "HeroCam"]:
        o = bpy.data.objects.get(nm)
        if o:
            bpy.data.objects.remove(o, do_unlink=True)

    head_obj = bpy.data.objects["Hero01_ICT_Head"]
    bake_id_hero01_into_basis(head_obj)
    build_scalp_cap_and_hair_cards(head_obj)
    rebuild_gltf_materials(head_obj)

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
