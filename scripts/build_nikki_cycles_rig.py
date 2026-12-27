#!/usr/bin/env python3
"""
Build Photorealistic Cycles OptiX Rig: "Nikki" (Inde Navarrette / Obsession-inspired)
====================================================================================
Starts from the verified USC ICT-FaceKit + Digital Emily 2.1 LightStage 4K EXR rig
(`hero01_calibrated.blend`) — ZERO Mandy proportions, ZERO 3D hands!

Upgrades applied:
  1. Replaces Hero01's ponytail + forehead scalp gap with a lush, natural long
     dark-brunette shoulder-length Blender Hair Curves groom (`Nikki_Hair`,
     ~25,000 strands + 3,600 feathered hairline baby hairs + darkened root scalp).
  2. Tunes eyes to deep expressive espresso-brown with crisp corneal catchlights
     and zero shadow-ray darkening; darkens brows/lashes cleanly (zero pale glare).
  3. Recolors ribbed knit top to dark washed-charcoal bedroom tee so clothing
     recedes naturally into dim shadows.
  4. Adds a clean shader-driven `UncannyMakeup` (0.0 .. 1.0) controller inside
     `Hero01_Face_LightStage_Skin` replicating Kate Oja's practical "Uncanny Valley
     Makeup" highlight/contour illusion from Curry Barker's *Obsession* (3:45 AM scene).
  5. Parents head + grooms to `Nikki_HeadPivot` at neck base for natural subtle tilts.
  6. Renders a 4-panel Cycles OptiX Lookdev QA Contact Sheet (`nikki_lookdev_qa.png`).
"""

import math
import os
import sys
import time
import bpy
import numpy as np
from mathutils import Vector, kdtree

HERO01_BLEND = r"C:\Users\chris\.gemini\antigravity\scratch\gta6-phone-tracker\assets_3d\hero_01\hero01_calibrated.blend"
OUT_BLEND = r"C:\Users\chris\.gemini\antigravity\scratch\cursed-phone-director\assets\nikki_calibrated.blend"
QA_DIR = r"C:\Users\chris\.gemini\antigravity\brain\268e23cb-1bca-47b1-9071-9eb89a2a8999\scratch\nikki_qa"
QA_SHEET = r"C:\Users\chris\.gemini\antigravity\brain\268e23cb-1bca-47b1-9071-9eb89a2a8999\nikki_lookdev_qa.png"


def enable_optix_gpus(scene):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.refresh_devices()
    used = []
    for d in prefs.devices:
        if d.type == "OPTIX":
            d.use = True
            used.append(d.name)
        else:
            d.use = False
    scene.cycles.device = "GPU"
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.denoising_prefilter = "ACCURATE"
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.018
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.volume_bounces = 1
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    print(f"[Cycles] Enabled OPTIX GPUs: {used}", flush=True)


def make_nikki_hair_material():
    mat = bpy.data.materials.new("Nikki_DarkBrunette_HairMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    bsdf.parametrization = "MELANIN"
    hinfo = nt.nodes.new("ShaderNodeHairInfo")
    mr_mel = nt.nodes.new("ShaderNodeMapRange")
    mr_mel.inputs["From Min"].default_value = 0.0
    mr_mel.inputs["From Max"].default_value = 1.0
    mr_mel.inputs["To Min"].default_value = 0.82
    mr_mel.inputs["To Max"].default_value = 0.93
    nt.links.new(hinfo.outputs["Random"], mr_mel.inputs["Value"])
    nt.links.new(mr_mel.outputs["Result"], bsdf.inputs["Melanin"])

    mr_rgh = nt.nodes.new("ShaderNodeMapRange")
    mr_rgh.inputs["To Min"].default_value = 0.27
    mr_rgh.inputs["To Max"].default_value = 0.37
    nt.links.new(hinfo.outputs["Random"], mr_rgh.inputs["Value"])
    nt.links.new(mr_rgh.outputs["Result"], bsdf.inputs["Roughness"])

    bsdf.inputs["Melanin Redness"].default_value = 0.16
    bsdf.inputs["Radial Roughness"].default_value = 0.40
    if "Coat" in bsdf.inputs:
        bsdf.inputs["Coat"].default_value = 0.14
    bsdf.inputs["IOR"].default_value = 1.55
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_nikki_long_dark_hair(head_obj):
    """
    Build a realistic long dark-brunette shoulder-length Blender Hair Curves groom
    modeled after Inde Navarrette (Nikki): slight off-center part, natural soft wave,
    face-framing front locks, full hairline coverage (zero scalp gap!), and baby hairs.
    """
    # Remove old Hero01 ponytail
    old = bpy.data.objects.get("Hero01_Hair")
    if old:
        bpy.data.objects.remove(old, do_unlink=True)

    me = head_obj.data
    # Evaluate morphed basis + ID_Hero01 coordinates so roots sit flush on actual head mesh
    n_verts = len(me.vertices)
    verts = np.zeros((n_verts, 3), dtype=np.float32)
    sk_id = me.shape_keys.key_blocks.get("ID_Hero01") if me.shape_keys else None
    if sk_id is not None and sk_id.value > 0.001:
        b_co = np.zeros(n_verts * 3, dtype=np.float32)
        i_co = np.zeros(n_verts * 3, dtype=np.float32)
        me.shape_keys.key_blocks["Basis"].data.foreach_get("co", b_co)
        sk_id.data.foreach_get("co", i_co)
        verts = (b_co + sk_id.value * (i_co - b_co)).reshape(-1, 3)
    else:
        co = np.zeros(n_verts * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        verts = co.reshape(-1, 3)

    # Collect scalp emission triangles & hairline points
    # Head bounds: X in [-0.116, 0.116], Y in [-0.129 (front), +0.084 (back)], Z in [-0.186, +0.146]
    emit_tris = []
    emit_areas = []
    hairline_pts = []
    front_lock_pts = []

    def is_scalp(p):
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        # Natural forehead hairline arch: dips gently lower at temples, sits cleanly at z=0.068 center
        # (eliminates the pale forehead gap seen in Hero01!)
        hl_z = 0.067 - 0.19 * (x * x) * 18.0
        hl_z = max(0.044, min(0.068, hl_z))
        # Above forehead hairline in front, down to nape in back
        if y < -0.055:
            return z >= hl_z and abs(x) < 0.086
        elif y < 0.015:
            # Sideburn/temple region above ear
            return z >= (0.018 if abs(x) > 0.058 else hl_z)
        else:
            # Crown & back of skull down to nape
            return z >= -0.032

    for poly in me.polygons:
        if len(poly.vertices) < 3:
            continue
        vs = [verts[vi] for vi in poly.vertices]
        c = sum(vs) / len(vs)
        if not is_scalp(c):
            continue
        # Subdivide quad into 2 tris
        tris = [(vs[0], vs[1], vs[2])]
        if len(vs) == 4:
            tris.append((vs[0], vs[2], vs[3]))
        for a, b, d in tris:
            area = float(np.linalg.norm(np.cross(b - a, d - a))) * 0.5
            if area > 1e-8:
                emit_tris.append((a, b, d))
                emit_areas.append(area)
        # Track forehead/temple hairline & front face-framing zone
        if c[1] < -0.032 and c[2] < 0.082:
            hairline_pts.append(c)
            if abs(c[0]) > 0.020 and abs(c[0]) < 0.075:
                front_lock_pts.append(c)

    emit_areas = np.array(emit_areas, dtype=np.float64)
    emit_probs = emit_areas / emit_areas.sum()
    rng = np.random.RandomState(42)

    # Slight natural off-center part (classic Nikki / Inde Navarrette look)
    part_x = 0.012
    n_pts = 18
    t_prof = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)

    # Skull ellipsoid for collision push-out so hair drapes cleanly around head/cheeks/shoulders
    def push_outside_head_and_shoulders(p, is_front_strand=False):
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        # 1. Cranium / face ellipsoid
        cx, cy, cz = 0.0, -0.012, 0.028
        rx, ry, rz = 0.079, 0.102, 0.118
        if z < 0.02:
            # Narrower along cheeks/jaw so hair frames face closely and naturally!
            t_j = min(1.0, (0.02 - z) / 0.11)
            rx = 0.079 * (1.0 - 0.16 * t_j)
            ry = 0.102 * (1.0 - 0.14 * t_j)
        dx, dy, dz = (x - cx) / rx, (y - cy) / ry, (z - cz) / rz
        d2 = dx * dx + dy * dy + dz * dz
        if d2 < 1.02 and z > -0.095:
            s = math.sqrt(1.02 / max(d2, 1e-6))
            x = cx + (x - cx) * s
            y = cy + (y - cy) * s
            z = cz + (z - cz) * s
        # 2. Neck & shoulder drape (pushes hair smoothly over collarbone/shoulders)
        if z < -0.082:
            neck_r = 0.056 + max(0.0, (-0.082 - z) * 0.72)
            nx = x
            ny = y - 0.004
            nr = math.hypot(nx, ny)
            if nr < neck_r:
                s = neck_r / max(nr, 1e-5)
                x = nx * s
                y = 0.004 + ny * s
            # Shoulder shelf below z = -0.145
            if z < -0.140 and abs(x) > 0.055:
                sh_y = -0.015
                if abs(y - sh_y) < 0.048:
                    y = sh_y + (0.050 if y >= sh_y else -0.050)
        return np.array([x, y, z], dtype=np.float32)

    def trace_guide(r0):
        x0, y0, z0 = float(r0[0]), float(r0[1]), float(r0[2])
        side = 1.0 if x0 >= part_x else -1.0
        dist_part = abs(x0 - part_x)
        is_front = (y0 < -0.015)
        is_back = (y0 > 0.025)

        # Length: long natural shoulder-length hair (24-31 cm), slightly layered in front
        if is_front and dist_part < 0.045:
            length = rng.uniform(0.245, 0.295)
        elif is_back:
            length = rng.uniform(0.275, 0.330)
        else:
            length = rng.uniform(0.265, 0.315)

        pts = np.zeros((n_pts, 3), dtype=np.float32)
        # Embed root 1.5mm slightly inside scalp for seamless contact
        pts[0] = r0 + np.array([0.0, 0.0, -0.0012], dtype=np.float32)
        cur = pts[0].copy()

        # Initial root lift away from part line
        up_lift = 0.38 * math.exp(-dist_part * 22.0) + 0.14
        out_x = side * (0.78 if not is_back else 0.35)
        out_y = -0.14 if is_front else (0.45 if is_back else 0.10)
        vel = np.array([out_x, out_y, up_lift], dtype=np.float32)
        vel /= max(np.linalg.norm(vel), 1e-6)

        wave_ph = rng.uniform(0.0, 6.283)
        wave_freq = rng.uniform(4.2, 6.4)
        wave_amp = rng.uniform(0.0028, 0.0062)
        step = length / (n_pts - 1)

        for j in range(1, n_pts):
            tj = j / float(n_pts - 1)
            # Gravity dominates after initial crown drape
            grav = np.array([
                side * (0.16 * (1.0 - tj) + 0.03),
                (-0.08 if is_front else (0.18 if is_back else 0.02)) * (1.0 - 0.6 * tj),
                -0.96,
            ], dtype=np.float32)
            grav /= np.linalg.norm(grav)
            blend = 0.45 if j <= 2 else 0.28
            vel = vel * (1.0 - blend) + grav * blend
            vel /= np.linalg.norm(vel)
            cur = cur + vel * step

            # Soft natural wavy body (Inde Navarrette dark brunette natural wave)
            w_env = (tj ** 1.35) * (1.0 - 0.15 * tj)
            cur[0] += math.sin(tj * wave_freq + wave_ph) * wave_amp * w_env
            cur[1] += math.cos(tj * wave_freq * 0.85 + wave_ph) * (wave_amp * 0.65) * w_env

            # Keep front face-framing strands softly outside eyes/nose while grazing cheeks
            if is_front and cur[2] > -0.04 and abs(cur[0]) < 0.056 and cur[1] < -0.045:
                cur[0] = side * max(abs(cur[0]), 0.056 + 0.006 * tj)

            if j >= 2:
                cur = push_outside_head_and_shoulders(cur, is_front)
            pts[j] = cur
        return pts

    # 1. Build 260 guide strands
    n_guides = 260
    g_tris = rng.choice(len(emit_tris), size=n_guides, p=emit_probs)
    guides = []
    kd_g = kdtree.KDTree(n_guides)
    for gi, idx_t in enumerate(g_tris):
        a, b, d = emit_tris[idx_t]
        u1, u2 = rng.rand(), rng.rand()
        if u1 + u2 > 1.0:
            u1, u2 = 1.0 - u1, 1.0 - u2
        r0 = a + u1 * (b - a) + u2 * (d - a)
        g = trace_guide(r0)
        guides.append(g)
        kd_g.insert(r0.tolist(), gi)
    kd_g.balance()

    # 2. Populate 21,000 child strands with natural clumping & delicate flyaways
    all_pts = []
    all_sizes = []
    all_rads = []
    rad_main = np.linspace(0.000046, 0.000018, n_pts, dtype=np.float32)
    clump_w = (0.12 + 0.58 * (t_prof ** 1.25))[:, None]
    frizz_w = (0.0014 * (t_prof ** 1.35))[:, None]

    n_children = 21000
    c_tris = rng.choice(len(emit_tris), size=n_children, p=emit_probs)
    for idx_t in c_tris:
        a, b, d = emit_tris[idx_t]
        u1, u2 = rng.rand(), rng.rand()
        if u1 + u2 > 1.0:
            u1, u2 = 1.0 - u1, 1.0 - u2
        r = a + u1 * (b - a) + u2 * (d - a)
        _, gi, _ = kd_g.find(r.tolist())
        g = guides[gi]
        st = g + (r - g[0]) * (1.0 - clump_w)
        if rng.rand() < 0.055:
            # Soft realistic flyaway strands catching rim light
            st = st + rng.randn(n_pts, 3).astype(np.float32) * (0.0038 * (t_prof[:, None] ** 1.25))
        else:
            st = st + rng.randn(n_pts, 3).astype(np.float32) * frizz_w
        all_pts.append(st)
        all_sizes.append(n_pts)
        all_rads.append(rad_main)

    # 3. Feathered forehead & temple hairline baby hairs (3,600 strands -> zero harsh wig edge!)
    if hairline_pts:
        h_arr = np.array(hairline_pts, dtype=np.float32)
        rad_b = np.array([0.000032, 0.000024, 0.000014, 0.000006], dtype=np.float32)
        for _ in range(3600):
            r = h_arr[rng.randint(len(h_arr))] + (rng.rand(3).astype(np.float32) - 0.5) * np.array([0.007, 0.003, 0.006], dtype=np.float32)
            side = 1.0 if r[0] >= part_x else -1.0
            ln = rng.uniform(0.010, 0.026)
            d1 = np.array([side * 0.65, 0.25, -0.52], dtype=np.float32) + (rng.rand(3).astype(np.float32) - 0.5) * 0.28
            d1 /= np.linalg.norm(d1)
            st = np.array([r, r + d1 * ln * 0.35, r + d1 * ln * 0.72, r + d1 * ln], dtype=np.float32)
            all_pts.append(st)
            all_sizes.append(4)
            all_rads.append(rad_b)

    cdata = bpy.data.hair_curves.new("Nikki_HairCurves")
    cdata.add_curves(all_sizes)
    cdata.points.foreach_set("position", np.vstack(all_pts).ravel())
    if "radius" not in cdata.attributes:
        cdata.attributes.new("radius", "FLOAT", "POINT")
    cdata.attributes["radius"].data.foreach_set("value", np.concatenate(all_rads))
    cdata.materials.append(make_nikki_hair_material())
    hobj = bpy.data.objects.new("Nikki_Hair", cdata)
    bpy.context.scene.collection.objects.link(hobj)
    print(f"[NikkiHair] Built {len(all_sizes)} dark-brunette shoulder-length Hair Curves!", flush=True)
    return hobj


def tune_eyes_brows_lashes_wardrobe():
    # 1. Deep expressive espresso-brown irises (Inde Navarrette look)
    eye_mat = bpy.data.materials.get("Eye_Sclera_Iris")
    if eye_mat and eye_mat.use_nodes:
        nt = eye_mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf and bsdf.inputs["Base Color"].is_linked:
            src_sock = bsdf.inputs["Base Color"].links[0].from_socket
            hsv = nt.nodes.new("ShaderNodeHueSaturation")
            hsv.name = "Nikki_IrisTone"
            hsv.inputs["Hue"].default_value = 0.492
            hsv.inputs["Saturation"].default_value = 1.15
            hsv.inputs["Value"].default_value = 0.54
            nt.links.new(src_sock, hsv.inputs["Color"])
            nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
            print("[NikkiEyes] Tuned Eye_Sclera_Iris to deep expressive espresso brown.", flush=True)

    # 2. Verify Eye_Cornea has shadow-ray transparency so cornea NEVER darkens iris
    cornea_mat = bpy.data.materials.get("Eye_Cornea")
    if cornea_mat and cornea_mat.use_nodes:
        nt = cornea_mat.node_tree
        has_lp = any(n.type == "LIGHT_PATH" for n in nt.nodes)
        if not has_lp:
            out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
            if out and out.inputs["Surface"].is_linked:
                orig = out.inputs["Surface"].links[0].from_socket
                lp = nt.nodes.new("ShaderNodeLightPath")
                tr = nt.nodes.new("ShaderNodeBsdfTransparent")
                mx = nt.nodes.new("ShaderNodeMixShader")
                nt.links.new(lp.outputs["Is Shadow Ray"], mx.inputs["Fac"])
                nt.links.new(orig, mx.inputs[1])
                nt.links.new(tr.outputs["BSDF"], mx.inputs[2])
                nt.links.new(mx.outputs["Shader"], out.inputs["Surface"])
                print("[NikkiEyes] Wired Is Shadow Ray -> Transparent on Eye_Cornea.", flush=True)

    # 3. Dark natural brunette brows & lashes (zero pale glare)
    for obj_name, mel, rgh in [("Hero01_Brows", 0.90, 0.34), ("Hero01_Lashes", 0.94, 0.34)]:
        obj = bpy.data.objects.get(obj_name)
        if obj and obj.data.materials:
            mat = obj.data.materials[0]
            if mat and mat.use_nodes:
                for n in mat.node_tree.nodes:
                    if n.type == "BSDF_HAIR_PRINCIPLED":
                        n.inputs["Melanin"].default_value = mel
                        n.inputs["Melanin Redness"].default_value = 0.14
                        n.inputs["Roughness"].default_value = rgh
                        n.inputs["Radial Roughness"].default_value = 0.42
                        if "Coat" in n.inputs:
                            n.inputs["Coat"].default_value = 0.04

    # 4. Dark charcoal/washed-black bedroom knit top (recedes naturally into shadows)
    top_mat = bpy.data.materials.get("Hero01_RibKnitMat")
    if top_mat and top_mat.use_nodes:
        bsdf = next((n for n in top_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            if bsdf.inputs["Base Color"].is_linked:
                for lk in list(bsdf.inputs["Base Color"].links):
                    top_mat.node_tree.links.remove(lk)
            bsdf.inputs["Base Color"].default_value = (0.022, 0.024, 0.028, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.88
            if "Sheen Weight" in bsdf.inputs:
                bsdf.inputs["Sheen Weight"].default_value = 0.25
            print("[NikkiWardrobe] Tuned top to dark charcoal bedroom knit.", flush=True)


def inject_uncanny_makeup_shader_and_scalp_root():
    """
    Injects TWO targeted upgrades into `Hero01_Face_LightStage_Skin`:
      1. Dark brunette root-scalp blending (z > 0.066) so the hair part NEVER shows a pale scalp seam.
      2. `UncannyMakeup` (Value node, 0.0 .. 1.0) implementing Kate Oja's practical
         "Uncanny Valley Makeup" from Curry Barker's *Obsession*:
           - Subtle cheek warmth muting (flatter matte base)
           - Hollow vertical cheek contour shadows & circular orbital under-eye shadows
           - Pale matte highlight lifts on nose bridge, high cheekbones, and inner eye corners
    """
    mat = bpy.data.materials.get("Hero01_Face_LightStage_Skin")
    if not mat or not mat.use_nodes:
        return
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf or not bsdf.inputs["Base Color"].is_linked:
        return

    src_col = bsdf.inputs["Base Color"].links[0].from_socket
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    # Helper to build 2D Gaussian-like box mask in (|X|, Z)
    abs_x = nt.nodes.new("ShaderNodeMath")
    abs_x.operation = "ABSOLUTE"
    nt.links.new(sep.outputs["X"], abs_x.inputs[0])

    def make_ellip_mask(cx, cz, rx, rz, front_y_max=-0.035):
        dx = nt.nodes.new("ShaderNodeMath"); dx.operation = "SUBTRACT"
        nt.links.new(abs_x.outputs["Value"], dx.inputs[0]); dx.inputs[1].default_value = cx
        dxn = nt.nodes.new("ShaderNodeMath"); dxn.operation = "DIVIDE"
        nt.links.new(dx.outputs["Value"], dxn.inputs[0]); dxn.inputs[1].default_value = rx
        dx2 = nt.nodes.new("ShaderNodeMath"); dx2.operation = "MULTIPLY"
        nt.links.new(dxn.outputs["Value"], dx2.inputs[0]); nt.links.new(dxn.outputs["Value"], dx2.inputs[1])

        dz = nt.nodes.new("ShaderNodeMath"); dz.operation = "SUBTRACT"
        nt.links.new(sep.outputs["Z"], dz.inputs[0]); dz.inputs[1].default_value = cz
        dzn = nt.nodes.new("ShaderNodeMath"); dzn.operation = "DIVIDE"
        nt.links.new(dz.outputs["Value"], dzn.inputs[0]); dzn.inputs[1].default_value = rz
        dz2 = nt.nodes.new("ShaderNodeMath"); dz2.operation = "MULTIPLY"
        nt.links.new(dzn.outputs["Value"], dz2.inputs[0]); nt.links.new(dzn.outputs["Value"], dz2.inputs[1])

        d2 = nt.nodes.new("ShaderNodeMath"); d2.operation = "ADD"
        nt.links.new(dx2.outputs["Value"], d2.inputs[0]); nt.links.new(dz2.outputs["Value"], d2.inputs[1])

        fall = nt.nodes.new("ShaderNodeMapRange"); fall.clamp = True; fall.interpolation_type = "SMOOTHSTEP"
        fall.inputs["From Min"].default_value = 0.0
        fall.inputs["From Max"].default_value = 1.0
        fall.inputs["To Min"].default_value = 1.0
        fall.inputs["To Max"].default_value = 0.0
        nt.links.new(d2.outputs["Value"], fall.inputs["Value"])

        fy = nt.nodes.new("ShaderNodeMapRange"); fy.clamp = True
        fy.inputs["From Min"].default_value = front_y_max - 0.025
        fy.inputs["From Max"].default_value = front_y_max
        fy.inputs["To Min"].default_value = 1.0
        fy.inputs["To Max"].default_value = 0.0
        nt.links.new(sep.outputs["Y"], fy.inputs["Value"])

        out_m = nt.nodes.new("ShaderNodeMath"); out_m.operation = "MULTIPLY"
        nt.links.new(fall.outputs["Result"], out_m.inputs[0])
        nt.links.new(fy.outputs["Result"], out_m.inputs[1])
        return out_m.outputs["Value"]

    # 1. Scalp dark root tone (blends seamlessly under dark brunette hair part!)
    scalp_z = nt.nodes.new("ShaderNodeMapRange"); scalp_z.clamp = True; scalp_z.interpolation_type = "SMOOTHSTEP"
    scalp_z.inputs["From Min"].default_value = 0.064
    scalp_z.inputs["From Max"].default_value = 0.082
    scalp_z.inputs["To Min"].default_value = 0.0
    scalp_z.inputs["To Max"].default_value = 0.78
    nt.links.new(sep.outputs["Z"], scalp_z.inputs["Value"])

    mix_scalp = nt.nodes.new("ShaderNodeMix"); mix_scalp.data_type = "RGBA"
    nt.links.new(scalp_z.outputs["Result"], mix_scalp.inputs["Factor"])
    nt.links.new(src_col, mix_scalp.inputs["A"])
    mix_scalp.inputs["B"].default_value = (0.042, 0.028, 0.022, 1.0)

    # 2. UncannyMakeup driver value (default 0.0 = 100% natural warm human skin!)
    u_val = nt.nodes.new("ShaderNodeValue")
    u_val.name = "UncannyMakeup"
    u_val.outputs[0].default_value = 0.0

    # Slight pale matte desaturation when UncannyMakeup > 0
    hsv_u = nt.nodes.new("ShaderNodeHueSaturation")
    hsv_u.inputs["Saturation"].default_value = 0.80
    hsv_u.inputs["Value"].default_value = 1.03
    nt.links.new(mix_scalp.outputs["Result"], hsv_u.inputs["Color"])

    mix_u_base = nt.nodes.new("ShaderNodeMix"); mix_u_base.data_type = "RGBA"
    nt.links.new(u_val.outputs[0], mix_u_base.inputs["Factor"])
    nt.links.new(mix_scalp.outputs["Result"], mix_u_base.inputs["A"])
    nt.links.new(hsv_u.outputs["Color"], mix_u_base.inputs["B"])

    # Contour masks: orbital under-eye shadow + hollow cheek sweep
    m_orbit = make_ellip_mask(cx=0.032, cz=0.008, rx=0.022, rz=0.017, front_y_max=-0.055)
    m_cheek = make_ellip_mask(cx=0.052, cz=-0.026, rx=0.020, rz=0.024, front_y_max=-0.030)
    m_shd_sum = nt.nodes.new("ShaderNodeMath"); m_shd_sum.operation = "MAXIMUM"
    nt.links.new(m_orbit, m_shd_sum.inputs[0]); nt.links.new(m_cheek, m_shd_sum.inputs[1])

    m_shd_fac = nt.nodes.new("ShaderNodeMath"); m_shd_fac.operation = "MULTIPLY"
    nt.links.new(m_shd_sum.outputs["Value"], m_shd_fac.inputs[0])
    nt.links.new(u_val.outputs[0], m_shd_fac.inputs[1])
    m_shd_sc = nt.nodes.new("ShaderNodeMath"); m_shd_sc.operation = "MULTIPLY"
    nt.links.new(m_shd_fac.outputs["Value"], m_shd_sc.inputs[0])
    m_shd_sc.inputs[1].default_value = 0.42

    mix_shd = nt.nodes.new("ShaderNodeMix"); mix_shd.data_type = "RGBA"; mix_shd.blend_type = "MULTIPLY"
    nt.links.new(m_shd_sc.outputs["Value"], mix_shd.inputs["Factor"])
    nt.links.new(mix_u_base.outputs["Result"], mix_shd.inputs["A"])
    mix_shd.inputs["B"].default_value = (0.48, 0.44, 0.43, 1.0)

    # Highlight masks: nose bridge + high cheekbone plane + inner tear ducts
    m_nose = make_ellip_mask(cx=0.0, cz=0.002, rx=0.009, rz=0.022, front_y_max=-0.085)
    m_ch_hi = make_ellip_mask(cx=0.045, cz=-0.004, rx=0.016, rz=0.011, front_y_max=-0.048)
    m_hi_sum = nt.nodes.new("ShaderNodeMath"); m_hi_sum.operation = "MAXIMUM"
    nt.links.new(m_nose, m_hi_sum.inputs[0]); nt.links.new(m_ch_hi, m_hi_sum.inputs[1])

    m_hi_fac = nt.nodes.new("ShaderNodeMath"); m_hi_fac.operation = "MULTIPLY"
    nt.links.new(m_hi_sum.outputs["Value"], m_hi_fac.inputs[0])
    nt.links.new(u_val.outputs[0], m_hi_fac.inputs[1])
    m_hi_sc = nt.nodes.new("ShaderNodeMath"); m_hi_sc.operation = "MULTIPLY"
    nt.links.new(m_hi_fac.outputs["Value"], m_hi_sc.inputs[0])
    m_hi_sc.inputs[1].default_value = 0.24

    mix_hi = nt.nodes.new("ShaderNodeMix"); mix_hi.data_type = "RGBA"; mix_hi.blend_type = "SCREEN"
    nt.links.new(m_hi_sc.outputs["Value"], mix_hi.inputs["Factor"])
    nt.links.new(mix_shd.outputs["Result"], mix_hi.inputs["A"])
    mix_hi.inputs["B"].default_value = (0.85, 0.83, 0.80, 1.0)

    nt.links.new(mix_hi.outputs["Result"], bsdf.inputs["Base Color"])
    print("[NikkiSkin] Injected scalp root blend + Kate Oja UncannyMakeup shader control.", flush=True)


def setup_head_pivot(head_obj, hair_obj):
    pivot = bpy.data.objects.get("Nikki_HeadPivot")
    if pivot is None:
        pivot = bpy.data.objects.new("Nikki_HeadPivot", None)
        pivot.empty_display_type = "PLAIN_AXES"
        pivot.empty_display_size = 0.05
        pivot.location = (0.0, 0.012, -0.105)
        bpy.context.scene.collection.objects.link(pivot)

    for nm in ["Hero01_ICT_Head", "Nikki_Hair", "Hero01_Brows", "Hero01_Lashes", "Hero01_VellusFuzz"]:
        o = bpy.data.objects.get(nm)
        if o and o.parent != pivot:
            mw = o.matrix_world.copy()
            o.parent = pivot
            o.matrix_parent_inverse = pivot.matrix_world.inverted()
            o.matrix_world = mw
    return pivot


def render_4panel_lookdev_qa(scene, head_obj, pivot):
    os.makedirs(QA_DIR, exist_ok=True)
    # Remove studio reference empties & background plane so we build clean practical horror lighting
    for nm in ["Ref_OrthoFront_Hero01", "Ref_StyleSheet_Hero01", "StudioBack", "StudioKey", "StudioFill", "StudioRim", "RakeLight75", "EyeCatch"]:
        o = bpy.data.objects.get(nm)
        if o:
            o.hide_render = True

    # Create dark matte bedroom wall behind Nikki
    bpy.ops.mesh.primitive_plane_add(size=3.0, location=(0.0, 0.65, 0.0), rotation=(math.radians(90), 0.0, 0.0))
    wall = bpy.context.active_object
    wall.name = "QA_RoomWall"
    wm = bpy.data.materials.new("QA_WallMat")
    wm.use_nodes = True
    wbsdf = wm.node_tree.nodes["Principled BSDF"]
    wbsdf.inputs["Base Color"].default_value = (0.032, 0.034, 0.040, 1.0)
    wbsdf.inputs["Roughness"].default_value = 0.92
    wall.data.materials.append(wm)

    # Dark night ambient world
    w = scene.world
    w.use_nodes = True
    w.node_tree.nodes.clear()
    wout = w.node_tree.nodes.new("ShaderNodeOutputWorld")
    wbg = w.node_tree.nodes.new("ShaderNodeBackground")
    wbg.inputs["Color"].default_value = (0.012, 0.016, 0.024, 1.0)
    wbg.inputs["Strength"].default_value = 0.28
    w.node_tree.links.new(wbg.outputs["Background"], wout.inputs["Surface"])

    # Practical Key + Rim + Eye Catchlight
    def make_area(name, loc, rot_deg, energy, color, size):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy = energy
        ld.color = color
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        scene.collection.objects.link(lo)
        return lo

    key = make_area("QA_Key", (-0.55, -0.75, 0.30), (68, 0, -34), 32.0, (1.0, 0.86, 0.72), 0.55)
    fill = make_area("QA_Fill", (0.65, -0.60, 0.10), (80, 0, 42), 7.5, (0.62, 0.76, 1.0), 0.75)
    rim = make_area("QA_Rim", (0.42, 0.45, 0.42), (118, 0, 140), 22.0, (0.72, 0.84, 1.0), 0.45)

    # Portrait Camera (85mm cinema lens)
    cam = bpy.data.objects.get("HeroCam")
    cam.location = (0.0, -0.82, 0.005)
    cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    cam.data.lens = 85.0
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = 0.72
    cam.data.dof.aperture_fstop = 2.8
    scene.camera = cam

    scene.render.resolution_x = 480
    scene.render.resolution_y = 640
    scene.render.resolution_percentage = 100
    scene.cycles.samples = 64
    scene.render.image_settings.file_format = "PNG"

    kbs = head_obj.data.shape_keys.key_blocks
    u_node = bpy.data.materials["Hero01_Face_LightStage_Skin"].node_tree.nodes.get("UncannyMakeup")

    def reset_expr():
        for k in kbs:
            if k.name not in ("Basis", "ID_Hero01"):
                k.value = 0.0
        pivot.rotation_euler = (0.0, 0.0, 0.0)
        if u_node:
            u_node.outputs[0].default_value = 0.0

    panels = [
        (
            "p1_natural_neutral",
            "1. Natural Neutral (Warm Room)",
            {},
            0.0,
            (0.0, 0.0, 0.0),
            (32.0, (1.0, 0.86, 0.72), 7.5, 22.0, 0.28),
        ),
        (
            "p2_warm_duchenne",
            "2. Genuine Duchenne Smile",
            {
                "mouthSmile_L": 0.62, "mouthSmile_R": 0.58,
                "cheekSquint_L": 0.52, "cheekSquint_R": 0.48,
                "eyeSquint_L": 0.32, "eyeSquint_R": 0.30,
                "jawOpen": 0.14, "mouthUpperUp_L": 0.12, "mouthUpperUp_R": 0.12,
            },
            0.0,
            (math.radians(-2.0), math.radians(2.5), math.radians(-3.0)),
            (34.0, (1.0, 0.88, 0.74), 8.5, 22.0, 0.30),
        ),
        (
            "p3_bedroom_345am",
            "3. 3:45 AM Bedroom Corner (Natural)",
            {
                "browDown_L": 0.12, "browDown_R": 0.08,
                "eyeWide_L": 0.06, "eyeWide_R": 0.06,
            },
            0.0,
            (math.radians(3.5), math.radians(-1.5), math.radians(2.0)),
            (11.0, (0.64, 0.78, 1.0), 1.8, 16.0, 0.06),
        ),
        (
            "p4_obsession_uncanny",
            "4. Obsession Uncanny (Factor 0.82)",
            {
                "mouthSmile_L": 0.32, "mouthSmile_R": 0.28,
                "cheekSquint_L": 0.0, "cheekSquint_R": 0.0,
                "eyeWide_L": 0.18, "eyeWide_R": 0.18,
                "browInnerUp_L": 0.10, "browInnerUp_R": 0.06,
            },
            0.82,
            (math.radians(4.5), math.radians(0.0), math.radians(0.0)),
            (13.5, (0.76, 0.84, 0.96), 2.5, 14.0, 0.07),
        ),
    ]

    paths = []
    for fname, label, expr, u_fac, rot, (ke, kc, fe, re, ws) in panels:
        reset_expr()
        for kname, val in expr.items():
            if kname in kbs:
                kbs[kname].value = val
        pivot.rotation_euler = rot
        if u_node:
            u_node.outputs[0].default_value = u_fac
        key.data.energy = ke
        key.data.color = kc
        fill.data.energy = fe
        rim.data.energy = re
        wbg.inputs["Strength"].default_value = ws

        out_p = os.path.join(QA_DIR, f"{fname}.png")
        scene.render.filepath = out_p
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"[QA] Rendered {fname} in {time.time() - t0:.2f}s", flush=True)
        paths.append((out_p, label))

    # Reset to clean neutral & remove temporary QA lights/wall before saving calibrated .blend
    reset_expr()
    for o in [wall, key, fill, rim]:
        bpy.data.objects.remove(o, do_unlink=True)

    os.makedirs(os.path.dirname(OUT_BLEND), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print(f"[Saved] {OUT_BLEND}", flush=True)

    # Stitch 4-panel horizontal contact sheet using Blender's PIL/numpy or pure bpy.data.images
    imgs = []
    for p, _ in paths:
        im = bpy.data.images.load(p)
        w0, h0 = im.size[0], im.size[1]
        arr = np.array(im.pixels[:], dtype=np.float32).reshape(h0, w0, 4)
        imgs.append(arr)
        bpy.data.images.remove(im)
    sheet = np.concatenate(imgs, axis=1)
    sh_h, sh_w = sheet.shape[0], sheet.shape[1]
    out_im = bpy.data.images.new("NikkiQASheet", width=sh_w, height=sh_h, alpha=True)
    out_im.pixels.foreach_set(sheet.ravel())
    out_im.filepath_raw = QA_SHEET
    out_im.file_format = "PNG"
    out_im.save()
    print(f"[QA Sheet] Saved {QA_SHEET} ({sh_w}x{sh_h})", flush=True)


def main():
    bpy.ops.wm.open_mainfile(filepath=HERO01_BLEND)
    scene = bpy.context.scene
    enable_optix_gpus(scene)
    head_obj = bpy.data.objects["Hero01_ICT_Head"]
    hair_obj = build_nikki_long_dark_hair(head_obj)
    tune_eyes_brows_lashes_wardrobe()
    inject_uncanny_makeup_shader_and_scalp_root()
    pivot = setup_head_pivot(head_obj, hair_obj)
    render_4panel_lookdev_qa(scene, head_obj, pivot)


if __name__ == "__main__":
    main()
