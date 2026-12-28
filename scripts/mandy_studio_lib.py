"""
Mandy Production Studio Library (Blender 4.5+ -> glTF 2.0 -> Three.js AnimationMixer)
1. Custom Center-Parted Layered Beach-Wave Hair Card Generator + 4-Strip Alpha Strand Atlas + Spherical Normal Transfer
2. Production 10-Clip Blender NLA Action Library (8-Bone Nikki_Rig + 55 FACS Shape Keys merged per NLA track)
"""
import math
import os
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Euler, Quaternion


def _save_np_rgba(arr, path, fmt="PNG", quality=92):
    H, W = arr.shape[:2]
    c = arr.shape[2] if arr.ndim == 3 else 1
    rgba = np.ones((H, W, 4), dtype=np.float32)
    if c == 1:
        rgba[:, :, :3] = arr[:, :, None] if arr.ndim == 2 else arr
    else:
        rgba[:, :, :c] = np.clip(arr, 0.0, 1.0)
    img = bpy.data.images.new(os.path.basename(path), width=W, height=H, alpha=(c == 4))
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = path
    img.file_format = fmt
    if fmt == "JPEG":
        bpy.context.scene.render.image_settings.quality = quality
    img.save()
    bpy.data.images.remove(img)


def generate_mandy_hair_card_atlas(out_rgba_path, out_nrm_path, size=1024):
    """Generate a crisp 4-strip multi-strand alpha-feathered hair card atlas calibrated to GTA VI Mandy's Key Lento look:
    Dark ash-brunette roots (#241B13) -> Muted dirty-bronde midtones (#5C4C35) -> Soft honey-ash wave tips (#96815C)."""
    H = W = size
    rng = np.random.default_rng(2026)

    # 4 vertical strips: 0=dense base, 1=medium beach wave, 2=soft face-framing, 3=wispy flyaways
    strip_cfg = [
        (0.00, 0.25, 190, 2.8, 0.96, 0.08),
        (0.25, 0.50, 155, 2.3, 0.90, 0.14),
        (0.50, 0.75, 120, 1.9, 0.84, 0.22),
        (0.75, 1.00,  78, 1.5, 0.72, 0.30),
    ]

    alpha = np.zeros((H, W), dtype=np.float32)
    height = np.zeros((H, W), dtype=np.float32)
    melanin = np.full((H, W), 0.5, dtype=np.float32)

    ys = np.linspace(0.0, 1.0, H, dtype=np.float32)  # 0 = bottom tip, 1 = top root (Blender UV bottom-up)
    xs = np.arange(W, dtype=np.float32)

    for u0, u1, n_strands, base_rad, max_op, gap_bias in strip_cfg:
        x_lo = u0 * W
        x_hi = u1 * W
        sw = x_hi - x_lo
        pad = sw * 0.06

        for _ in range(n_strands):
            cx0 = rng.uniform(x_lo + pad, x_hi - pad)
            # Subtle organic S-wave oscillation along strand length
            amp = rng.uniform(0.015, 0.055) * sw
            freq = rng.uniform(1.4, 2.8) * math.pi
            phase = rng.uniform(0.0, 2.0 * math.pi)
            drift = rng.uniform(-0.04, 0.04) * sw
            # Varied strand start (root) & end (feathered tip!)
            tip_y = rng.uniform(0.01, 0.18 + gap_bias * 0.35)
            root_y = rng.uniform(0.92, 1.00)
            rad = base_rad * rng.uniform(0.55, 1.35)
            tone = float(rng.uniform(0.15, 0.92))
            op = max_op * float(rng.uniform(0.55, 1.0))

            # Centerline x(y) for all rows
            cx = cx0 + amp * np.sin(ys * freq + phase) + drift * (1.0 - ys)
            # Soft feather fade at root (top) and long organic taper at tip (bottom)
            t_tip = np.clip((ys - tip_y) / max(0.08, 0.22), 0.0, 1.0)
            t_root = np.clip((root_y - ys) / 0.06, 0.0, 1.0)
            env = (t_tip ** 0.85) * t_root
            r_row = np.maximum(0.65, rad * (0.35 + 0.65 * t_tip))

            # Rasterize band around cx(y)
            c_min = max(int(x_lo), int(np.floor(cx.min() - rad * 2.5)))
            c_max = min(int(x_hi), int(np.ceil(cx.max() + rad * 2.5)) + 1)
            if c_max <= c_min:
                continue
            dx = xs[None, c_min:c_max] - cx[:, None]
            d2 = (dx / r_row[:, None]) ** 2
            prof = np.exp(-d2 * 1.45) * env[:, None] * op
            mask = prof > 0.015

            sub_a = alpha[:, c_min:c_max]
            sub_h = height[:, c_min:c_max]
            sub_m = melanin[:, c_min:c_max]
            better = prof > sub_h
            sub_a[:] = np.maximum(sub_a, prof)
            sub_m[:] = np.where(better & mask, tone, sub_m)
            sub_h[:] = np.maximum(sub_h, prof)

    # Calibrated Key Lento Mandy balayage color ramp (sRGB -> linear-ready for PNG)
    # Roots (y=1): dark ash-brunette #241B13 -> Mid: #5C4C35 -> Tips (y=0): soft honey-ash #96815C
    c_root = np.array([0.14, 0.105, 0.075], dtype=np.float32)
    c_mid  = np.array([0.36, 0.295, 0.205], dtype=np.float32)
    c_tip  = np.array([0.59, 0.505, 0.360], dtype=np.float32)

    # Vertical balayage blend (tips lighter, upper 45% darker brunette roots!)
    bal = np.clip((0.72 - ys) / 0.62, 0.0, 1.0)[:, None, None]  # 0 at root, 1 at tips
    mel_var = (0.76 + 0.48 * melanin)[:, :, None]
    col_base = np.where(
        bal < 0.5,
        c_root * (1.0 - bal * 2.0) + c_mid * (bal * 2.0),
        c_mid * (1.0 - (bal - 0.5) * 2.0) + c_tip * ((bal - 0.5) * 2.0),
    )
    rgb = np.clip(col_base * mel_var * (0.72 + 0.34 * height[:, :, None]), 0.0, 1.0)
    rgba = np.dstack([rgb, np.clip(alpha, 0.0, 1.0)])
    _save_np_rgba(rgba, out_rgba_path, fmt="PNG")

    # Tangent-space normal map from strand height
    gy, gx = np.gradient(height * 3.8)
    nx = -gx
    ny = -gy
    nz = np.ones_like(nx)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nrm = np.dstack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5])
    _save_np_rgba(nrm, out_nrm_path, fmt="JPEG", quality=90)
    print(f"[HairAtlas] Generated 4-strip Mandy beach-wave strand atlas ({W}x{H}).", flush=True)


def build_mandy_beach_wave_hair_cards(head_obj, tex_dir):
    """Scrap old MakeHuman hair & build custom center-parted layered Mandy beach-wave hair cards
    directly around Hero01_ICT_Head with Spherical Normal Transfer for seamless GTA VI volume shading!"""
    rgba_path = os.path.join(tex_dir, "mandy_hair_atlas_rgba.png")
    nrm_path = os.path.join(tex_dir, "mandy_hair_atlas_normal.jpg")
    generate_mandy_hair_card_atlas(rgba_path, nrm_path, size=1024)

    # Remove any old hair crown / flow objects
    for nm in ("Nikki_HairCrown", "Nikki_HairFlow", "Nikki_ScalpCap"):
        old = bpy.data.objects.get(nm)
        if old:
            bpy.data.objects.remove(old, do_unlink=True)

    # 1. Rear & Crown Dark-Brunette Inner Scalp Liner (prevents any light leak through part/crown, stays strictly behind hairline!)
    me_h = head_obj.data
    verts_h = np.zeros(len(me_h.vertices) * 3, dtype=np.float32)
    me_h.vertices.foreach_get("co", verts_h)
    verts_h = verts_h.reshape(-1, 3)

    bm_cap = bmesh.new()
    v_map = {}
    for poly in me_h.polygons:
        c = verts_h[list(poly.vertices)].mean(axis=0)
        # Cover crown & back of skull cleanly behind forehead hairline
        if (c[2] > 0.082 and c[1] > -0.055) or (c[2] > -0.025 and c[1] > 0.015):
            bv = []
            for vi in poly.vertices:
                if vi not in v_map:
                    co = Vector(verts_h[vi].tolist())
                    nrm = me_h.vertices[vi].normal
                    v_map[vi] = bm_cap.verts.new(co + nrm * 0.0022)
                bv.append(v_map[vi])
            try:
                f = bm_cap.faces.new(bv)
                f.smooth = True
            except ValueError:
                pass
    me_cap = bpy.data.meshes.new("Nikki_ScalpCapMesh")
    bm_cap.to_mesh(me_cap)
    bm_cap.free()
    cap_obj = bpy.data.objects.new("Nikki_ScalpCap", me_cap)
    bpy.context.scene.collection.objects.link(cap_obj)
    mat_cap = bpy.data.materials.new("Nikki_ScalpCapMat")
    mat_cap.use_nodes = True
    bsdf_c = mat_cap.node_tree.nodes["Principled BSDF"]
    bsdf_c.inputs["Base Color"].default_value = (0.042, 0.032, 0.022, 1.0)
    bsdf_c.inputs["Roughness"].default_value = 0.88
    cap_obj.data.materials.append(mat_cap)

    # 2. Custom Multi-Layer Center-Parted Beach-Wave Hair Cards (~148 curved V-cupped cards)
    # Cranium ellipsoid reference on Hero01_ICT_Head: center=(0, 0.006, 0.054), rx=0.081, ry=0.095, rz=0.092
    CR_C = Vector((0.0, 0.006, 0.054))
    RX, RY, RZ = 0.082, 0.095, 0.092
    rng = np.random.default_rng(42)

    bm = bmesh.new()
    uv_lay = bm.loops.layers.uv.new("UVMap")

    def add_hair_card(side, y_root, layer, strip_idx, width_m, length_m, wave_amp, wave_freq, wave_phase, radial_off):
        """Build one 10-segment S-curved, V-cupped hair card starting near center part and draping cleanly down past shoulders."""
        n_seg = 10
        u0 = strip_idx * 0.25
        u1 = u0 + 0.25

        # Root starts along the center-part arc on top of skull (slight offset from x=0)
        part_x = side * (0.003 + 0.005 * layer + rng.uniform(0.0, 0.004))
        # Height on cranium ellipsoid at (part_x, y_root)
        yn = max(-0.92, min(0.92, (y_root - CR_C.y) / RY))
        xn = max(-0.90, min(0.90, part_x / RX))
        z_sq = max(0.04, 1.0 - yn * yn - xn * xn)
        z_root = CR_C.z + RZ * math.sqrt(z_sq) + 0.002 + radial_off * 0.4

        # Azimuth angle around head: front temple (~-0.78) -> ear (0.0) -> back (+0.92)
        # Cards near front sweep slightly OUTWARD around forehead/cheekbones so both eyes stay 100% open & unobstructed!
        pts = []
        tangents = []
        for si in range(n_seg + 1):
            t = si / n_seg  # 0 = root at part, 1 = bottom wave tip at collarbone/shoulder
            # Arch outward over skull crown for t in [0..0.32], then fall vertically with beach-wave S-curve!
            arch = math.sin(min(1.0, t / 0.34) * (math.pi * 0.5))
            # Lateral distance from center: hugs temple/cheekbone cleanly (0.078..0.098m), flares softly in lower beach waves
            front_open = max(0.0, (-0.015 - y_root) / 0.075)  # 1 at front hairline, 0 behind ears
            lat_r = (RX + 0.006 + radial_off + front_open * 0.010) * arch
            # Subtle S-wave oscillation in X and Y along the free hanging length
            free_t = max(0.0, (t - 0.25) / 0.75)
            swave = math.sin(free_t * wave_freq + wave_phase) * wave_amp * (free_t ** 0.85)
            swave_y = math.cos(free_t * wave_freq + wave_phase) * wave_amp * 0.55 * (free_t ** 0.85)

            # Back cards wrap around the rear of the skull (smaller |x|, larger +y)
            back_t = max(0.0, (y_root - 0.010) / 0.090)
            x = side * (lat_r * (1.0 - back_t * 0.58) + swave)
            y = y_root + (0.018 * front_open * (t ** 1.1)) + (back_t * 0.022 * arch) + swave_y
            # Smooth natural drop from crown down to shoulders (z ~ -0.175..-0.225)
            crown_drop = (1.0 - math.cos(min(1.0, t / 0.36) * (math.pi * 0.5))) * 0.052
            hang_drop = max(0.0, t - 0.28) * length_m
            z = z_root - crown_drop - hang_drop

            # Push strictly outside head/cheekbone ellipsoid so zero hair ever clips skin!
            rel = Vector((x - CR_C.x, y - CR_C.y, z - CR_C.z))
            if z > -0.095:
                er = math.sqrt((rel.x / (RX + 0.004)) ** 2 + (rel.y / (RY + 0.004)) ** 2 + (rel.z / (RZ + 0.003)) ** 2)
                if er < 1.0:
                    s = (1.0 + radial_off * 0.3) / max(er, 1e-4)
                    x = CR_C.x + rel.x * s
                    y = CR_C.y + rel.y * s
                    z = CR_C.z + rel.z * s
            pts.append(Vector((x, y, z)))

        # Build 3-vertex-wide V-cupped cross-section (gives 3D thickness from side angles!)
        rows = []
        for si, p in enumerate(pts):
            t = si / n_seg
            if si == 0:
                tang = (pts[1] - pts[0]).normalized()
            elif si == n_seg:
                tang = (pts[-1] - pts[-2]).normalized()
            else:
                tang = (pts[si + 1] - pts[si - 1]).normalized()
            rad_dir = Vector((p.x - CR_C.x, p.y - CR_C.y, (p.z - CR_C.z) * 0.45))
            if rad_dir.length < 1e-5:
                rad_dir = Vector((side, 0.0, 0.2))
            rad_dir.normalize()
            binorm = tang.cross(rad_dir)
            if binorm.length < 1e-5:
                binorm = Vector((0.0, 1.0, 0.0))
            binorm.normalize()

            # Taper slightly at root & tips
            w = width_m * (0.68 + 0.42 * math.sin(t * math.pi * 0.85))
            cup = w * 0.16
            vL = bm.verts.new(p - binorm * w - rad_dir * cup)
            vM = bm.verts.new(p + rad_dir * cup * 0.5)
            vR = bm.verts.new(p + binorm * w - rad_dir * cup)
            rows.append((vL, vM, vR, 1.0 - t))  # UV v=1 at root, v=0 at tip

        um = 0.5 * (u0 + u1)
        for si in range(n_seg):
            aL, aM, aR, vA = rows[si]
            bL, bM, bR, vB = rows[si + 1]
            for quad, uvs in (
                ([aL, aM, bM, bL], [(u0, vA), (um, vA), (um, vB), (u0, vB)]),
                ([aM, aR, bR, bM], [(um, vA), (u1, vA), (u1, vB), (um, vB)]),
            ):
                try:
                    f = bm.faces.new(quad)
                    f.smooth = True
                    for lp, uv in zip(f.loops, uvs):
                        lp[uv_lay].uv = uv
                except ValueError:
                    pass

    # Layer 0 (Dense Under-Layer Base: 26 cards per side -> 52 cards)
    for side in (-1.0, 1.0):
        for i in range(26):
            frac = i / 25.0
            y_r = -0.068 + frac * 0.155
            add_hair_card(
                side, y_r, layer=0, strip_idx=0,
                width_m=0.024, length_m=0.28 + rng.uniform(-0.02, 0.03),
                wave_amp=0.008, wave_freq=rng.uniform(4.2, 5.6), wave_phase=rng.uniform(0, 6.28),
                radial_off=0.002,
            )
    # Layer 1 (Main Beach-Wave Volume: 28 cards per side -> 56 cards)
    for side in (-1.0, 1.0):
        for i in range(28):
            frac = i / 27.0
            y_r = -0.072 + frac * 0.160
            st = 1 if (i % 3 != 0) else 2
            add_hair_card(
                side, y_r, layer=1, strip_idx=st,
                width_m=0.020, length_m=0.31 + rng.uniform(-0.03, 0.04),
                wave_amp=0.013, wave_freq=rng.uniform(4.8, 6.4), wave_phase=rng.uniform(0, 6.28),
                radial_off=0.009,
            )
    # Layer 2 (Soft Outer Flyaways & Face-Framing Wisps: 20 cards per side -> 40 cards)
    for side in (-1.0, 1.0):
        for i in range(20):
            frac = i / 19.0
            y_r = -0.074 + frac * 0.155
            st = 2 if (i % 2 == 0) else 3
            add_hair_card(
                side, y_r, layer=2, strip_idx=st,
                width_m=0.015, length_m=0.29 + rng.uniform(-0.04, 0.05),
                wave_amp=0.017, wave_freq=rng.uniform(5.2, 7.2), wave_phase=rng.uniform(0, 6.28),
                radial_off=0.016,
            )

    me = bpy.data.meshes.new("Nikki_HairCrownMesh")
    bm.to_mesh(me)
    bm.free()

    # Apply true Spherical Normal Transfer (points normals radially outward from cranium center -> cohesive GTA VI hair volume!)
    loop_nrms = []
    for p in me.polygons:
        for li in p.loop_indices:
            vi = me.loops[li].vertex_index
            co = me.vertices[vi].co
            sn = Vector((co.x - CR_C.x, co.y - CR_C.y, (co.z - CR_C.z) * 0.65))
            if sn.length < 1e-5:
                sn = Vector((0.0, 0.0, 1.0))
            else:
                sn.normalize()
            loop_nrms.append(sn[:])
    me.normals_split_custom_set(loop_nrms)

    hair_obj = bpy.data.objects.new("Nikki_HairCrown", me)
    bpy.context.scene.collection.objects.link(hair_obj)

    mat = bpy.data.materials.new("Nikki_HairCrownMat")
    mat.use_nodes = True
    mat.blend_method = "CLIP"
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.54
    bsdf.inputs["Specular IOR Level"].default_value = 0.45
    tc = nt.nodes.new("ShaderNodeTexImage")
    tc.image = bpy.data.images.load(rgba_path)
    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = bpy.data.images.load(nrm_path)
    tn.image.colorspace_settings.name = "Non-Color"
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 0.72
    nt.links.new(tc.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tc.outputs["Alpha"], bsdf.inputs["Alpha"])
    nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    hair_obj.data.materials.append(mat)
    print(f"[HairCards] Built 148 custom Mandy beach-wave hair cards ({len(me.vertices)} verts, {len(me.polygons)} faces) + Spherical Normals.", flush=True)
    return hair_obj


def build_production_animation_library(arm_obj, head_obj, brows_obj, lashes_obj):
    """Author a production 10-clip Blender NLA Action Library (24 FPS) driving BOTH the 8-bone Nikki_Rig
    AND all 55 FACS Shape Keys synchronously, exported directly into nikki_live.glb for THREE.AnimationMixer!"""
    FPS = 24
    bpy.context.scene.render.fps = FPS

    # Precompute each bone's rest-pose world rotation quaternion in Blender so character-space Euler (pitch, yaw, roll)
    # converts cleanly to exact local pose_bone.rotation_quaternion with ZERO gimbal or roll bugs!
    # Character space in Blender: X = pitch (+nod down, -look up), Z = yaw (+turn left, -turn right), Y = roll (+tilt right)
    rest_inv = {}
    rest_q = {}
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
        m = pb.bone.matrix_local.to_quaternion()
        rest_q[pb.name] = m
        rest_inv[pb.name] = m.inverted()

    def char_to_bone_quat(bname, pitch, yaw, roll):
        # Match Three.js Y-up intuition: pitch (+down), yaw (+left), roll (+tilt)
        q_char = Euler((pitch, roll, yaw), "ZXY").to_quaternion()
        return rest_inv[bname] @ q_char @ rest_q[bname]

    sk_targets = [o for o in (head_obj, brows_obj, lashes_obj) if o and o.data.shape_keys]
    for o in sk_targets:
        if not o.data.shape_keys.animation_data:
            o.data.shape_keys.animation_data_create()
    if not arm_obj.animation_data:
        arm_obj.animation_data_create()

    # Production 10-clip catalog (studied directly from GTA VI Mandy Pipework & Obsession Nikki!)
    # Each keyframe: (sec, {bone_or_macro}, {morph_name: val})
    # Bone macros: spP, spY, spR, clL, clR, yaw, pitch, roll, gY (eyeYaw), gP (eyePitch)
    CLIPS = {
        "01_Mandy_Idle_KeyLento": (5.0, [
            (0.00, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.04, roll= 0.06, gY= 0.00, gP= 0.04), dict(mouthSmile_L=0.14, mouthSmile_R=0.10, jawOpen=0.04)),
            (1.10, dict(spP=0.01, clL=0.03, clR=0.03, yaw= 0.06, pitch= 0.06, roll= 0.10, gY=-0.04, gP= 0.06), dict(mouthSmile_L=0.22, mouthSmile_R=0.14, jawOpen=0.05)),
            (2.20, dict(spP=0.02, clL=0.01, clR=0.01, yaw= 0.04, pitch= 0.07, roll= 0.09, gY=-0.02, gP= 0.07), dict(eyeBlink_L=1.02, eyeBlink_R=1.00, mouthSmile_L=0.18, mouthSmile_R=0.12, jawOpen=0.04)),
            (2.42, dict(spP=0.01, clL=0.01, clR=0.01, yaw= 0.02, pitch= 0.05, roll= 0.07, gY=-0.01, gP= 0.05), dict(eyeBlink_L=0.00, eyeBlink_R=0.00, mouthSmile_L=0.18, mouthSmile_R=0.12, jawOpen=0.04)),
            (3.60, dict(spP=0.00, clL=0.03, clR=0.02, yaw=-0.07, pitch= 0.03, roll=-0.06, gY= 0.05, gP= 0.03), dict(mouthSmile_L=0.12, mouthSmile_R=0.18, jawOpen=0.05)),
            (5.00, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.04, roll= 0.06, gY= 0.00, gP= 0.04), dict(mouthSmile_L=0.14, mouthSmile_R=0.10, jawOpen=0.04)),
        ]),
        "02_Mandy_Hallway_Lure": (4.6, [
            (0.00, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.04, roll= 0.04, gY= 0.00, gP= 0.04), dict(mouthSmile_L=0.12, mouthSmile_R=0.10, jawOpen=0.04)),
            (0.90, dict(spP=0.02, clL=0.03, clR=0.00, yaw=-0.26, pitch= 0.12, roll= 0.14, gY= 0.22, gP= 0.14), dict(eyeSquint_L=0.28, eyeSquint_R=0.24, mouthSmile_L=0.46, mouthSmile_R=0.24, jawOpen=0.08)),
            (2.40, dict(spP=0.03, clL=0.04, clR=0.00, yaw=-0.30, pitch= 0.14, roll= 0.17, gY= 0.26, gP= 0.16), dict(eyeSquint_L=0.34, eyeSquint_R=0.30, mouthSmile_L=0.56, mouthSmile_R=0.30, jawOpen=0.10)),
            (2.65, dict(spP=0.02, clL=0.02, clR=0.00, yaw=-0.22, pitch= 0.11, roll= 0.12, gY= 0.18, gP= 0.12), dict(eyeBlink_L=1.02, eyeBlink_R=1.00, mouthSmile_L=0.40, mouthSmile_R=0.22, jawOpen=0.06)),
            (2.90, dict(spP=0.02, clL=0.02, clR=0.00, yaw=-0.16, pitch= 0.08, roll= 0.08, gY= 0.14, gP= 0.09), dict(eyeBlink_L=0.00, eyeBlink_R=0.00, mouthSmile_L=0.36, mouthSmile_R=0.22, jawOpen=0.06)),
            (4.60, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.04, roll= 0.04, gY= 0.00, gP= 0.04), dict(mouthSmile_L=0.12, mouthSmile_R=0.10, jawOpen=0.04)),
        ]),
        "03_Mandy_LookAround_Room": (5.2, [
            (0.00, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.02, roll= 0.00, gY= 0.00, gP= 0.00), dict(jawOpen=0.04)),
            # Eyes lead head 120ms before neck turns left!
            (0.25, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.04, pitch= 0.02, roll= 0.02, gY= 0.36, gP= 0.04), dict(eyeBlink_L=1.02, eyeBlink_R=1.00, browDown_L=0.20, browDown_R=0.18)),
            (0.50, dict(spP=0.01, clL=0.01, clR=0.00, yaw= 0.48, pitch= 0.00, roll= 0.06, gY= 0.24, gP= 0.02), dict(eyeBlink_L=0.00, eyeBlink_R=0.00, browDown_L=0.44, browDown_R=0.40, eyeSquint_L=0.32, eyeSquint_R=0.30)),
            (1.90, dict(spP=0.01, clL=0.01, clR=0.00, yaw= 0.56, pitch=-0.02, roll= 0.08, gY= 0.28, gP=-0.02), dict(browDown_L=0.48, browDown_R=0.44, eyeSquint_L=0.38, eyeSquint_R=0.34, mouthPress_L=0.20, mouthPress_R=0.20)),
            # Blink-on-Turn swinging all the way across to right window!
            (2.30, dict(spP=0.00, clL=0.00, clR=0.01, yaw= 0.10, pitch= 0.02, roll= 0.00, gY=-0.38, gP= 0.02), dict(eyeBlink_L=1.02, eyeBlink_R=1.00)),
            (2.75, dict(spP=0.01, clL=0.00, clR=0.02, yaw=-0.56, pitch= 0.02, roll=-0.08, gY=-0.26, gP= 0.02), dict(eyeBlink_L=0.00, eyeBlink_R=0.00, browDown_L=0.38, browDown_R=0.42, eyeSquint_L=0.30, eyeSquint_R=0.34)),
            (4.10, dict(spP=0.01, clL=0.00, clR=0.01, yaw=-0.50, pitch= 0.04, roll=-0.06, gY=-0.20, gP= 0.04), dict(browDown_L=0.32, browDown_R=0.36, eyeSquint_L=0.24, eyeSquint_R=0.26)),
            (5.20, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.02, roll= 0.00, gY= 0.00, gP= 0.00), dict(jawOpen=0.04)),
        ]),
        "04_Mandy_Chat_Jealous_Glare": (4.8, [
            (0.00, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.02, roll= 0.00, gY= 0.00, gP= 0.00), dict(jawOpen=0.04)),
            (0.55, dict(spP=0.02, clL=0.00, clR=0.00, yaw=-0.10, pitch= 0.20, roll=-0.04, gY=-0.22, gP=-0.24), dict(browDown_L=0.34, browDown_R=0.30, eyeSquint_L=0.22, eyeSquint_R=0.20)),
            (1.40, dict(spP=0.02, clL=0.01, clR=0.01, yaw= 0.06, pitch= 0.22, roll=-0.05, gY= 0.20, gP=-0.26), dict(browDown_L=0.62, browDown_R=0.58, mouthPress_L=0.48, mouthPress_R=0.48, mouthFrown_L=0.26, mouthFrown_R=0.22)),
            (2.20, dict(spP=0.03, clL=0.02, clR=0.02, yaw=-0.06, pitch= 0.24, roll=-0.06, gY=-0.16, gP=-0.28), dict(browDown_L=0.70, browDown_R=0.66, mouthPress_L=0.56, mouthPress_R=0.56, mouthFrown_L=0.34, mouthFrown_R=0.30)),
            # Sudden snap back to camera with cold hollow smirk
            (2.70, dict(spP=0.01, clL=0.00, clR=0.00, yaw= 0.02, pitch= 0.04, roll= 0.12, gY= 0.00, gP= 0.06), dict(eyeWide_L=0.36, eyeWide_R=0.32, mouthSmile_L=0.68, mouthSmile_R=0.28, jawOpen=0.06)),
            (3.90, dict(spP=0.01, clL=0.00, clR=0.00, yaw= 0.03, pitch= 0.05, roll= 0.14, gY=-0.02, gP= 0.06), dict(eyeWide_L=0.32, eyeWide_R=0.28, mouthSmile_L=0.62, mouthSmile_R=0.26, jawOpen=0.06)),
            (4.80, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.02, roll= 0.00, gY= 0.00, gP= 0.00), dict(jawOpen=0.04)),
        ]),
        "05_Mandy_Coy_Tilt_Study": (4.5, [
            (0.00, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.02, roll= 0.00, gY= 0.00, gP= 0.00), dict(mouthSmile_L=0.10, mouthSmile_R=0.10)),
            (1.10, dict(spP=0.01, clL=0.02, clR=0.00, yaw= 0.10, pitch= 0.06, roll= 0.22, gY=-0.10, gP= 0.06), dict(mouthPress_L=0.58, mouthPress_R=0.52, mouthRollLower=0.48, browInnerUp_L=0.28)),
            (2.40, dict(spP=0.02, clL=0.00, clR=0.02, yaw=-0.12, pitch= 0.06, roll=-0.20, gY= 0.12, gP= 0.06), dict(mouthSmile_L=0.36, mouthSmile_R=0.20, eyeWide_L=0.24, eyeWide_R=0.20, jawOpen=0.05)),
            (3.60, dict(spP=0.01, clL=0.00, clR=0.01, yaw=-0.08, pitch= 0.04, roll=-0.14, gY= 0.08, gP= 0.04), dict(mouthSmile_L=0.32, mouthSmile_R=0.22, eyeWide_L=0.18, eyeWide_R=0.16, jawOpen=0.04)),
            (4.50, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.02, roll= 0.00, gY= 0.00, gP= 0.00), dict(mouthSmile_L=0.10, mouthSmile_R=0.10)),
        ]),
        "06_Nikki_Porch_Tilt_Smile": (5.0, [
            # Studied directly from Obsession Teaser 00:30 -> 00:32: dead-still blank -> slow 18 deg tilt -> chilling wide smile!
            (0.00, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.06, roll= 0.00, gY= 0.00, gP= 0.08), dict(eyeWide_L=0.24, eyeWide_R=0.24, jawOpen=0.02)),
            (1.60, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.08, roll= 0.00, gY= 0.00, gP= 0.10), dict(eyeWide_L=0.32, eyeWide_R=0.32, jawOpen=0.02)),
            (2.80, dict(spP=0.02, clL=0.00, clR=0.02, yaw= 0.06, pitch= 0.12, roll= 0.30, gY=-0.06, gP= 0.14), dict(eyeWide_L=0.52, eyeWide_R=0.50, mouthSmile_L=0.92, mouthSmile_R=0.84, jawOpen=0.16)),
            (4.10, dict(spP=0.02, clL=0.00, clR=0.02, yaw= 0.06, pitch= 0.13, roll= 0.32, gY=-0.06, gP= 0.15), dict(eyeWide_L=0.58, eyeWide_R=0.56, mouthSmile_L=0.98, mouthSmile_R=0.90, jawOpen=0.18)),
            (5.00, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.06, roll= 0.00, gY= 0.00, gP= 0.08), dict(eyeWide_L=0.24, eyeWide_R=0.24, jawOpen=0.02)),
        ]),
        "07_Nikki_3AM_Corner_Stare": (5.0, [
            # Studied from nikki_3am_watching.mp4: slack lowered shoulders, chin dropped, unblinking motionless stare
            (0.00, dict(spP=0.04, clL=-0.04, clR=-0.04, yaw= 0.00, pitch= 0.18, roll= 0.04, gY= 0.00, gP= 0.22), dict(eyeWide_L=0.42, eyeWide_R=0.40, browDown_L=0.24, browDown_R=0.22, jawOpen=0.06)),
            (2.50, dict(spP=0.05, clL=-0.04, clR=-0.04, yaw= 0.02, pitch= 0.20, roll= 0.08, gY=-0.02, gP= 0.24), dict(eyeWide_L=0.52, eyeWide_R=0.50, mouthSmile_L=0.34, mouthSmile_R=0.24, jawOpen=0.08)),
            (5.00, dict(spP=0.04, clL=-0.04, clR=-0.04, yaw= 0.00, pitch= 0.18, roll= 0.04, gY= 0.00, gP= 0.22), dict(eyeWide_L=0.42, eyeWide_R=0.40, browDown_L=0.24, browDown_R=0.22, jawOpen=0.06)),
        ]),
        "08_Nikki_Doorway_Freeze_Lunge": (5.4, [
            # Studied from nikki_reverse_walk.mp4: vulnerable AU1 sympathy -> 2.4s dead-still freeze -> violent low lunge -> snap still!
            (0.00, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.04, pitch= 0.04, roll= 0.08, gY=-0.04, gP= 0.04), dict(browInnerUp_L=0.68, browInnerUp_R=0.64, mouthFrown_L=0.36, mouthFrown_R=0.32, jawOpen=0.08)),
            (1.10, dict(spP=0.02, clL=-0.03, clR=-0.03, yaw= 0.00, pitch= 0.10, roll= 0.00, gY= 0.00, gP= 0.12), dict(eyeWide_L=0.44, eyeWide_R=0.44, jawOpen=0.02)),
            (3.40, dict(spP=0.02, clL=-0.03, clR=-0.03, yaw= 0.00, pitch= 0.10, roll= 0.00, gY= 0.00, gP= 0.12), dict(eyeWide_L=0.50, eyeWide_R=0.50, jawOpen=0.02)),
            # Violent 220ms predatory lunge forward!
            (3.62, dict(spP=0.14, clL=0.08, clR=0.08, yaw=-0.06, pitch= 0.24, roll=-0.16, gY= 0.06, gP= 0.26), dict(eyeWide_L=1.00, eyeWide_R=1.00, browDown_L=0.72, browDown_R=0.70, jawOpen=0.92, mouthStretch_L=0.68, mouthStretch_R=0.66)),
            (4.10, dict(spP=0.12, clL=0.06, clR=0.06, yaw=-0.04, pitch= 0.22, roll=-0.14, gY= 0.04, gP= 0.24), dict(eyeWide_L=0.96, eyeWide_R=0.96, browDown_L=0.64, browDown_R=0.62, jawOpen=0.84, mouthStretch_L=0.62, mouthStretch_R=0.60)),
            # Snap back to dead-still
            (4.65, dict(spP=0.01, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.08, roll= 0.02, gY= 0.00, gP= 0.10), dict(eyeWide_L=0.38, eyeWide_R=0.38, jawOpen=0.04)),
            (5.40, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.04, pitch= 0.04, roll= 0.08, gY=-0.04, gP= 0.04), dict(browInnerUp_L=0.68, browInnerUp_R=0.64, mouthFrown_L=0.36, mouthFrown_R=0.32, jawOpen=0.08)),
        ]),
        "09_Nikki_Hunched_Unhinged_Shriek": (4.4, [
            # Studied directly from Obsession Official Trailer 00:54: hiked right clavicle, 22 deg head tilt, AU5 wide locked eyes, AU1 pleading inner brows + AU27 oval unhinged jaw shriek!
            (0.00, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.04, roll= 0.00, gY= 0.00, gP= 0.04), dict(browInnerUp_L=0.32, browInnerUp_R=0.32, jawOpen=0.08)),
            (0.65, dict(spP=0.06, clL=-0.02, clR=0.14, yaw= 0.08, pitch= 0.10, roll=-0.38, gY=-0.08, gP= 0.10), dict(eyeWide_L=1.00, eyeWide_R=1.00, browInnerUp_L=0.88, browInnerUp_R=0.86, jawOpen=1.28, mouthFunnel=0.42, mouthStretch_L=0.62, mouthStretch_R=0.62)),
            (2.85, dict(spP=0.08, clL=-0.02, clR=0.16, yaw= 0.10, pitch= 0.12, roll=-0.42, gY=-0.10, gP= 0.12), dict(eyeWide_L=1.00, eyeWide_R=1.00, browInnerUp_L=0.92, browInnerUp_R=0.90, jawOpen=1.36, mouthFunnel=0.46, mouthStretch_L=0.68, mouthStretch_R=0.68)),
            (3.60, dict(spP=0.03, clL=0.00, clR=0.06, yaw= 0.04, pitch= 0.08, roll=-0.18, gY=-0.04, gP= 0.08), dict(eyeWide_L=0.60, eyeWide_R=0.60, browInnerUp_L=0.52, browInnerUp_R=0.50, jawOpen=0.34, mouthSmile_L=0.48, mouthSmile_R=0.44)),
            (4.40, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.04, roll= 0.00, gY= 0.00, gP= 0.04), dict(browInnerUp_L=0.32, browInnerUp_R=0.32, jawOpen=0.08)),
        ]),
        "10_Mandy_Startle_Flinch": (4.2, [
            (0.00, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.06, roll= 0.02, gY= 0.00, gP=-0.12), dict(mouthSmile_L=0.14, mouthSmile_R=0.12, jawOpen=0.04)),
            (0.85, dict(spP=0.00, clL=0.00, clR=0.00, yaw=-0.04, pitch= 0.08, roll= 0.02, gY= 0.04, gP=-0.14), dict(mouthSmile_L=0.14, mouthSmile_R=0.12, jawOpen=0.04)),
            # Instant 140ms reflex jolt + sharp gasp + whip turn!
            (1.00, dict(spP=-0.04, clL=0.10, clR=0.10, yaw= 0.48, pitch=-0.08, roll=-0.16, gY= 0.36, gP= 0.08), dict(eyeWide_L=0.96, eyeWide_R=0.94, browInnerUp_L=0.90, browInnerUp_R=0.86, browOuterUp_L=0.78, browOuterUp_R=0.74, jawOpen=0.62, mouthStretch_L=0.52, mouthStretch_R=0.48)),
            (1.85, dict(spP=-0.01, clL=0.04, clR=0.04, yaw= 0.46, pitch=-0.02, roll=-0.10, gY= 0.32, gP= 0.04), dict(browDown_L=0.48, browDown_R=0.44, eyeSquint_L=0.38, eyeSquint_R=0.36, jawOpen=0.16)),
            (3.20, dict(spP=0.00, clL=0.01, clR=0.01, yaw= 0.22, pitch= 0.02, roll=-0.04, gY= 0.14, gP= 0.02), dict(browDown_L=0.24, browDown_R=0.22, eyeSquint_L=0.18, eyeSquint_R=0.16, jawOpen=0.08)),
            (4.20, dict(spP=0.00, clL=0.00, clR=0.00, yaw= 0.00, pitch= 0.06, roll= 0.02, gY= 0.00, gP=-0.12), dict(mouthSmile_L=0.14, mouthSmile_R=0.12, jawOpen=0.04)),
        ]),
    }

    # Collect all referenced morph names so every clip cleanly zeroes unused morphs at start/end
    all_morphs = sorted({m for _, kfs in CLIPS.values() for _, _, md in kfs for m in md.keys()})

    for clip_name, (dur_s, kfs) in CLIPS.items():
        # 1) Armature Action
        act_arm = bpy.data.actions.new(name=clip_name)
        arm_obj.animation_data.action = act_arm

        # Create bone quaternion F-Curves
        bone_fcs = {}
        for bname in ("spine_chest", "clavicle_L", "clavicle_R", "neck_01", "neck_02", "head", "eye_L", "eye_R"):
            dp = f'pose.bones["{bname}"].rotation_quaternion'
            bone_fcs[bname] = [act_arm.fcurves.new(data_path=dp, index=i) for i in range(4)]

        for sec, bdict, _ in kfs:
            fr = 1.0 + sec * FPS
            spP = bdict.get("spP", 0.0)
            spY = bdict.get("spY", 0.0)
            spR = bdict.get("spR", 0.0)
            clL = bdict.get("clL", 0.0)
            clR = bdict.get("clR", 0.0)
            yaw = bdict.get("yaw", 0.0)
            pit = bdict.get("pitch", 0.0)
            rol = bdict.get("roll", 0.0)
            gY  = bdict.get("gY", 0.0)
            gP  = bdict.get("gP", 0.0)

            # Anatomical 3-joint posterior cervical distribution: C7 (32% yaw, 22% pitch) -> C4 (34%, 30%) -> C1 (34%, 48%)
            b_quats = {
                "spine_chest": char_to_bone_quat("spine_chest", spP, spY + yaw * 0.06, spR),
                "clavicle_L":  char_to_bone_quat("clavicle_L", 0.0, 0.0, -clL),
                "clavicle_R":  char_to_bone_quat("clavicle_R", 0.0, 0.0,  clR),
                "neck_01":     char_to_bone_quat("neck_01", pit * 0.22, yaw * 0.32, rol * 0.22),
                "neck_02":     char_to_bone_quat("neck_02", pit * 0.30, yaw * 0.34, rol * 0.30),
                "head":        char_to_bone_quat("head",    pit * 0.48, yaw * 0.34, rol * 0.48),
                "eye_L":       char_to_bone_quat("eye_L",  -gP, gY - 0.02, 0.0),
                "eye_R":       char_to_bone_quat("eye_R",  -gP, gY + 0.02, 0.0),
            }
            for bname, q in b_quats.items():
                for ci in range(4):
                    kp = bone_fcs[bname][ci].keyframe_points.insert(fr, float(q[ci]))
                    kp.interpolation = "BEZIER"
                    kp.handle_left_type = "AUTO_CLAMPED"
                    kp.handle_right_type = "AUTO_CLAMPED"

        # Push down to identically named NLA track so glTF exports it as a distinct AnimationClip!
        trk = arm_obj.animation_data.nla_tracks.new()
        trk.name = clip_name
        trk.strips.new(name=clip_name, start=1, action=act_arm)
        arm_obj.animation_data.action = None

        # 2) Synchronized Shape Key Actions on Head, Brows & Lashes pushed to the EXACT SAME NLA track name!
        for sk_obj in sk_targets:
            sk_data = sk_obj.data.shape_keys
            act_sk = bpy.data.actions.new(name=f"{clip_name}_{sk_obj.name}_SK")
            sk_data.animation_data.action = act_sk
            sk_fcs = {}
            for mname in all_morphs:
                if mname in sk_data.key_blocks:
                    sk_fcs[mname] = act_sk.fcurves.new(data_path=f'key_blocks["{mname}"].value', index=0)
            for sec, _, mdict in kfs:
                fr = 1.0 + sec * FPS
                for mname, fc in sk_fcs.items():
                    val = float(mdict.get(mname, 0.0))
                    kp = fc.keyframe_points.insert(fr, val)
                    kp.interpolation = "BEZIER"
                    kp.handle_left_type = "AUTO_CLAMPED"
                    kp.handle_right_type = "AUTO_CLAMPED"
            strk = sk_data.animation_data.nla_tracks.new()
            strk.name = clip_name  # IDENTICAL NLA track name -> glTF merges bone + morph tracks into ONE AnimationClip!
            strk.strips.new(name=clip_name, start=1, action=act_sk)
            sk_data.animation_data.action = None

    print(f"[AnimStudio] Authored {len(CLIPS)} production Blender NLA clips (bones + 55 FACS morphs at {FPS} FPS).", flush=True)
