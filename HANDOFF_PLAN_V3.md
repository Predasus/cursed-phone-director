# Handoff Plan v3.0 — Cursed Phone Director (Photoreal Nikki Pivot + Horror VFX Suite)

**Last Updated:** 2026-12-27  
**Repository:** `https://github.com/Predasus/cursed-phone-director`  
**New Working Copy (takeover home):** `C:\Users\chris\Desktop\GTAVI Phone Replacer\`  
**Live Website:** `https://predasus.github.io/cursed-phone-director/` (GitHub Pages serving `/docs` on `main`)  
**Desktop Mirror (Standing Rule):** `C:\Users\chris\Desktop\GTAVIPhoneTracker\` (always sync final script, tools, README, and clean `clips/` + `clips/.depth/` here upon completion)

---

## 0. TAKEOVER STATUS — Live-FX v3.0 SHIPPED (supersedes Phases A–D below)

The session was cut off right after the user directive **"no render. live and filters only"**. The takeover completed the
remaining plan as a pure live-FX release (no new clip renders):

| Phase | Final status |
| :--- | :--- |
| **A — Photoreal Cycles Nikki rig** | **PARKED** (not deleted). `scripts/build_nikki_cycles_rig.py` produced `assets/nikki_calibrated.blend` and a 4-panel QA sheet (`docs/qa/nikki_lookdev_qa_v1_helmet_bob.png`): eyes/skin read well, but the procedural hair groom still behaves like a helmet bob with a bare crown part — it needs a proper hair-groom pass before it could pass the QA gate. Kept for a future render phase. |
| **B — Render 10 Cycles clips** | **CANCELLED** per "no render. live and filters only". The bundled 10-clip pack + `.depth/*_geo.mp4` sidecars remain as the live media. |
| **C — Live Horror FX Suite** | **DONE + expanded.** See the v3.0 changelog below. |
| **D — QA, retrain, docs, GitHub, Desktop** | **DONE.** 7/7 unit tests, 19/19 live headless-Chrome checks (`docs/qa/qa_live_report.json`), v3.0 ML retrain (94.6% / R² 0.9457), docs + README updated, committed & pushed, Desktop mirror synced. |

### v3.0 Live-FX changelog (what actually shipped)

1. **Dehancer Film Pipeline (Pass 5 master):** true low-frequency gate weave (0.4–1.2 px + sprocket knock),
   silver-halide **shadow-weighted** organic grain (strong in the toe, clean mids), highlight-keyed 35mm red-orange
   halation re-keyed to `smoothstep(0.62, 0.96, lum)`.
2. **DaVinci Shadow Concealment + 6 grounded practical lighting rigs (Pass 2b):** `bedroom_345am`,
   `nightstand_tungsten`, `hallway_door_crack` (vertical warm slit), `phone_screen_glow` (chat-reactive OLED underlight),
   `dying_ballast` (stochastic voltage dips — Sapphire S_Flicker style, never strobe), `porch_ir_0317` (IR night-vision
   monochrome + eye specular glint). New practical light shaping (distance pool × N·L × key tint × flicker), selective
   **skin-tone preservation** + velvet **shadow crush**, and 8 re-grounded film-stock LUTs (`moonlight_steel`,
   `tungsten_warm` replace the old neon tints).
3. **True Analog YIQ/VHS Tracking:** Pass 2a replaced the RGB rainbow channel-split with a luma-sharp / chroma-delayed
   YIQ bleed; Act III–V master adds chroma delay + luma ring, a bottom-edge 3% **head-switching noise bar** and a rare
   drifting **tape roll band**.
4. **Horror Editorial Cadence:** Act IV–V peaks get one **2-frame subliminal flash insert** (Deck B high-contrast dark
   frame, ~83 ms @ 24 fps) and a **12 / 8 fps shutter-drag** step-hold window with time-echo ghosting. Uncanny clips
   (any filename containing `uncanny`) are auto-tagged and **strictly gated to Act IV–V** (and favored there).
5. **Live FX Rack in `/control`:** 16 live sliders + LUT / rig / blend / shutter overrides + manual 2-frame flash pulse
   + mute/enable auto inserts + clear-all; backed by `GET/POST /api/fx` (server-clamped, 600 ms overlay poll).
6. **Retrained v3.0 MLP:** policy classifier 12→28→18→4 and regressor 12→28→18→**16** (adds `weave_strength`,
   `vhs_tracking`, `shadow_crush`, `skin_preserve`): **94.60%** validation accuracy, **R² = 0.9457** across 16 outputs;
   fresh weights embedded in `cursed_phone_director.py` (`EMBEDDED_ML_MODEL`, v3.0.0).
7. **QA & Docs:** `tests/test_director.py` expanded to 7 suites (500/500 unique, uncanny gate, climax cadence,
   `/api/fx` contract, 206 streaming); `scripts/qa_live_chrome.mjs` zero-dep CDP harness (19/19 checks, 0 console errors)
   with screenshots + rig/LUT lookbooks in `docs/qa/`; refreshed `docs/preview_blend.png` (Act II natural `phone_screen_glow` capture);
   README + `docs/index.html` v3.0 (with a Visual QA gallery linking the lookbooks, live captures and QA report).
   **Final post-polish verification:** 7/7 unit tests, 19/19 live Chrome checks, 0 console errors (server v3.0.0, Chrome 159).

> **Still open (optional future work):** proper hair-groom rebuild for the parked Nikki Cycles rig → 4-panel QA gate →
> render the 10 photoreal clips if the user ever wants rendered clips again. Nothing else from the original plan remains.

---

## 1. Critical User Feedback & Creative Pivot (READ FIRST)

The v2.0 EEVEE Next Mandy clips (`clips/01..10.mp4`) were **REJECTED** for clear, verifiable visual reasons confirmed in `clips_v2_audit.png`:
1. **Scrap `mandy_realtime.glb` completely.** Its proportions look stretched/amateurish ("poor modeling that got stuck"): massive floating coral bust with white specular dashes, stiff straw-broom blonde hair cards, visible under-eye UV seam across the cheeks, and unnatural skull proportions.
2. **ZERO 3D hands in frame.** The hand animations were rated **1/10 awful**. Remove all waving, shushing, and glass-tapping 3D hands permanently. Rely 100% on tight portrait / head-and-shoulders / doorway / bedroom-corner framing.
3. **New Character Direction — Inde Navarrette ("Nikki" in Curry Barker's *Obsession*, 2026):**
   - **Default State (~80–85% of clips): 100% realistic, relatable, naturally expressive human woman.** Soft natural facial proportions, expressive dark brown eyes, long natural dark-brunette hair falling naturally past the shoulders, warm realistic skin with Cycles pores & SSS, grounded casual dark bedroom/home wardrobe.
   - **Natural Psychological Creepiness (Acts I–III):** Drawn directly from Inde Navarrette's performance & Curry Barker's cinematography:
     - **Lingering frames & discomfort:** Letting eye contact hold 2–4 seconds *longer* than social comfort.
     - **The "Two-Faced Pivot":** A soft, genuine warm smile (crinkling eyes) that lingers slightly too long, then drops smoothly in a single breath into calm, hollow, dead-eyed neutrality.
     - **Naturalistic dim practical lighting:** Real suburban bedroom at 3:45 AM, warm nightstand tungsten, cool window moonlight, doorway light shaft, smartphone screen glow — *never* cartoonish neon teal/orange voids.
   - **Lightly Cursed / Uncanny Mode (RARE — Peak Act IV / Act V clips ONLY, ~15–20%):**
     - Modeled directly on **Curry Barker & key makeup artist Kate Oja's practical "Uncanny Valley Makeup"** from *Obsession*'s viral 3:45 AM bedroom-corner scene (inspired by Emilia Barth / viral TikTok uncanny-valley contour illusions — **NO cartoon monster stretches, NO broken geometry, NO prosthetics**):
       - **Shader-driven `UncannyMakeupFactor` (`0.0` normal -> `0.75–0.85` peak uncanny):**
         1. Slightly mutes natural cheek blush/warmth toward a subtly flatter matte canvas.
         2. Deepens hollow vertical cheek contour shadows & circular grey-brown under-eye orbital socket shadows.
         3. Adds crisp pale specular/highlight lifts on the cheekbone plane, nose bridge/tip, and inner eye corners (tear ducts).
         4. Gently mutes outer lip border warmth for a faintly fixed/still mouth silhouette.
       - **Subtle Uncanny Micro-Acting Only:** Non-Duchenne hollow smile (`mouthSmile: 0.25–0.35` paired with `cheekSquint: 0.0` and `eyeWide: 0.14–0.20` — mouth smiles while eyes stay dead and slightly wide), zero blinking for the entire shot, rigid stillness (zero organic head sway) while the camera slowly creeps inward.

---

## 2. Verified Local Hardware & Photorealistic Assets (Zero Guesswork)

Every path and device below was directly verified via Blender CLI audit on this machine:

| Resource | Verified Path / Spec |
| :--- | :--- |
| **Blender 4.5.18 Portable** | `C:\Users\chris\.gemini\antigravity\scratch\blender45\blender-4.5.18-windows-x64\blender.exe` |
| **Cycles OptiX GPUs** | **Dual RTX OptiX enabled:** `NVIDIA GeForce RTX 5070 Ti` (OPTIX + CUDA) + `NVIDIA GeForce RTX 4070 Ti SUPER` (OPTIX). Fast enough to render **Cycles 480×854 at 64–96 samples + OIDN (`prefilter='ACCURATE'`, Albedo+Normal passes)** in ~0.5–1.0s/frame! |
| **Primary Photoreal Rig (`Hero01`)** | `C:\Users\chris\.gemini\antigravity\scratch\gta6-phone-tracker\assets_3d\hero_01\hero01_calibrated.blend` |
| **Head Mesh & Shape Keys** | `Hero01_ICT_Head` (USC ICT-FaceKit scanned human topology, 26,719 verts, **57 FACS/ARKit shape keys**: `browDown_L/R`, `browInnerUp_L/R`, `browOuterUp_L/R`, `cheekPuff_L/R`, `cheekSquint_L/R`, `eyeBlink_L/R`, `eyeLookDown/In/Out/Up_L/R`, `eyeSquint_L/R`, `eyeWide_L/R`, `jawForward/Left/Open/Right`, `mouthSmile_L/R`, `mouthFrown_L/R`, `mouthPucker`, `mouthFunnel`, etc.) |
| **4K LightStage EXR Maps** | `C:\Users\chris\.gemini\antigravity\scratch\gta6-phone-tracker\assets_3d\hero_01\baked_lightstage\` (`hero01_face_albedo_4k.exr`, `hero01_face_disp_macro_4k.exr`, `hero01_face_disp_micro_4k.exr`, `hero01_face_spec_4k.exr`, `hero01_iris_color_2k.exr`, `hero01_iris_bump_2k.exr`, `hero01_sclera_color_2k.exr`, `hero01_sclera_bump_2k.exr`) |
| **3D Curves Grooms on Hero01** | `Hero01_Brows` (`CURVES`), `Hero01_Lashes` (`CURVES`), `Hero01_VellusFuzz` (`CURVES`), `Hero01_RibbedTop` (`MESH`) |
| **Long Dark Hair Reference Blend** | `C:\Users\chris\.gemini\antigravity\scratch\gta6-phone-tracker\assets_3d\style_sheets\04_sora_webcam_calibrated.blend` (`Hair_04_sora_webcam` + `Hair_04_sora_webcam_Scalp` — long dark shoulder-length Curves groom; inspect & adapt/rebuild directly on `Hero01_ICT_Head` to replace Hero01's ponytail & fix Hero01's minor forehead hairline gap!) |
| **Hero01 Reference Build Script** | `C:\Users\chris\.gemini\antigravity\scratch\gta6-phone-tracker\build_hero_01.py` (contains exact skin shader node layout `Hero01_Face_LightStage_Skin` with `RANDOM_WALK_SKIN`, lip zone masks, AO, and `ShaderNodeDisplacement`) |
| **Python 3.11 Environment** | `python` has `numpy`, `cv2`, `onnxruntime`, `scipy`, `sklearn`, `PIL`; `ffmpeg` is on `PATH`. **Runtime constraint:** `cursed_phone_director.py` itself MUST stay 100% Python 3.11 stdlib (zero pip deps) so it loads live in OBS Studio without restart. |

---

## 3. Current Repo & System State

- **GitHub (`Predasus/cursed-phone-director`)** currently has `v1.0.0` pushed (`9ea85d0`).
- **Local uncommitted working tree** contains our v2.0 upgrades:
  - `cursed_phone_director.py`: Already upgraded to **5-Pass WebGL2** with **two verified architectural fixes** applied:
    - Separated unlit `FS_BLEND` (`F.echo0/1`, `<= 0.94` energy-conserving) from `FS_RELIGHT` (`F.lit`) — **eliminates positive feedback blowout**.
    - Added `FS_COPY_RAW` -> `F.prevRaw` so `FS_FLOW` compares raw `T.deckA` vs raw `T.prevRaw` in identical video UV space with `smoothstep(0.018, 0.095, abs(it))` — **eliminates static-face optical-flow color smudging**.
    - All 5 unit tests in `tests/test_director.py` pass (`Ran 5 tests in 3.179s - OK`).
  - `fringe_relight_lab.py`: Working RGB Normal+Depth sidecar generator (`clips/.depth/*_geo.mp4`) using optional Depth Anything V2/MiDaS ONNX or built-in Fringe CV Geometry Estimator (bilateral depth + sharpness + Farneback parallax + Scharr normals + Kalman stabilization).
  - `train_director_ml.py` + `director_model.json`: 12D MLP Classifier (`94.00%` val acc) + 12D MLP Regressor (`R² = 0.9402`) embedded into `cursed_phone_director.py`.
  - `docs/index.html` + `README.md`: Updated for v2.0 (will need updating to reflect v3.0 Photoreal Cycles Nikki + Horror Edit FX Suite + fresh verified `docs/preview_blend.png`).
- **Port `17865`:** Clean and free (background preview daemon `task-4050` was killed). Never touch Piper TTS (`5000`) or OBS WebSocket (`4455`).

---

## 4. Step-by-Step v3.0 Execution Plan

### Phase A — Build & Visually Verify Photoreal Nikki Rig (`scripts/build_nikki_cycles_rig.py` -> `nikki_calibrated.blend`)
1. Open `hero01_calibrated.blend` in Blender 4.5.18 (`--background`).
2. **Fix Hair Silhouette & Hairline (Crucial):**
   - Remove the ponytail `Hero01_Hair`.
   - Create a lush, natural **long dark-brunette shoulder-length Blender Hair Curves groom** (`Nikki_Hair`) fitted flush to `Hero01_ICT_Head`'s skull with natural center/slight-off-center part, soft wispy baby hairs/flyaways at the forehead hairline (zero grey scalp gap!), loose face-framing locks grazing the cheeks/jaw, and natural strand clumping/melanin variation (`Principled Hair BSDF`, `Melanin = 0.86`, `Melanin Redness = 0.18`, `Roughness = 0.34`, `Radial Roughness = 0.42`, `Coat = 0.15`).
3. **Tune Expressive Eyes, Brows, Skin & Wardrobe toward Inde Navarrette (Nikki):**
   - **Eyes:** Warm deep espresso-brown iris tint on `hero01_iris_color_2k.exr` (`Hue/Sat/Value` tuned dark rich brown with visible radial fiber detail, subtle dark limbal ring, crisp corneal reflection, zero black shadow from cornea via `Is Shadow Ray` transparency, soft upper-lid sclera occlusion band).
   - **Brows & Lashes:** Rich dark brunette (`Melanin = 0.88`), natural expressive slightly-arched brow density, zero pale glare on lashes.
   - **Wardrobe:** Recolor `Hero01_RibbedTop` to dark charcoal/faded black casual bedroom knit (`Roughness = 0.86`) so the clothing disappears naturally into dim shadows and never distracts.
   - **Kate Oja / *Obsession* `UncannyMakeupFactor` Shader Controller:**
     - Add a custom float property / driver `UncannyMakeup` (`0.0` to `1.0`) wired into `Hero01_Face_LightStage_Skin`:
       - At `0.0`: 100% warm, natural, living human skin with full LightStage pores, vascular warmth, and realistic SSS.
       - At `0.75–0.85`: Subtle practical makeup illusion — lowers cheek saturation by `18%`, multiplies soft procedural XYZ-masked hollow cheek-sweep & dark orbital socket shadows, lifts pale matte highlight planes on nose bridge/cheekbones/inner tear ducts, and gently mutes outer lip-edge redness.
4. **MANDATORY Visual QA Gate (Before Rendering Any Video!):**
   - Render a **4-Panel Cycles OptiX Lookdev Contact Sheet** (`64` samples, OIDN Accurate + Albedo/Normal, 85mm & 50mm lenses) saved to `nikki_lookdev_qa.png`:
     - Panel 1: Natural Neutral Front (warm practical room light — verify zero scalp gap, real dark eyes, natural proportions, crisp hair strands).
     - Panel 2: Warm Genuine Duchenne Smile (`AU6 + AU12 + AU7 + AU25` — verify relatable human warmth).
     - Panel 3: 3:45 AM Bedroom Corner Shadow (low-key practical shadow — verify natural dread without distortion).
     - Panel 4: Peak *Obsession* Uncanny Mode (`UncannyMakeup = 0.80`, hollow non-Duchenne smile `mouthSmile=0.30`, `cheekSquint=0.0`, `eyeWide=0.16`, unblinking).
   - Inspect `nikki_lookdev_qa.png` via `read_file`. **Do NOT proceed to batch rendering until all 4 panels read as genuinely human, photorealistic, and chilling.**

---

### Phase B — Render 10-Clip Cycles OptiX Horror Pack (`scripts/render_nikki_horror_clips.py`)
- Render 10 seamless 24 FPS (`480×854`, 96 frames = 4.0s each, H.264 CRF 18 `+faststart`) clips using **Dual RTX Cycles OptiX** (`64` samples + OIDN Accurate Albedo/Normal passes + subtle AgX filmic color management + physical eye-locked DoF).
- **ZERO hands in any clip!** Pure portrait / doorway / dark-room horror blocking:
  - **Natural / Subtly Unsettling Core (8 clips — Acts I–IV):**
    1. `01_bedroom_corner_345am.mp4` — Standing quietly in dim 3:45 AM bedroom shadow; cool distant window edge light, soft breathing, unblinking eye-lock, zero distortion.
    2. `02_two_faced_pivot.mp4` — Warm natural smile (`AU6+AU12`) lingers 1.5s too long, then drops smoothly into completely vacant neutral stillness (*Obsession* signature beat).
    3. `03_hallway_door_crack.mp4` — Half-face peering silently around a real wooden door edge; warm hallway tungsten shaft cuts across one dark eye, tiny slow blink.
    4. `04_phone_glow_reading.mp4` — Illuminated solely by cool dim smartphone screen underlight in a pitch-black room; eyes trace horizontally/downward reading chat, faint knowing micro-smile (`AU12: 0.14`).
    5. `05_lingering_living_room.mp4` — Centered claustrophobic medium close-up under warm suburban living-room lamp; awkward prolonged silence, slight natural head tilt (`4°`), unwavering gaze.
    6. `06_moonlight_blinds_breath.mp4` — Cool moonlight through Venetian blind slats across dark hair & cheek; lips gently part (`AU25: 0.16`) as if about to whisper, pause, then softly close.
    7. `07_porch_night_camera.mp4` — Slightly wider 35mm low-angle security-cam framing; natural blinks then stops blinking as she subtly leans 3 cm closer to the lens.
    8. `08_quiet_grief_real_nikki.mp4` — The "trapped real Nikki" beat: subtle `browInnerUp (0.42)`, glistening worried eyes, tiny chin tension, looking pleadingly at the camera before freezing.
  - **Lightly Cursed / *Obsession* Uncanny Peak (2 clips — RARE, Act IV/V Climax ONLY):**
    9. `09_uncanny_345am_doll.mp4` — Same 3:45 AM bedroom corner, `UncannyMakeup = 0.78`, hollow non-Duchenne smile (`mouthSmile: 0.30`, `cheekSquint: 0.0`, `eyeWide: 0.16`), zero blink, dead-still posture while camera creeps slowly inward.
    10. `10_uncanny_flat_stare.mp4` — Flat low-key hallway dusk + `UncannyMakeup = 0.85`, subtle vestibulo-ocular lock (head tilts 3° while eyes stay rigidly pinned to the viewer), faint shadow deepening around sockets.
- **Visual Audit:** Generate a 10-panel contact sheet (`clips_v3_audit.png`) and inspect via `read_file` to verify every single clip has crisp realism, zero artifacts, and zero awkward framing.
- **Regenerate Normal+Depth Sidecars:** Run `python fringe_relight_lab.py --dir 'C:\Users\chris\.gemini\antigravity\scratch\cursed-phone-director\clips' --force` so `clips/.depth/*_geo.mp4` aligns 100% with the new Cycles clips.

---

### Phase C — Upgrade Horror Editing & VFX Shader Suite (in `cursed_phone_director.py`)
Synthesize proven horror post-production techniques researched from **Dehancer Pro**, **Boris FX Sapphire**, **Red Giant Universe**, **DaVinci Resolve Fusion**, and *Obsession* / *Longlegs* / *Sinister* / *Skinamarink* into the lightweight 24 FPS WebGL2 pipeline (keeping RTX 5060 GPU usage minimal & 0% idle):
1. **Dehancer Film Pipeline (`FS_FINAL`):**
   - **Silver-Halide Shadow Grain:** Luminance-weighted organic film grain (stronger in shadow toe, clean in midtones — stops digital plastic look).
   - **True Gate Weave:** Subtle low-frequency `0.4–1.2px` organic film-gate micro-drift on active haunts.
   - **Red-Orange Halation (Highlight-Keyed):** Warm halation strictly keyed to bright eye catchlights & practical light edges (`smoothstep(0.68, 0.96, lum)`), never washing out shadows.
2. **DaVinci "Shadow Concealment" Grading & Practical Lighting Rigs (`FS_RELIGHT` + LUTs):**
   - Replace gimmicky neon lighting colors with grounded horror cinema lighting rigs:
     - `bedroom_345am` (cool moonlight edge + pitch-black crushed corners)
     - `nightstand_tungsten` (2700K warm bedroom lamp + deep velvet shadows)
     - `hallway_door_crack` (narrow warm slit + cold shadow side)
     - `phone_screen_glow` (cool OLED underlight that subtly brightens/flickers when Twitch chat updates!)
     - `dying_ballast` (Sapphire `S_Flicker` stochastic fluorescent voltage dip — irregular organic hum, never strobe)
     - `porch_ir_0317` (security night-vision monochrome + crisp eye specular glint)
   - Selective **skin-tone preservation** in dark grades so Nikki looks like a real human in a dark room, not a blue-tinted alien.
3. **Real Horror Editing Cadence & Uncanny Micro-Tricks (`director` + WebGL2 JS):**
   - **Subliminal 2-Frame Flash Inserts (Act IV–V rare beat):** Once per climax episode at a randomized timestamp, flash Deck B (e.g., an uncanny clip or high-contrast dark frame) for **exactly 2 frames (~83 ms at 24fps)** before snapping straight back to normal — classic psychological horror subliminal jolt!
   - **12fps / 8fps Shutter-Drag Drop (Peak Act IV–V):** Briefly step-hold video sampling to 10–12fps with subtle 2-frame Sapphire time-echo ghosting so her stillness/motion feels subtly unnatural without breaking realism.
   - **True Analog YIQ/VHS Tracking (Subtle, Act III–V):** Real luma-sharp / chroma-delayed horizontal bleed + occasional bottom-edge 3% head-switching noise bar (replaces gaudy rainbow chromatic aberration).
   - **Tag Uncanny Clips in Director Policy:** Enforce that `09_uncanny_*` and `10_uncanny_*` are **gated strictly to Act IV–V climax/rare peaks** (never shown in Act I–II, where she always starts 100% natural and relatable!).
   - **Keep Chat-First & Zero-Repeat Guarantees:** Hard duty-cycle cap, `0 ms` instant snap-back when chat moves, `0%` GPU idle, 500/500 unique episode signatures.

---

### Phase D — Live QA, Tests, GitHub Release & Desktop Sync
1. Re-train `train_director_ml.py` if feature weights or uncanny-clip gating changed; embed updated weights cleanly in `cursed_phone_director.py`.
2. Run `python -m py_compile cursed_phone_director.py fringe_relight_lab.py train_director_ml.py; python tests/test_director.py` (confirm 100% pass).
3. Start temporary server on port `17865`, open in Chrome DevTools (`460×820`), verify:
   - Zero console errors (`<no console messages found>`)
   - `hasGeoSidecar() === true`
   - Visually inspect screenshots of BOTH a **Natural Act II/III moment** AND a **Lightly Cursed Act IV/V Uncanny moment** via `take_screenshot` + `read_file`.
4. Save the sharpest live screenshot to `docs/preview_blend.png`, update `docs/index.html` and `README.md` to reflect v3.0 (Photoreal Cycles Nikki + Horror Edit FX Suite), verify `docs/index.html` in Chrome, and **kill the temporary preview daemon** so port `17865` is free for OBS!
5. Commit & push to `https://github.com/Predasus/cursed-phone-director` (`main` -> auto-deploys GitHub Pages).
6. Sync all updated v3.0 files (`cursed_phone_director.py`, `fringe_relight_lab.py`, `train_director_ml.py`, `director_model.json`, `README.md`, `HANDOFF_PLAN_V3.md`, plus cleanly replaced `clips/*.mp4` and `clips/.depth/*_geo.mp4`) to **`C:\Users\chris\Desktop\GTAVIPhoneTracker\`**.
