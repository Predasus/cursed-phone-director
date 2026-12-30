# Cursed Phone Director

### 3:45 AM · Mandy is not alone

A dark portrait performance from the live Unreal Editor scene. Mandy faces the phone; the apparition comes into view behind her. This is what the current 9:16 render target showed on December 30, 2026.

[**Watch the current Unreal capture**](docs/clips/unreal_mandy_apparition_live_2026-12-30.mp4) · [OBS Python addon and setup](#obs-python-addon) · [Interactive OBS preview](https://predasus.github.io/cursed-phone-director/)

| Moving portrait — click to play the full clip | Apparition close-up | Ocean window / selfie framing |
| :---: | :---: | :---: |
| [![Mandy approaches the phone while a dark-haired apparition stands behind her](docs/assets/unreal_mandy_apparition_live_preview.gif)](docs/clips/unreal_mandy_apparition_live_2026-12-30.mp4) | ![Mandy's black tears and the apparition visible behind her in the current Unreal scene](docs/assets/unreal_mandy_apparition_live_still.jpg) | ![Mandy in the dim room with the moonlit ocean window behind her](docs/assets/unreal_mandy_ocean_window_live_still.jpg) |

**Captured in the open Unreal level:** `/Game/Maps/L_MandyDoorway_345AM`, through `RT_MandySpout_9x16`. The linked web cut is 10 seconds, 360 × 640, silent, and encoded at 7 FPS from live editor frames. It is a visual preview, not a frame-rate benchmark.

The ghost silhouette, Sable face and groom are visible in this capture. The gaunt MetaHuman body and reliable eye-covering black hair are still in progress. The authored scene director and portrait output are editor-driven; a packaged Unreal-to-OBS feed is not yet verified.

---

## OBS Python addon

This repository also contains the standalone OBS Python director and its video overlay. The [interactive website](https://predasus.github.io/cursed-phone-director/) previews that OBS component. The Unreal footage above comes from the separate live UE project; the two are not yet a verified packaged pipeline.

<details>
<summary>OBS v3 feature inventory</summary>

- **Website & Interactive Preview:** [https://predasus.github.io/cursed-phone-director/](https://predasus.github.io/cursed-phone-director/)
- **Zero Dependencies · Zero OBS Restart · Zero DLLs:** Runs natively inside OBS Studio's embedded Python 3.11 (`Tools → Scripts`).
- **Chat-First Overlay:** Keeps live Twitch chat dominant most of the time (hard rolling duty-cycle ceiling + instant 0ms snap-back when chat moves + chat-reactive phone-screen light sweeps).
- **5-Pass WebGL2 Live Horror FX Suite (Locked 24 FPS, 0% GPU When Idle):**
  - **Pass 1 (`1/2` res):** Live GPU Horn-Schunck / Lucas-Kanade **Optical Flow** & motion-vector field powering liquid datamosh advection (`optical_flow_mosh`) & velocity-reactive phosphor trails (`motion_relight_trail`).
  - **Pass 2 (Full):** **10-Mode Dual-Deck Video Blender** with authentic analog **YIQ luma-sharp / chroma-delayed** horizontal bleed (no rainbow RGB fringing) + **Deferred 3D Screen-Space Relighting** using 6 grounded practical horror rigs (auto-streams `.depth/*_geo.mp4` Normal+Depth sidecars OR computes live GPU Sobel normals/depth on any raw video) + Fresnel hard rim + SSAO + 14-step volumetric raymarched god rays.
  - **Pass 3–4 (`1/4 → 1/8 → 1/4`):** **Highlight-keyed 35mm Kodak Vision3 red-orange halation** (`smoothstep 0.62–0.96` luminance key — never washes out shadows) + Dual Kawase 4-tap HDR bloom pyramid.
  - **Pass 5 (Master Film Output):**
    - **Dehancer Film Pipeline** — true low-frequency **gate weave** (0.4–1.2 px organic film-gate micro-drift + sprocket knock), **silver-halide shadow-weighted grain** (strong in the shadow toe, clean in midtones), highlight-keyed halation.
    - **True Analog YIQ/VHS Tracking** (Act III–V, subtle) — chroma delay + luma ringing, intermittent bottom-edge 3% **head-switching noise bar**, rare drifting **tape roll band**.
    - **DaVinci "Shadow Concealment" Grading** — velvet toe crush + **8 grounded film-stock LUT grades** (`sodium_night`, `ir_porch`, `moonlight_steel`, `tungsten_warm`, `dead_crt`, `muted_crimson`, `gta_vice_noir`, `silver_bleach`) with **selective skin-tone preservation** and night-vision mono.
    - Physical procedural **rain-on-glass droplet refraction**, frosted condensation, hairline glass crack ray, **Narkowicz ACES** filmic tonemapping, anamorphic vignette.
    - **2-Frame Subliminal Flash Insert** — Deck B high-contrast dark frame hard-replaces the output for exactly 2 rendered frames (~83 ms @ 24 fps).
- **Horror Editorial Cadence (Act IV–V peaks only):** **12 / 8 fps shutter-drag** step-hold video sampling with subtle 2-frame time-echo ghosting + one **2-frame subliminal flash** per climax. **Uncanny clips** (any filename containing `uncanny`) are strictly gated to Act IV–V and favored there.
- **Live FX Rack (`/control`):** 16 live sliders (dread, film grain, halation, gate weave, VHS tracking, chroma bleed, shadow crush, skin preserve, 3D relight, god rays, rain, condensation, crack, scanlines, vignette, flow warp) + **LUT / practical rig / blend / shutter overrides** + a manual **Fire 2-Frame Subliminal Flash** trigger. Overrides reach the overlay within 600 ms — no reload, no OBS restart.
- **Trained v3.0 Neural MLP System Director:** `scikit-learn` 2-layer MLPs trained on **20,000** stream timelines — **94.6% policy accuracy**, **R² = 0.9457 across 16 continuous film / lighting / graphics outputs** + 20D cosine-similarity novelty ring buffer (**verified `500 / 500` unique episodes** across all `10` blends × `8` LUTs × `6` practical rigs).
- **6 Grounded Practical Lighting Rigs** (replaces neon voids with real sources):

  | Rig | Practical source modelled |
  | :--- | :--- |
  | `bedroom_345am` | Cool moonlight edge light + pitch-black crushed corners |
  | `nightstand_tungsten` | 2700K warm bedroom lamp + velvet tungsten shadows |
  | `hallway_door_crack` | Narrow vertical warm door-slit shaft cut into a cold shadow side |
  | `phone_screen_glow` | Cool OLED underlight from below that brightens/flickers when Twitch chat updates |
  | `dying_ballast` | Stochastic fluorescent voltage dips (organic hum, never strobe) |
  | `porch_ir_0317` | Security night-vision monochrome + crisp eye specular glint |

- **Bundled 10-Clip Starter Pack + True Normal/Depth Sidecars:** All 10 bundled clips (`clips/`) shipped with RGB Normal+Depth sidecars (`clips/.depth/*_geo.mp4`) generated via [`fringe_relight_lab.py`](fringe_relight_lab.py).

</details>

---

## Install Live While OBS Is Running (30 Seconds)

1. Download or clone this repository (or grab [`cursed_phone_director.py`](cursed_phone_director.py) + the [`clips/`](clips/) folder).
2. Inside your **already-running OBS Studio**:
   - Open **Tools → Scripts**
   - Click **`+`** and select **`cursed_phone_director.py`**
   - Set **Media Directory** to your video folder (`clips/` or **any** folder of `.mp4`, `.webm`, `.mov` files)
   - Set **Twitch Channel** (defaults to `aegis_and_pred`)
3. Click **`Create / Update OBS Browser Source (Live)`** right inside the Scripts panel — or point any Browser Source at:
   ```text
   http://127.0.0.1:17865/?transparent=1
   ```
   *(Open `http://127.0.0.1:17865/control` in any browser for the **Live FX Rack**, live ML policy telemetry, 3D geometry sidecar status, and manual test triggers.)*

---

## Live FX Rack & Control Console (`/control`)

- Every slider starts in **AUTO** — the trained 16D director drives that knob per episode. Drag a slider (or pick an override) to **pin it live**; click its `AUTO` chip to release it.
- Overrides supported: `lut` (`auto` / 8 grades), `rig` (`auto` / 6 practical rigs), `blend` (`auto` / 10 modes), `shutter` (`auto` / `off` / `12` / `8` fps), `subliminal` (auto flash inserts on/off) + all 16 numeric knobs.
- Buttons: **Fire 2-Frame Subliminal Flash** (pulses Deck B for exactly 2 frames), **Mute / Enable Auto Flash Inserts**, **Clear All Overrides (Auto)**.
- API (same origin, JSON): `GET /api/fx` → `{fx, pulse, catalog, numeric_keys}` · `POST /api/fx` with `{ "<key>": 0..1 | null, "lut": "...", "fire_flash": true, "reset": true }`.
- Lookbook proofs: [`docs/qa/lookbook_v3_rigs.png`](docs/qa/lookbook_v3_rigs.png) (all 6 rigs) · [`docs/qa/lookbook_v3_luts.png`](docs/qa/lookbook_v3_luts.png) (all 8 grades) · [`docs/qa/qa_live_report.json`](docs/qa/qa_live_report.json) (19/19 Chrome checks).

---

## Optional: Upgrade ANY Custom Video Folder With 3D Normal+Depth Maps

`cursed_phone_director.py` works immediately on any raw video directory using live GPU screen-space normal/depth reconstruction. To upgrade your own custom clips to **true precomputed 3D Surface Normals + Stabilized Depth** (supporting **Depth Anything V2 ONNX** or the built-in zero-download OpenCV **Bilateral + Farneback Optical-Flow + Scharr Structure-Tensor** estimator):

```bash
python fringe_relight_lab.py --dir /path/to/your/videos
# Or with Depth Anything V2 ONNX weights:
python fringe_relight_lab.py --dir /path/to/your/videos --onnx weights/depth_anything_v2_vits.onnx
```

Sidecars are written to `<dir>/.depth/<clip>_geo.mp4` (`R=Nx, G=Ny, B=Depth`, ~120 KB/clip) and automatically detected and streamed in sync by `cursed_phone_director.py`.

### Unlocking "Lightly Cursed" Uncanny Clips

Name any clip with `uncanny` in the filename (e.g. `09_uncanny_345am_doll.mp4`, `10_uncanny_flat_stare.mp4`). The scanner auto-tags it, skips it in **every Act I–III pool**, and favors it during **Act IV–V** peak moments (with optional paired `.depth/<stem>_geo.mp4` sidecar).

---

## How the 5-Act Procedural Story Ramps Across Your Stream

| Act | Clock | Phase | Lighting, Blending & Narrative Behavior |
| :--- | :---: | :--- | :--- |
| **Act I** | `03:11` | **Signal Noise** | Chat stays ~90%+ clean; rare soft bleeds behind readable glass, gentle light sweeps & misdelivered texts. |
| **Act II** | `03:14` | **Watching** | Doorway & peephole double exposures with soft volumetric shafts; notifications begin referencing live chatters. |
| **Act III** | `03:17` | **Pattern Break** | Live GPU optical-flow blending, **analog YIQ/VHS tracking begins**, glass condensation whispers, callbacks to Act I clues. |
| **Act IV** | `03:19` | **Intrusion** | Grounded practical rigs (3:45 AM bedroom, dying ballast, porch IR), **2-frame subliminal flash** + **12/8 fps shutter-drag** peaks, keyword heat. |
| **Act V** | `03:22` | **The Signal Stays** | Coherent payoff: **uncanny clips unlocked**, Dehancer gate weave, VHS tracking & subliminal peaks before seeding a fresh Chapter. |

---

## Standalone Mode, Retraining, Tests & Live Browser QA

```bash
# Run outside OBS for previewing:
python cursed_phone_director.py --dir ./clips --channel aegis_and_pred --port 17865 --demo-chat

# Retrain the v3.0 16D scikit-learn MLP policy (writes director_model.json):
python train_director_ml.py

# Run automated 500-episode zero-repeat + uncanny-gate + Live FX Rack + 206 streaming tests:
python tests/test_director.py -v

# Live headless-Chrome QA (WebGL2 shaders, geo sidecar, shutter-drag, 2-frame flash, FX rack, screenshots):
node scripts/qa_live_chrome.mjs --url http://127.0.0.1:17865 --out ./docs/qa
```

---

## Repository Layout

```text
cursed-phone-director/
├── cursed_phone_director.py            # Single loadable OBS Python script (zero pip deps!)
├── fringe_relight_lab.py               # Depth Anything V2 ONNX / Fringe CV Normal+Depth sidecar baker
├── train_director_ml.py                # Offline v3.0 scikit-learn MLP trainer (20,000 scenarios, 16D)
├── director_model.json                 # Trained v3.0 weights (94.6% acc / R² = 0.9457)
├── scripts/qa_live_chrome.mjs          # Zero-dependency headless-Chrome CDP live QA harness
├── scripts/render_cinema_clips_eevee.py# Reproducible Blender 4.5 EEVEE Next clip renderer (packed clips)
├── scripts/build_nikki_cycles_rig.py   # Parked Phase-A Photoreal Cycles Rig builder (no render — v3 live-FX only)
├── assets/nikki_calibrated.blend       # Parked Phase-A rig (pending hair-groom visual QA)
├── clips/                              # 10 bundled 24fps clips + .depth/*_geo.mp4 Normal+Depth maps
├── docs/index.html                     # Interactive GitHub Pages website & live simulator
├── docs/qa/                            # Live Chrome QA report + screenshots + rig/LUT lookbooks
└── tests/test_director.py              # 500-episode uniqueness, uncanny gate, FX rack & streaming suite
```

> **v3.0 scope note:** per direction ("no render — live and filters only"), the v3.0 release focuses entirely on the live WebGL2 horror FX suite, editorial cadence, ML retrain and Live FX Rack. The photoreal Cycles "Nikki" clip render (Phase A/B of `HANDOFF_PLAN_V3.md`) is parked: `assets/nikki_calibrated.blend` + `scripts/build_nikki_cycles_rig.py` are kept for a future pass once the hair groom passes visual QA (`docs/qa/nikki_lookdev_qa_v1_helmet_bob.png`).
