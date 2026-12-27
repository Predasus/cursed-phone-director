# Cursed Phone Director (`v2.0`)

**One loadable OBS Python script. Point it at any folder of videos while OBS is running.**

- **Website & Interactive Preview:** [https://predasus.github.io/cursed-phone-director/](https://predasus.github.io/cursed-phone-director/)
- **Zero Dependencies · Zero OBS Restart · Zero DLLs:** Runs natively inside OBS Studio's embedded Python 3.11 (`Tools → Scripts`).
- **Chat-First Overlay:** Keeps your live Twitch chat dominant most of the time (hard rolling duty-cycle ceiling + instant 0ms snap-back when chat moves + chat-reactive phone-screen light sweeps).
- **5-Pass Cutting-Edge WebGL2 Deferred Graphics Pipeline (Locked 24 FPS, 0% GPU When Idle):**
  - **Pass 1 (`1/2` res):** Live GPU Horn-Schunck / Lucas-Kanade **Optical Flow** & motion-vector field powering live liquid datamosh advection (`optical_flow_mosh`) & velocity-reactive phosphor trails (`motion_relight_trail`).
  - **Pass 2 (Full):** **10-Mode Dual-Deck Video Blender** + **Deferred 3D Screen-Space Relighting** (auto-streams `.depth/*_geo.mp4` Normal+Depth sidecars OR computes live GPU Sobel surface normals & depth on any raw video!) + **Fresnel Hard Rim Backlighting** + **SSAO** + **14-Step Screen-Space Volumetric Raymarched God Rays** + **Chat-Reactive Light Sweep**.
  - **Pass 3–4 (`1/4 → 1/8 → 1/4`):** **Dual Kawase 4-Tap HDR Bloom** + authentic **35mm Kodak Vision3 Red-Orange Film Halation** pyramid.
  - **Pass 5 (Full):** **Physical Procedural Rain-on-Glass Droplet & Trail Refraction** + frosted condensation + hairline glass cracks + **Narkowicz ACES Filmic Tonemapping** + **8 Restrained Cinema LUT Grades** + organic 35mm film grain.
- **Upgraded 10-Clip Cinema Starter Pack + True Normal/Depth Sidecars:** All 10 bundled clips (`clips/`) rendered in **Blender 4.5 EEVEE Next** (Raytraced GI, volumetric haze, 85mm shallow DoF, 65-FACS micro-acting, 3-Tier balayage hair cards, Catmull-Clark subdivided hands) paired with RGB Normal+Depth sidecars generated via [`fringe_relight_lab.py`](fringe_relight_lab.py).
- **Trained v2.0 Neural MLP System Director:** `scikit-learn` 2-layer MLPs trained on **20,000** stream timelines (`94.0%` policy accuracy, `R² = 0.940` across 12 continuous lighting & shader weights) + 20D cosine-similarity novelty ring buffer (**verified `500 / 500` unique episodes** across all `10` blends × `8` LUTs × `6` 3D lighting rigs).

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
   *(Open `http://127.0.0.1:17865/control` in any browser for live ML policy telemetry, 3D geometry sidecar status, and manual test triggers.)*

---

## Optional: Upgrade ANY Custom Video Folder With 3D Normal+Depth Maps

`cursed_phone_director.py` works immediately on any raw video directory using live GPU screen-space normal/depth reconstruction. To upgrade your own custom clips to **true precomputed 3D Surface Normals + Stabilized Depth** (supporting **Depth Anything V2 ONNX** or the built-in zero-download OpenCV **Bilateral + Farneback Optical-Flow + Scharr Structure-Tensor** estimator):

```bash
python fringe_relight_lab.py --dir /path/to/your/videos
# Or with Depth Anything V2 ONNX weights:
python fringe_relight_lab.py --dir /path/to/your/videos --onnx weights/depth_anything_v2_vits.onnx
```

Sidecars are written to `<dir>/.depth/<clip>_geo.mp4` (`R=Nx, G=Ny, B=Depth`, ~120 KB/clip) and automatically detected and streamed in sync by `cursed_phone_director.py`.

---

## How the 5-Act Procedural Story Ramps Across Your Stream

| Act | Clock | Phase | Lighting, Blending & Narrative Behavior |
| :--- | :---: | :--- | :--- |
| **Act I** | `03:11` | **Signal Noise** | Chat stays ~90%+ clean; rare soft bleeds behind readable glass, gentle light sweeps & misdelivered texts. |
| **Act II** | `03:14` | **Watching** | Doorway & peephole double exposures with soft volumetric shafts; notifications begin referencing live chatters. |
| **Act III** | `03:17` | **Pattern Break** | Live GPU optical-flow blending, silent glass whispers, rain-on-glass refraction, callbacks to Act I clues. |
| **Act IV** | `03:19` | **Intrusion** | Nocturnal IR & Venetian-blinds crimson rim rigs, 35mm halation glow, subtle hairline cracks, keyword heat. |
| **Act V** | `03:22` | **The Signal Stays** | Coherent restrained payoff tying earlier viewers and clues together before seeding a fresh procedural Chapter. |

---

## Standalone Mode, Retraining & Tests

```bash
# Run outside OBS for previewing:
python cursed_phone_director.py --dir ./clips --channel aegis_and_pred --port 17865 --demo-chat

# Retrain the v2.0 12D scikit-learn MLP policy:
python train_director_ml.py

# Run automated 500-episode zero-repeat + HTTP Range + geo sidecar tests:
python -m unittest tests/test_director.py -v
```

---

## Repository Layout

```text
cursed-phone-director/
├── cursed_phone_director.py          # Single loadable OBS Python script (zero pip deps!)
├── fringe_relight_lab.py             # Depth Anything V2 ONNX / Fringe CV Normal+Depth sidecar baker
├── train_director_ml.py              # Offline v2.0 scikit-learn MLP trainer (20,000 scenarios, 12D)
├── director_model.json               # Trained neural weights (94.0% acc / R² = 0.940)
├── scripts/render_cinema_clips_eevee.py  # Reproducible Blender 4.5 EEVEE Next 65-FACS cinema renderer
├── clips/                            # 10 EEVEE Next 24fps clips + .depth/*_geo.mp4 Normal+Depth maps
├── docs/index.html                   # Interactive GitHub Pages website & live simulator
└── tests/test_director.py            # 500-episode uniqueness, ML & streaming verification suite
```
