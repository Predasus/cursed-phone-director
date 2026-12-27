# Cursed Phone Director

**One loadable OBS Python script. Point it at any folder of videos while OBS is running.**

- **Website & Interactive Preview:** [https://predasus.github.io/cursed-phone-director/](https://predasus.github.io/cursed-phone-director/)
- **Zero Dependencies · Zero OBS Restart · Zero DLLs:** Runs natively inside OBS Studio's embedded Python 3.11 (`Tools → Scripts`).
- **Chat-First Overlay:** Keeps your live Twitch chat readable most of the time (hard rolling duty-cycle cap + instant snap-back when chat moves).
- **Trained ML System Director:** Real `scikit-learn` 2-layer Neural MLP policy (`91.8%` validation accuracy, `R² = 0.923` aesthetic regressor) trained on 15,000 stream timelines, embedded as compact pure-Python float weights.
- **Never See the Same Two Animations Twice:** Dual-Deck WebGL2 video blending (`8` GPU blend modes), randomized non-repeating sub-clip slices, non-linear pacing curves, `6` restrained cinema LUT grades, procedural Ken Burns drift, condensation/story weaving with live chatter names, and a 128-episode cosine-similarity novelty guard (**verified `500 / 500` unique episodes**).

---

## Install Live While OBS Is Running (30 Seconds)

1. Download or clone this repository (or grab [`cursed_phone_director.py`](cursed_phone_director.py) + the [`clips/`](clips/) folder).
2. Inside your **already-running OBS Studio**:
   - Open **Tools → Scripts**
   - Click **`+`** and select **`cursed_phone_director.py`**
   - Set **Media Directory** to your video folder (for example `clips/` — or ANY folder of `.mp4`, `.webm`, `.mov` files)
   - Set **Twitch Channel** (e.g. `aegis_and_pred`)
3. Click **`Create / Update OBS Browser Source (Live)`** right inside the Scripts panel — or manually add a Browser Source pointing to:
   ```text
   http://127.0.0.1:17865/
   ```
   *(Add `?transparent=1` for a translucent dark-glass phone overlay! Open `http://127.0.0.1:17865/control` in any browser for live ML telemetry and manual test triggers.)*

---

## How the 5-Act Procedural Story Works

As your stream progresses (configurable `15–360 min`, default `120 min`), the trained ML Director gradually ramps moderately cursed atmospheric episodes without ever overwhelming chat:

| Act | Clock | Phase | Behavior |
| :--- | :---: | :--- | :--- |
| **Act I** | `03:11` | **Signal Noise** | Chat stays ~90%+ clean; rare subtle atmospheric bleeds behind readable chat + misdelivered alerts. |
| **Act II** | `03:14` | **Watching** | Quiet doorway/peephole dual-deck blends; story notifications start subtly referencing real live chatters. |
| **Act III** | `03:17` | **Pattern Break** | Luma-ghost & double-exposure GPU blends, slow-mo/micro-hesitation slices, condensation whispers, callbacks to Act I. |
| **Act IV** | `03:19` | **Intrusion** | Nocturnal IR & whisper-fog composites, ping-pong temporal echo trails, subtle hairline glass cracks, keyword reactivity. |
| **Act V** | `03:22` | **The Signal Stays** | Coherent narrative payoff tying together earlier viewers and clues, then seeds a fresh procedural Chapter for marathon streams. |

---

## Standalone Terminal Mode & Retraining the ML Director

Test outside OBS anytime:
```bash
python cursed_phone_director.py --dir ./clips --channel aegis_and_pred --port 17865 --demo-chat
```

Retrain the `scikit-learn` Neural MLP policy (`director_model.json` is auto-loaded if placed next to `cursed_phone_director.py`):
```bash
python train_director_ml.py
```

Run the automated 500-episode uniqueness & streaming test suite:
```bash
python -m unittest tests/test_director.py -v
```

---

## Repository Structure

```text
cursed-phone-director/
├── cursed_phone_director.py   # Single loadable OBS Python script (zero pip deps!)
├── train_director_ml.py       # Offline scikit-learn MLP trainer (15,000 scenarios)
├── director_model.json        # Exported neural weights + validation metrics
├── clips/                     # 10 ready-to-use moderately cursed vertical MP4 clips
├── docs/index.html            # GitHub Pages website & interactive director simulator
└── tests/test_director.py     # 500-episode zero-repeat + HTTP Range test suite
```
