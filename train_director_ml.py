"""
train_director_ml.py — v3.0 Offline Trainer for the Cursed Phone Director Neural Policy

Trains two real scikit-learn Multi-Layer Perceptron (MLP) models on 20,000 simulated
stream-timeline episodes across a 5-Act horror narrative arc:
  1. Pacing Policy Classifier (MLPClassifier: 12 -> 28 -> 18 -> 4):
     Decides between 4 director states from 12 live stream telemetry features:
       0 = HOLD_CHAT      (keep clean Twitch chat dominant!)
       1 = SUBTLE_BLEED   (faint atmospheric silhouette breathing behind readable chat)
       2 = MODERATE_HAUNT (dual-deck procedurally blended clip + deferred 3D relighting)
       3 = STORY_CLIMAX   (rare Act milestone sequence tying back earlier clues)
  2. Procedural Graphics & Lighting Regressor (MLPRegressor: 12 -> 28 -> 18 -> 16):
     Predicts 16 continuous 5-pass WebGL2 rendering, film & lighting parameters:
       [dread_level, blend_opacity, playback_rate, drift_amp,
        film_grain, chroma_split, temporal_echo, story_intensity,
        relight_strength, godray_intensity, flow_warp, halation_bloom,
        weave_strength, vhs_tracking, shadow_crush, skin_preserve]

Exports pure-JSON float weights to `director_model.json` so `cursed_phone_director.py`
runs 100% dependency-free inside OBS Studio's embedded Python 3.11 interpreter.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

SEED = 20261227
N_SAMPLES = 20000

FEATURE_NAMES = [
    "stream_progress",      # 0..1 position in stream arc (e.g. 0..120 min)
    "act_norm",             # 0..1 current narrative act (0.0, 0.25, 0.5, 0.75, 1.0)
    "chat_rate_norm",       # 0..1 EWMA chat msgs/min (1.0 = active chat -> keep chat clean!)
    "silence_norm",         # 0..1 seconds since last chat msg / idle threshold (capped 2.0)
    "haunt_duty_cycle",     # 0..1 rolling 15-min share of screen spent haunting
    "tension_budget",       # 0..1 accumulated narrative tension ready to spend
    "cooldown_norm",        # 0..1 time since last haunt / min cooldown
    "keyword_heat",         # 0..1 recent eerie/story keyword mentions in chat
    "novelty_pressure",     # 0..1 how fresh unused clip pairs & blend modes are
    "act_milestone_ready",  # 0 or 1: entered a new act and haven't played its story anchor yet
    "viewer_memory_fill",   # 0..1 live chatters remembered for personalized story weaving
    "bleed_fatigue",        # 0..1 recent consecutive subtle bleeds
]

ACTION_NAMES = ["HOLD_CHAT", "SUBTLE_BLEED", "MODERATE_HAUNT", "STORY_CLIMAX"]

PARAM_NAMES = [
    "dread_level",       # 0.08 .. 0.78 (moderately cursed ceiling — never cartoon spam!)
    "blend_opacity",     # 0.14 .. 0.72 (Deck-B dual-video blend weight)
    "playback_rate",     # 0.66 .. 1.14 (non-linear slow dread to tense pulse)
    "drift_amp",         # 0.12 .. 0.78 (procedural camera creep & sway)
    "film_grain",        # 0.08 .. 0.38 (silver-halide shadow-weighted 35mm film grain)
    "chroma_split",      # 0.04 .. 0.42 (YIQ luma-sharp / chroma-delayed analog bleed)
    "temporal_echo",     # 0.05 .. 0.54 (ping-pong ghosting trail weight)
    "story_intensity",   # 0.10 .. 0.92 (narrative bubble/whisper escalation)
    "relight_strength",  # 0.18 .. 0.85 (deferred 3D practical rig relighting intensity)
    "godray_intensity",  # 0.08 .. 0.62 (screen-space volumetric raymarched light shafts)
    "flow_warp",         # 0.04 .. 0.56 (live GPU Lucas-Kanade optical-flow advection)
    "halation_bloom",    # 0.12 .. 0.64 (Dual Kawase HDR bloom + highlight-keyed halation)
    "weave_strength",    # 0.00 .. 0.85 (Dehancer true gate weave micro-drift)
    "vhs_tracking",      # 0.00 .. 0.72 (analog YIQ/VHS chroma delay + head-switch bar, Act III-V)
    "shadow_crush",      # 0.08 .. 0.72 (DaVinci shadow concealment velvet toe crush)
    "skin_preserve",     # 0.25 .. 0.92 (selective skin-tone preservation in dark grades)
]


def synthesize_stream_dataset(n_samples: int = N_SAMPLES, seed: int = SEED):
    rng = np.random.default_rng(seed)

    stream_progress = rng.uniform(0.0, 1.0, n_samples)
    act_idx = np.clip(np.floor(stream_progress * 5.0), 0, 4)
    act_norm = act_idx / 4.0

    chat_rate_norm = np.clip(rng.beta(1.2, 2.3, n_samples), 0.0, 1.0)
    silence_norm = np.clip(
        (1.0 - chat_rate_norm) * rng.uniform(0.15, 2.0, n_samples) + rng.normal(0.0, 0.14, n_samples),
        0.0,
        2.0,
    )
    haunt_duty_cycle = np.clip(rng.beta(1.5, 4.8, n_samples) * 0.65, 0.0, 0.65)
    tension_budget = np.clip(
        0.18 + 0.55 * stream_progress + 0.25 * (silence_norm * 0.5) + rng.normal(0.0, 0.14, n_samples),
        0.0,
        1.0,
    )
    cooldown_norm = np.clip(rng.uniform(0.0, 1.8, n_samples), 0.0, 1.8)
    keyword_heat = np.clip(rng.beta(0.8, 3.2, n_samples), 0.0, 1.0)
    novelty_pressure = np.clip(rng.uniform(0.35, 1.0, n_samples), 0.0, 1.0)
    act_milestone_ready = (rng.uniform(0.0, 1.0, n_samples) < (0.14 + 0.08 * act_norm)).astype(np.float64)
    viewer_memory_fill = np.clip(0.15 + 0.75 * stream_progress + rng.normal(0.0, 0.15, n_samples), 0.0, 1.0)
    bleed_fatigue = np.clip(rng.beta(1.1, 2.8, n_samples), 0.0, 1.0)

    X = np.column_stack([
        stream_progress,
        act_norm,
        chat_rate_norm,
        silence_norm,
        haunt_duty_cycle,
        tension_budget,
        cooldown_norm,
        keyword_heat,
        novelty_pressure,
        act_milestone_ready,
        viewer_memory_fill,
        bleed_fatigue,
    ]).astype(np.float64)

    y_action = np.zeros(n_samples, dtype=np.int64)
    y_params = np.zeros((n_samples, len(PARAM_NAMES)), dtype=np.float64)

    for i in range(n_samples):
        prog, act, chat, sil, duty, tens, cool, kw, nov, mile, mem, bfat = X[i]

        hold_score = (
            1.45 * chat
            + 2.40 * max(0.0, duty - 0.22)
            + 1.35 * max(0.0, 0.75 - cool)
            + 0.90 * max(0.0, 0.65 - sil)
            + 0.28 * (1.0 - prog)
            + rng.normal(0.0, 0.07)
        )
        bleed_score = (
            0.78 * (1.0 - chat * 0.75)
            + 0.52 * np.clip(sil, 0.0, 1.2)
            + 0.42 * (1.0 - act * 0.45)
            + 0.35 * kw
            - 0.75 * bfat
            - 1.30 * max(0.0, duty - 0.28)
            - 0.65 * max(0.0, 0.55 - cool)
            + rng.normal(0.0, 0.07)
        )
        haunt_score = (
            0.92 * np.clip(sil - 0.45, 0.0, 1.4)
            + 0.68 * tens
            + 0.48 * act
            + 0.32 * kw
            + 0.22 * nov
            + 0.28 * bfat
            - 1.55 * chat
            - 2.20 * max(0.0, duty - 0.25)
            - 1.25 * max(0.0, 0.85 - cool)
            + rng.normal(0.0, 0.07)
        )
        climax_score = (
            1.35 * mile
            + 0.65 * np.clip(sil - 0.60, 0.0, 1.3)
            + 0.58 * tens
            + 0.44 * act
            + 0.26 * mem
            - 1.75 * chat
            - 2.10 * max(0.0, duty - 0.26)
            - 1.35 * max(0.0, 0.95 - cool)
            - (1.40 if mile < 0.5 else 0.0)
            + rng.normal(0.0, 0.06)
        )

        act_choice = int(np.argmax([hold_score, bleed_score, haunt_score, climax_score]))
        y_action[i] = act_choice

        ramp = 0.22 + 0.78 * (0.62 * prog + 0.38 * act)
        dread = np.clip(0.10 + 0.52 * ramp + 0.12 * tens + 0.08 * kw - 0.14 * chat + rng.normal(0, 0.022), 0.08, 0.78)
        blend_op = np.clip(0.18 + 0.38 * ramp + 0.12 * nov + (0.06 if act_choice == 3 else 0.0) + rng.normal(0, 0.025), 0.14, 0.72)
        rate = np.clip(1.02 - 0.22 * ramp + 0.08 * kw - 0.06 * tens + rng.normal(0, 0.025), 0.66, 1.14)
        drift = np.clip(0.16 + 0.44 * ramp + 0.14 * tens + rng.normal(0, 0.025), 0.12, 0.78)
        grain = np.clip(0.09 + 0.20 * ramp + 0.06 * kw + rng.normal(0, 0.018), 0.08, 0.38)
        chroma = np.clip(0.05 + 0.24 * ramp + 0.09 * kw + (0.04 if act_choice == 3 else 0.0) + rng.normal(0, 0.018), 0.04, 0.42)
        echo = np.clip(0.06 + 0.34 * ramp + 0.10 * tens + rng.normal(0, 0.022), 0.05, 0.54)
        story = np.clip(0.16 + 0.54 * ramp + 0.14 * mem + (0.14 if mile > 0.5 else 0.0) + rng.normal(0, 0.022), 0.10, 0.92)

        # 5-pass lighting & optical-flow shader intensities
        relight = np.clip(0.24 + 0.46 * ramp + 0.12 * tens + (0.08 if act_choice == 3 else 0.0) + rng.normal(0, 0.024), 0.18, 0.85)
        godrays = np.clip(0.10 + 0.38 * ramp + 0.10 * tens + (0.06 if act_choice == 3 else 0.0) + rng.normal(0, 0.022), 0.08, 0.62)
        flow_w = np.clip(0.05 + 0.34 * ramp + 0.12 * kw + 0.06 * nov + rng.normal(0, 0.022), 0.04, 0.56)
        halation = np.clip(0.16 + 0.36 * ramp + 0.08 * tens + (0.06 if act_choice == 3 else 0.0) + rng.normal(0, 0.020), 0.12, 0.64)

        # v3.0 Live FX Suite targets (Dehancer film pipeline + analog VHS + DaVinci shadow concealment)
        weave = np.clip(0.04 + 0.24 * ramp + 0.16 * act + 0.06 * tens + rng.normal(0, 0.020), 0.0, 0.85)
        vhs = np.clip(0.06 + 0.42 * np.clip(act - 0.35, 0.0, 1.0) + 0.08 * kw + 0.04 * ramp + rng.normal(0, 0.018), 0.0, 0.72)
        crush = np.clip(0.22 + 0.34 * ramp + 0.10 * tens + (0.05 if act_choice == 3 else 0.0) + rng.normal(0, 0.020), 0.08, 0.72)
        skin = np.clip(0.86 - 0.22 * act + 0.05 * ramp - 0.04 * kw + rng.normal(0, 0.020), 0.25, 0.92)

        y_params[i] = [
            dread, blend_op, rate, drift, grain, chroma, echo, story,
            relight, godrays, flow_w, halation,
            weave, vhs, crush, skin,
        ]

    return X, y_action, y_params


def round_nested(arr, digits=5):
    if isinstance(arr, np.ndarray):
        arr = arr.tolist()
    if isinstance(arr, list):
        return [round_nested(v, digits) for v in arr]
    return round(float(arr), digits)


def main():
    print(f"[ML v3] Synthesizing {N_SAMPLES:,} stream-director training scenarios...")
    X, y_act, y_par = synthesize_stream_dataset()
    X_tr, X_te, ya_tr, ya_te, yp_tr, yp_te = train_test_split(
        X, y_act, y_par, test_size=0.20, random_state=SEED, stratify=y_act
    )
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    print("[ML v3] Training Pacing Policy MLPClassifier (12 -> 28 -> 18 -> 4)...")
    clf = MLPClassifier(
        hidden_layer_sizes=(28, 18),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        max_iter=200,
        early_stopping=True,
        n_iter_no_change=14,
        random_state=SEED,
    )
    clf.fit(X_tr_s, ya_tr)
    acc = accuracy_score(ya_te, clf.predict(X_te_s))

    print("[ML v3] Training 16D Graphics / Film / Lighting MLPRegressor (12 -> 28 -> 18 -> 16)...")
    reg = MLPRegressor(
        hidden_layer_sizes=(28, 18),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        max_iter=200,
        early_stopping=True,
        n_iter_no_change=14,
        random_state=SEED + 1,
    )
    reg.fit(X_tr_s, yp_tr)
    yp_pred = reg.predict(X_te_s)
    r2 = r2_score(yp_te, yp_pred)

    per_param_r2 = {
        PARAM_NAMES[j]: round(float(r2_score(yp_te[:, j], yp_pred[:, j])), 4)
        for j in range(len(PARAM_NAMES))
    }

    counts = {ACTION_NAMES[k]: int((y_act == k).sum()) for k in range(len(ACTION_NAMES))}
    print(f"[ML v3] Validation Policy Accuracy : {acc * 100:.2f}% | Dist: {counts}")
    print(f"[ML v3] Validation 16D Lighting R^2: {r2:.4f}")
    print("[ML v3] Per-output R^2:", per_param_r2)

    model_payload = {
        "version": "3.0.0",
        "trained_samples": N_SAMPLES,
        "val_policy_accuracy": round(float(acc), 4),
        "val_aesthetic_r2": round(float(r2), 4),
        "features": FEATURE_NAMES,
        "actions": ACTION_NAMES,
        "params": PARAM_NAMES,
        "scaler": {
            "mean": round_nested(scaler.mean_, 6),
            "scale": round_nested(scaler.scale_, 6),
        },
        "policy_mlp": {
            "weights": [round_nested(w, 5) for w in clf.coefs_],
            "biases": [round_nested(b, 5) for b in clf.intercepts_],
        },
        "aesthetic_mlp": {
            "weights": [round_nested(w, 5) for w in reg.coefs_],
            "biases": [round_nested(b, 5) for b in reg.intercepts_],
        },
    }

    out_path = Path(__file__).resolve().parent / "director_model.json"
    out_path.write_text(json.dumps(model_payload, separators=(",", ":")), encoding="utf-8")
    print(f"[ML v3] Saved trained v3.0 weights to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
