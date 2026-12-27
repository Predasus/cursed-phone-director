"""
train_director_ml.py — Offline Trainer for the Cursed Phone Director Neural Policy

Trains two compact, real scikit-learn Multi-Layer Perceptron (MLP) models on
15,000 simulated stream-timeline episodes across a 5-Act horror narrative arc:
  1. Pacing Policy Classifier (MLPClassifier):
     Decides between 4 director states from 12 live stream telemetry features:
       0 = HOLD_CHAT      (keep clean Twitch chat dominant!)
       1 = SUBTLE_BLEED   (faint haunted silhouette breathing behind readable chat)
       2 = MODERATE_HAUNT (dual-deck procedurally blended clip + story beat)
       3 = STORY_CLIMAX   (rare Act milestone sequence tying back earlier clues)
  2. Procedural Aesthetic Regressor (MLPRegressor):
     Predicts 8 continuous WebGL2 blending & pacing parameters:
       [dread_level, blend_opacity, playback_rate, drift_amp,
        film_grain, chroma_split, temporal_echo, story_intensity]

Exports pure-JSON float weights to `director_model.json` so `cursed_phone_director.py`
runs 100% dependency-free inside OBS Studio's embedded Python 3.11 interpreter.
"""

import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

SEED = 20261227
N_SAMPLES = 15000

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
    "dread_level",      # 0.08 .. 0.78 (kept moderately cursed — never cartoon overload!)
    "blend_opacity",    # 0.14 .. 0.72 (Deck-B dual-video blend weight)
    "playback_rate",    # 0.66 .. 1.14 (non-linear slow dread to tense pulse)
    "drift_amp",        # 0.12 .. 0.78 (procedural camera creep & sway)
    "film_grain",       # 0.08 .. 0.42 (subtle cinema grain & CRT texture)
    "chroma_split",     # 0.04 .. 0.46 (restrained RGB aberration)
    "temporal_echo",    # 0.05 .. 0.58 (ping-pong ghosting trail weight)
    "story_intensity",  # 0.10 .. 0.92 (narrative bubble/whisper escalation)
]


def synthesize_stream_dataset(n_samples: int = N_SAMPLES, seed: int = SEED):
    rng = np.random.default_rng(seed)

    stream_progress = rng.uniform(0.0, 1.0, n_samples)
    act_idx = np.clip(np.floor(stream_progress * 5.0), 0, 4)
    act_norm = act_idx / 4.0

    # Realistic Twitch chat distribution: bursts of active chat + quiet gameplay lulls
    chat_rate_norm = np.clip(rng.beta(1.2, 2.3, n_samples), 0.0, 1.0)
    # Silence correlates inversely with chat rate plus organic variance
    silence_norm = np.clip(
        (1.0 - chat_rate_norm) * rng.uniform(0.15, 2.0, n_samples)
        + rng.normal(0.0, 0.14, n_samples),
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

    # Expert-authored horror pacing ground truth (chat-first discipline + gradual 5-act ramp!)
    y_action = np.zeros(n_samples, dtype=np.int64)
    y_params = np.zeros((n_samples, len(PARAM_NAMES)), dtype=np.float64)

    for i in range(n_samples):
        prog = stream_progress[i]
        act = act_norm[i]
        chat = chat_rate_norm[i]
        sil = silence_norm[i]
        duty = haunt_duty_cycle[i]
        tens = tension_budget[i]
        cool = cooldown_norm[i]
        kw = keyword_heat[i]
        nov = novelty_pressure[i]
        mile = act_milestone_ready[i]
        mem = viewer_memory_fill[i]
        bfat = bleed_fatigue[i]

        # Score each action with realistic psychological horror pacing & strict chat-first bias
        # 1. Hard chat-first guard: active chat or excessive recent haunt duty -> HOLD_CHAT!
        hold_score = (
            1.45 * chat
            + 2.40 * max(0.0, duty - 0.22)
            + 1.35 * max(0.0, 0.75 - cool)
            + 0.90 * max(0.0, 0.65 - sil)
            + 0.28 * (1.0 - prog)
            + rng.normal(0.0, 0.08)
        )

        # 2. Subtle atmospheric bleed behind readable chat (great for Acts I-III and mild lulls)
        bleed_score = (
            0.78 * (1.0 - chat * 0.75)
            + 0.52 * np.clip(sil, 0.0, 1.2)
            + 0.42 * (1.0 - act * 0.45)
            + 0.35 * kw
            - 0.75 * bfat
            - 1.30 * max(0.0, duty - 0.28)
            - 0.65 * max(0.0, 0.55 - cool)
            + rng.normal(0.0, 0.08)
        )

        # 3. Full moderately cursed dual-deck blended haunt (during quiet windows, ramping across Acts)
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
            + rng.normal(0.0, 0.08)
        )

        # 4. Rare Act milestone / story climax beat (anchors narrative progression across stream!)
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
            + rng.normal(0.0, 0.07)
        )

        scores = [hold_score, bleed_score, haunt_score, climax_score]
        act_choice = int(np.argmax(scores))
        y_action[i] = act_choice

        # Continuous moderately-cursed aesthetic target curve (never over-cooked!)
        # Scales gracefully from quiet uneasy Act I to tense haunting Act V
        ramp = 0.22 + 0.78 * (0.62 * prog + 0.38 * act)
        dread = np.clip(0.10 + 0.52 * ramp + 0.12 * tens + 0.08 * kw - 0.14 * chat + rng.normal(0, 0.025), 0.08, 0.78)
        blend_op = np.clip(0.18 + 0.38 * ramp + 0.12 * nov + (0.06 if act_choice == 3 else 0.0) + rng.normal(0, 0.03), 0.14, 0.72)
        rate = np.clip(1.02 - 0.22 * ramp + 0.08 * kw - 0.06 * tens + rng.normal(0, 0.03), 0.66, 1.14)
        drift = np.clip(0.16 + 0.44 * ramp + 0.14 * tens + rng.normal(0, 0.03), 0.12, 0.78)
        grain = np.clip(0.10 + 0.22 * ramp + 0.07 * kw + rng.normal(0, 0.02), 0.08, 0.42)
        chroma = np.clip(0.05 + 0.26 * ramp + 0.10 * kw + (0.05 if act_choice == 3 else 0.0) + rng.normal(0, 0.02), 0.04, 0.46)
        echo = np.clip(0.06 + 0.36 * ramp + 0.10 * tens + rng.normal(0, 0.025), 0.05, 0.58)
        story = np.clip(0.16 + 0.54 * ramp + 0.14 * mem + (0.14 if mile > 0.5 else 0.0) + rng.normal(0, 0.025), 0.10, 0.92)

        y_params[i] = [dread, blend_op, rate, drift, grain, chroma, echo, story]

    return X, y_action, y_params


def round_nested(arr, digits=5):
    if isinstance(arr, np.ndarray):
        arr = arr.tolist()
    if isinstance(arr, list):
        return [round_nested(v, digits) for v in arr]
    return round(float(arr), digits)


def main():
    print(f"[ML] Synthesizing {N_SAMPLES:,} stream-director training scenarios...")
    X, y_act, y_par = synthesize_stream_dataset()

    X_tr, X_te, ya_tr, ya_te, yp_tr, yp_te = train_test_split(
        X, y_act, y_par, test_size=0.20, random_state=SEED, stratify=y_act
    )

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    print("[ML] Training Pacing Policy MLPClassifier (12 -> 24 -> 16 -> 4)...")
    clf = MLPClassifier(
        hidden_layer_sizes=(24, 16),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        max_iter=180,
        early_stopping=True,
        n_iter_no_change=12,
        random_state=SEED,
    )
    clf.fit(X_tr_s, ya_tr)
    acc = accuracy_score(ya_te, clf.predict(X_te_s))

    print("[ML] Training Procedural Aesthetic MLPRegressor (12 -> 24 -> 16 -> 8)...")
    reg = MLPRegressor(
        hidden_layer_sizes=(24, 16),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        max_iter=180,
        early_stopping=True,
        n_iter_no_change=12,
        random_state=SEED + 1,
    )
    reg.fit(X_tr_s, yp_tr)
    r2 = r2_score(yp_te, reg.predict(X_te_s))

    counts = {ACTION_NAMES[k]: int((y_act == k).sum()) for k in range(len(ACTION_NAMES))}
    print(f"[ML] Validation Policy Accuracy : {acc * 100:.2f}% | Action dist: {counts}")
    print(f"[ML] Validation Aesthetic R^2   : {r2:.4f}")

    model_payload = {
        "version": "1.0.0",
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
    print(f"[ML] Saved trained weights to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
