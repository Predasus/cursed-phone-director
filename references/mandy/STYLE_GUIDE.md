# GTA VI — Mandy (Key Lento, Leonida Keys) Lookdev & Animation Style Guide

![Mandy Visual Style Guide Board](C:/Users/chris/.gemini/antigravity/brain/268e23cb-1bca-47b1-9071-9eb89a2a8999/mandy_style_guide_board.png)

---

## 1. Character Identity & Canon Profile
- **Name:** Mandy *(fan-circulated surname "Russell" is unconfirmed)*
- **Actress / Voice & Full Mocap:** Lexie Shoaibi
- **Location:** Key Lento (Peach Palm Drive), Leonida Keys — tenant of Brian Heder
- **First Appearance:** Chapter 1 — *"Pipework"* (also referenced in *"Home Sweet Home"*)
- **Occupation:** Chief Director of Product
- **Personality & Acting Arc:** Flirtatious, manipulative, obsessive, and quietly unhinged. Uses warmth and staged household problems (deliberately clogging her sink) to pull Jason Duval into her orbit; snaps abruptly into cold hostility, jealousy, or unsettling stillness when rejected.

---

## 2. Downloaded Reference Assets (`references/mandy/`)
All official reference captures have been saved locally to `C:\Users\chris\.gemini\antigravity\scratch\cursed-phone-director\references\mandy\`:
- [mandy_style_guide_board.png](file:///C:/Users/chris/.gemini/antigravity/scratch/cursed-phone-director/references/mandy/mandy_style_guide_board.png) — Master 1920×1240 lookdev & swatch board
- [mandy_key_lento_closeup.jpg](file:///C:/Users/chris/.gemini/antigravity/scratch/cursed-phone-director/references/mandy/mandy_key_lento_closeup.jpg) — Key Lento indoor close-up (face, arched dark brows, espresso eyes, pale seafoam scoop tank)
- [Gta-vi-mandy.jpg](file:///C:/Users/chris/.gemini/antigravity/scratch/cursed-phone-director/references/mandy/Gta-vi-mandy.jpg) — Official GTA Wiki gallery capture
- [Mandy_Russell.png](file:///C:/Users/chris/.gemini/antigravity/scratch/cursed-phone-director/references/mandy/Mandy_Russell.png) — Official GTA Wiki full-body infobox reference
- [mandy_4panel_turnaround.png](file:///C:/Users/chris/.gemini/antigravity/scratch/cursed-phone-director/references/mandy/mandy_4panel_turnaround.png) — 4-angle front, 3/4, rear hair, and world-scale turnaround

---

## 3. Calibrated PBR Color Palette & Shader Targets

| Zone | Target Hex | Linear / Shader Notes |
| :--- | :--- | :--- |
| **Hair Roots (Crown)** | `#241B13` | Deep ash-brunette root shadow (`smoothstep` in 3D space; never bright yellow at part) |
| **Hair Midtones** | `#5C4C35` | Muted dirty-bronde mid-lengths |
| **Hair Wave Tips** | `#96815C` | Soft honey-ash balayage tips; Marschner `R` + `TRT` + `TT` rim, Two-Pass Alpha Core (`alphaTest: 0.62`) + Halo (`transparent: true, depthWrite: false`) |
| **Skin Lit Albedo** | `#B88A66` | Warm olive-tan Leonida Keys tone; dermal roughness `0.40–0.65`, subtle T-zone sebum micro-lobe |
| **Skin SSS Terminator** | `#8E4932` | Red-shifted RGB wrap scattering across shadow terminator |
| **Iris (Espresso)** | `#332016` | Deep warm chestnut/espresso-brown recessed concave iris + velvety `#030305` sealed pupil + clear watery corneal dome (`IOR 1.376`, `AdditiveBlending`) |
| **Brows & Upper Liner** | `#1E1510` | Cleanly arched, defined dark espresso brows (3D tapered strands with medial feathering) + crisp dark upper-lash line |
| **Lips (Satin)** | `#9E4B42` | Warm coral-rose satin with soft moist inner-lip sheen |
| **Key Lento Tank Top** | `#8A9C96` | Pale seafoam-white cotton scoop-neck tank (thin dark shoulder strap accent, weave normal + fold AO) |
| **Jewelry Accent** | `#C4A04E` | 3-tier delicate layered gold necklaces with vertical bar pendant |

---

## 4. Rigging & Facial Acting Spec
- **Real 8-Bone glTF 2.0 Armature (`Nikki_Rig`):**
  - `spine_chest` (grounded torso) → `clavicle_L / R` + `neck_01` (C7 posterior) → `neck_02` (C4) → `head` (C1 Occipital, level with earlobes) → `eye_L / R`.
  - **Tank top pairing:** Skinned strictly to `spine_chest` + `clavicle_L / R` (zero neck/head weight) so her neckline stays 100% locked to her shoulders during 38°+ neck turns.
  - **SCM Muscle Tension:** Opposite-side Sternocleidomastoid ridge subtly pops on yaw; front throat preserves volume on downward pitch.
- **Acting & Timing Rules:**
  - **Eyes Lead the Head (120 ms):** Saccades snap to the new 3D attention target before the cervical spine begins rotating.
  - **Blink-on-Head-Turn:** Natural asymmetric blink (60 ms close → 25 ms hold → 135 ms slow open + Bell's upward roll + cornea specular seal) triggered on major gaze shifts.
  - **Signature Contrast:** Warm flirtatious lure (`AU6 + AU12`) abruptly dropping `AU6` into a cold, wide-eyed hollow stare (`AU5 + AU12` + dilated pupils).

---

## 5. Canon Story Card Lines (GTA Wiki)
- *"What's up Jason? Why don't you like me?"*
- *"Who are you with? ... You're lying."*
- *"It's the prison wife!"*
- *"I wanted to light his house on fire so many times, but I couldn't, I loved him too much!"*
- *"If you weren't so hot I'd chop all your fingers off so you'd go crazy and no girl would ever want you again."*
- *"Don't look in the kitchen sink pipe."*
