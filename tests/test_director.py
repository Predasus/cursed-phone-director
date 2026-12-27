"""
Automated Verification Suite for Cursed Phone Director v3.0 (Live Horror FX Suite)
Verifies:
  1. 100% pure-Python stdlib import & v3.0 16D ML inference (zero runtime third-party deps)
  2. Directory scanner, pure-Python MP4 mvhd duration parser & `.depth/*_geo.mp4` sidecar auto-pairing
  3. Zero-Repeat Guarantee across 500 consecutive ML-directed episodes (500 / 500 unique!)
     across all 10 GPU blend modes, 8 grounded LUTs, 6 practical 3D lighting rigs & 5 Story Acts
  4. Progressive Act I -> Act V narrative dread & lighting ramp (strictly moderately cursed <= 0.80)
     + v3.0 editorial cadence: gate weave / VHS (Act III-V) / 12-8 fps shutter-drag / 2-frame
       subliminal flash inserts (Act IV-V peaks only)
  5. Uncanny clip gating: any clip named '*uncanny*' is strictly excluded from Act I-III and
     unlocked (and favored) in Act IV-V
  6. Live chat-first dominance: live chat snaps active haunts cleanly back to HOLD_CHAT
  7. Live HTTP server: /favicon.ico 204, /api/* endpoints, 206 Partial Content video + geo
     streaming and the v3.0 Live FX Rack (/api/fx GET/POST/catalog/clamping/pulse/reset)
"""

import json
import shutil
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cursed_phone_director as cpd  # noqa: E402


def _post_json(url, payload):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=3) as r:
        return json.loads(r.read().decode("utf-8"))


def _get_json(url):
    with urllib.request.urlopen(url, timeout=3) as r:
        return json.loads(r.read().decode("utf-8"))


class TestCursedPhoneDirectorV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clips_dir = ROOT / "clips"
        cls.lib = cpd.MediaLibrary(str(cls.clips_dir))

    def test_01_media_directory_durations_and_geo_sidecars(self):
        clips = self.lib.snapshot()
        self.assertGreaterEqual(len(clips), 10, "Expected at least 10 bundled clips")
        geo_found = 0
        for c in clips:
            self.assertGreater(c["duration"], 1.0, f"Invalid duration for {c['name']}")
            self.assertGreaterEqual(c["dread"], 0.1)
            self.assertLessEqual(c["dread"], 0.95)
            self.assertEqual(len(c["vec"]), 6)
            self.assertIn("uncanny", c)
            self.assertFalse(c["uncanny"], "Bundled clip pack should not contain uncanny-tagged clips")
            self.assertEqual(c["min_act"], 1)
            if c.get("has_geo"):
                geo_found += 1
        self.assertEqual(geo_found, len(clips), f"Expected all {len(clips)} clips to have Normal+Depth sidecars")

    def test_02_ml_v3_policy_and_16d_lighting_outputs(self):
        self.assertEqual(cpd.__version__, "3.0.0")
        self.assertEqual(cpd.EMBEDDED_ML_MODEL["version"], "3.0.0")
        self.assertEqual(len(cpd.EMBEDDED_ML_MODEL["params"]), 16)

        eng = cpd.StoryDirectorEngine(self.lib, {"idle_seconds": 20, "story_minutes": 120, "max_haunt_share": 22})
        self.assertEqual(eng.policy.model["version"], "3.0.0")
        self.assertEqual(len(eng.policy.params), 16)

        active_chat_feats = [0.25, 0.25, 0.90, 0.05, 0.05, 0.40, 1.0, 0.1, 0.9, 0.0, 0.5, 0.0]
        act_name, probs, aes = eng.policy.predict(active_chat_feats)
        self.assertEqual(act_name, "HOLD_CHAT", f"Active chat should HOLD_CHAT, got {act_name} ({probs})")
        self.assertEqual(len(aes), 16, "Expected 16 continuous v3 graphics / film / lighting outputs")
        for key in ("relight_strength", "godray_intensity", "flow_warp", "halation_bloom",
                    "weave_strength", "vhs_tracking", "shadow_crush", "skin_preserve"):
            self.assertIn(key, aes)

        quiet_late_feats = [0.85, 1.0, 0.02, 1.45, 0.08, 0.85, 1.4, 0.6, 0.95, 1.0, 0.9, 0.6]
        act_late, probs_late, aes_late = eng.policy.predict(quiet_late_feats)
        self.assertIn(act_late, ("MODERATE_HAUNT", "STORY_CLIMAX"), f"Expected escalation, got {act_late} ({probs_late})")
        self.assertGreater(aes_late["dread_level"], aes["dread_level"])
        self.assertGreater(aes_late["relight_strength"], aes["relight_strength"])
        self.assertLessEqual(aes_late["dread_level"], 0.80)
        self.assertGreaterEqual(aes_late["skin_preserve"], 0.25)
        self.assertLessEqual(aes_late["skin_preserve"], 0.92)
        self.assertGreaterEqual(aes_late["weave_strength"], 0.0)
        self.assertLessEqual(aes_late["weave_strength"], 0.85)

    def test_03_zero_repeats_across_500_episodes_and_act_ramp(self):
        eng = cpd.StoryDirectorEngine(self.lib, {"idle_seconds": 15, "story_minutes": 120, "max_haunt_share": 25})
        sigs = set()
        blends_seen, luts_seen, rigs_seen = set(), set(), set()
        act_dreads = {a: [] for a in range(1, 6)}
        peak_events = {"act4_5_shutter": 0, "act4_5_subliminal": 0, "early_shutter": 0}

        for i in range(500):
            act_num = (i // 100) + 1
            eng.set_act(act_num)
            st = eng.trigger_manual_episode("MODERATE_HAUNT")
            ep = st["episode"]
            self.assertIsNotNone(ep)
            sigs.add(ep["signature"])
            blends_seen.add(ep["blend"]["mode"])
            luts_seen.add(ep["blend"]["lut"])
            rigs_seen.add(ep["lighting"]["rig"])
            act_dreads[act_num].append(ep["fx"]["dread"])
            self.assertNotEqual(ep["deck_a"]["id"], ep["deck_b"]["id"])

            # v3.0 editing / film pipeline contract
            ed = ep["editing"]
            self.assertIn("weave", ed)
            self.assertIn("vhs", ed)
            self.assertIn("shutter", ed)
            self.assertIn("subliminal", ed)
            self.assertGreaterEqual(ed["weave"], 0.0)
            if act_num <= 2:
                self.assertEqual(ed["vhs"], 0.0, "VHS tracking must be gated to Act III-V")
            if act_num <= 3:
                self.assertIsNone(ed["shutter"], "Shutter-drag must be gated to Act IV-V")
                self.assertIsNone(ed["subliminal"], "Subliminal flash must be gated to Act IV-V")
            if ed["shutter"] is not None:
                self.assertIn(ed["shutter"]["fps"], (8, 12))
                self.assertGreaterEqual(ed["shutter"]["start"], 1.0)
                self.assertLessEqual(ed["shutter"]["start"] + ed["shutter"]["len"], ep["duration_sec"] + 0.01)
                if act_num >= 4:
                    peak_events["act4_5_shutter"] += 1
                else:
                    peak_events["early_shutter"] += 1
            if ed["subliminal"] is not None:
                self.assertEqual(ed["subliminal"]["frames"], 2, "Subliminal insert must be exactly 2 frames")
                self.assertGreater(ed["subliminal"]["t"], 1.5)
                self.assertLess(ed["subliminal"]["t"], ep["duration_sec"])
                if act_num >= 4:
                    peak_events["act4_5_subliminal"] += 1

            lt = ep["lighting"]
            for key in ("flicker", "mono", "chatlight", "slit", "crush", "skin"):
                self.assertIn(key, lt)

        self.assertEqual(len(sigs), 500, f"Expected 500/500 unique animations, got {len(sigs)}")
        self.assertEqual(len(blends_seen), 10, "All 10 GPU blend modes should be exercised")
        self.assertEqual(len(luts_seen), 8, "All 8 grounded cinema LUT grades should be exercised")
        self.assertEqual(len(rigs_seen), 6, "All 6 practical 3D lighting rigs should be exercised")
        self.assertEqual(rigs_seen, {r["id"] for r in cpd.LIGHT_RIGS})
        self.assertEqual(peak_events["early_shutter"], 0)
        self.assertGreater(peak_events["act4_5_shutter"], 20, "Act IV-V peaks should exercise shutter-drag often")
        self.assertGreater(peak_events["act4_5_subliminal"], 15, "Act IV-V peaks should exercise 2-frame flashes")

        avg_a1 = sum(act_dreads[1]) / len(act_dreads[1])
        avg_a5 = sum(act_dreads[5]) / len(act_dreads[5])
        self.assertGreater(avg_a5, avg_a1 + 0.15)

    def test_04_climax_always_gets_full_editorial_cadence(self):
        eng = cpd.StoryDirectorEngine(self.lib, {"idle_seconds": 15, "story_minutes": 120, "max_haunt_share": 30})
        # Act IV-V STORY_CLIMAX: always a shutter-drag window AND a single 2-frame subliminal flash
        for act_num in (4, 5):
            eng.set_act(act_num)
            for _ in range(25):
                ep = eng.trigger_manual_episode("STORY_CLIMAX")["episode"]
                ed = ep["editing"]
                self.assertIsNotNone(ed["shutter"], "Act IV-V climax must include a shutter-drag window")
                self.assertIsNotNone(ed["subliminal"], "Act IV-V climax must include a 2-frame subliminal flash")
                self.assertEqual(ed["subliminal"]["frames"], 2)
                self.assertGreater(ed["vhs"], 0.0)
        # Act I-III STORY_CLIMAX: no shutter-drag / subliminal flash (never in early acts)
        for act_num in (1, 2, 3):
            eng.set_act(act_num)
            for _ in range(15):
                ep = eng.trigger_manual_episode("STORY_CLIMAX")["episode"]
                self.assertIsNone(ep["editing"]["shutter"])
                self.assertIsNone(ep["editing"]["subliminal"])
                if act_num <= 2:
                    self.assertEqual(ep["editing"]["vhs"], 0.0)

    def test_05_uncanny_clips_strictly_gated_to_act_iv_v(self):
        tmp = tempfile.mkdtemp(prefix="cpd_uncanny_")
        try:
            for name in ("01_normal_face.mp4", "02_normal_hall.mp4", "09_uncanny_doll.mp4", "10_uncanny_stare.mp4"):
                (Path(tmp) / name).write_bytes(b"\x00" * 64)
            lib = cpd.MediaLibrary(tmp)
            clips = lib.snapshot()
            self.assertEqual(len(clips), 4)
            unc = [c for c in clips if c["uncanny"]]
            self.assertEqual(len(unc), 2)
            for c in unc:
                self.assertEqual(c["min_act"], 4)
                self.assertGreaterEqual(c["dread"], 0.55)

            eng = cpd.StoryDirectorEngine(lib, {"idle_seconds": 15, "story_minutes": 120, "max_haunt_share": 30})
            for act_num in (1, 2, 3):
                eng.set_act(act_num)
                for _ in range(40):
                    ep = eng.trigger_manual_episode("MODERATE_HAUNT")["episode"]
                    self.assertNotIn("uncanny", ep["deck_a"]["name"].lower(), f"uncanny leaked into Act {act_num}")
                    self.assertNotIn("uncanny", ep["deck_b"]["name"].lower(), f"uncanny leaked into Act {act_num}")
                    self.assertFalse(ep["editing"]["uncanny_clip"])

            seen_uncanny = 0
            for act_num in (4, 5):
                eng.set_act(act_num)
                for _ in range(40):
                    ep = eng.trigger_manual_episode("MODERATE_HAUNT")["episode"]
                    has_unc = ("uncanny" in ep["deck_a"]["name"].lower()) or ("uncanny" in ep["deck_b"]["name"].lower())
                    self.assertEqual(has_unc, ep["editing"]["uncanny_clip"])
                    if has_unc:
                        seen_uncanny += 1
            self.assertGreater(seen_uncanny, 8, "Uncanny clips should be favored during Act IV-V peaks")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_06_live_chat_snaps_back_immediately(self):
        eng = cpd.StoryDirectorEngine(self.lib, {"idle_seconds": 15, "story_minutes": 120, "max_haunt_share": 22})
        eng.trigger_manual_episode("MODERATE_HAUNT")
        self.assertEqual(eng.get_state()["mode"], "MODERATE_HAUNT")

        res = eng.record_chat_message("PredViewer42", "yo what was that behind the door")
        self.assertTrue(res["snapped_to_chat"])
        self.assertEqual(eng.get_state()["mode"], "HOLD_CHAT")
        self.assertIn("PredViewer42", eng.get_state()["recent_viewers"])

    def test_07_http_server_favicon_geo_streaming_and_live_fx_rack(self):
        eng = cpd.StoryDirectorEngine(self.lib, {"idle_seconds": 20, "story_minutes": 120, "max_haunt_share": 22})
        srv = cpd.DirectorServer(self.lib, eng, port=17966)
        srv.start()
        base = "http://127.0.0.1:17966"
        try:
            # Overlay HTML v3.0 shader + runtime markers
            with urllib.request.urlopen(base + "/", timeout=3) as r:
                html = r.read().decode("utf-8")
                self.assertEqual(r.status, 200)
                for marker in ("FS_FLOW", "FS_RELIGHT", "FS_MASTER", "acesFilm", "rainLayer", "rgb2yiq",
                               "yiq2rgb", "uFlashTex", "uWeave", "uVhs", "uFlicker", "uChatlight",
                               "pollLiveFx", "getLiveFx", "__directorOverlay"):
                    self.assertIn(marker, html, f"Overlay HTML missing v3.0 marker: {marker}")

            # Control console v3.0 + Live FX Rack UI
            with urllib.request.urlopen(base + "/control", timeout=3) as r:
                ctrl = r.read().decode("utf-8")
                self.assertEqual(r.status, 200)
                for marker in ("Live FX Rack", "fxNumGrid", "fxSelGrid", "/api/fx", "fire_flash", "Gate Weave", "VHS Tracking"):
                    self.assertIn(marker, ctrl, f"Control console missing v3.0 marker: {marker}")

            with urllib.request.urlopen(base + "/favicon.ico", timeout=3) as r:
                self.assertEqual(r.status, 204)

            # Live FX Rack catalog & defaults
            fx0 = _get_json(base + "/api/fx")
            self.assertEqual(len(fx0["catalog"]["luts"]), 8)
            self.assertEqual(len(fx0["catalog"]["rigs"]), 6)
            self.assertEqual(len(fx0["catalog"]["blends"]), 10)
            self.assertEqual(fx0["fx"]["lut"], "auto")
            self.assertEqual(fx0["fx"]["rig"], "auto")
            self.assertEqual(fx0["fx"]["shutter"], "auto")
            self.assertTrue(fx0["fx"]["subliminal"])
            for k in cpd.LIVE_FX_NUMERIC_KEYS:
                self.assertIsNone(fx0["fx"][k])
            self.assertEqual(fx0["pulse"], 0)

            # Pin live overrides
            fx1 = _post_json(base + "/api/fx", {
                "grain": 0.55, "vhs": 0.33, "weave": 0.4, "lut": "silver_bleach",
                "rig": "porch_ir_0317", "blend": "temporal_echo", "shutter": "12", "subliminal": False,
            })
            self.assertEqual(fx1["fx"]["grain"], 0.55)
            self.assertEqual(fx1["fx"]["vhs"], 0.33)
            self.assertEqual(fx1["fx"]["weave"], 0.4)
            self.assertEqual(fx1["fx"]["lut"], "silver_bleach")
            self.assertEqual(fx1["fx"]["rig"], "porch_ir_0317")
            self.assertEqual(fx1["fx"]["blend"], "temporal_echo")
            self.assertEqual(fx1["fx"]["shutter"], "12")
            self.assertFalse(fx1["fx"]["subliminal"])

            # Clamping + invalid enum rejection
            fx2 = _post_json(base + "/api/fx", {"grain": 2.5, "dread": -1.0, "lut": "not_a_lut", "rig": "nope"})
            self.assertEqual(fx2["fx"]["grain"], 1.0)
            self.assertEqual(fx2["fx"]["dread"], 0.0)
            self.assertEqual(fx2["fx"]["lut"], "silver_bleach")
            self.assertEqual(fx2["fx"]["rig"], "porch_ir_0317")

            # State reflects live overrides + v3 version
            st = _get_json(base + "/api/state")
            self.assertEqual(st["version"], "3.0.0")
            self.assertEqual(st["live_fx"]["grain"], 1.0)

            # Manual 2-frame subliminal flash pulse
            fx3 = _post_json(base + "/api/fx", {"fire_flash": True})
            self.assertEqual(fx3["pulse"], 1)
            self.assertEqual(_get_json(base + "/api/state")["fx_pulse"], 1)

            # Clear all overrides
            fx4 = _post_json(base + "/api/fx", {"reset": True})
            self.assertEqual(fx4["fx"]["lut"], "auto")
            self.assertEqual(fx4["fx"]["rig"], "auto")
            self.assertEqual(fx4["fx"]["shutter"], "auto")
            self.assertTrue(fx4["fx"]["subliminal"])
            for k in cpd.LIVE_FX_NUMERIC_KEYS:
                self.assertIsNone(fx4["fx"][k])

            # Trigger episode + HTTP 206 Range streaming for video & Normal+Depth sidecar
            st = _post_json(base + "/api/next", {})
            ep = st["episode"]
            self.assertIsNotNone(ep)
            self.assertIn("editing", ep)
            self.assertIn("crush", ep["lighting"])
            vid_url = base + ep["deck_a"]["url"]
            geo_url = base + ep["deck_a"]["geo_url"]
            for u in (vid_url, geo_url):
                r_req = urllib.request.Request(u, headers={"Range": "bytes=0-1023"})
                with urllib.request.urlopen(r_req, timeout=3) as r:
                    chunk = r.read()
                    self.assertEqual(r.status, 206)
                    self.assertEqual(len(chunk), 1024)
        finally:
            srv.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
