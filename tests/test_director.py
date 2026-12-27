"""
Automated Verification Suite for Cursed Phone Director v2.0
Verifies:
  1. 100% pure-Python stdlib import & v2.0 12D ML inference (zero runtime third-party deps)
  2. Directory scanner, pure-Python MP4 mvhd duration parser & `.depth/*_geo.mp4` sidecar auto-pairing
  3. Zero-Repeat Guarantee across 500 consecutive ML-directed episodes (500 / 500 unique!)
     across all 10 GPU blend modes, 8 cinema LUTs, and 6 3D deferred lighting rigs
  4. Progressive Act I -> Act V narrative dread & lighting ramp (strictly moderately cursed <= 0.80)
  5. Chat-first dominance: live chat snaps active haunts cleanly back to HOLD_CHAT
  6. Live HTTP server, /favicon.ico 204, /api/* endpoints & 206 Partial Content video + geo streaming
"""

import json
import sys
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cursed_phone_director as cpd  # noqa: E402


class TestCursedPhoneDirectorV2(unittest.TestCase):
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
            if c.get("has_geo"):
                geo_found += 1
        self.assertEqual(geo_found, len(clips), f"Expected all {len(clips)} clips to have Normal+Depth sidecars")

    def test_02_ml_v2_policy_and_12d_lighting_outputs(self):
        eng = cpd.StoryDirectorEngine(self.lib, {"idle_seconds": 20, "story_minutes": 120, "max_haunt_share": 22})
        active_chat_feats = [0.25, 0.25, 0.90, 0.05, 0.05, 0.40, 1.0, 0.1, 0.9, 0.0, 0.5, 0.0]
        act_name, probs, aes = eng.policy.predict(active_chat_feats)
        self.assertEqual(act_name, "HOLD_CHAT", f"Active chat should HOLD_CHAT, got {act_name} ({probs})")
        self.assertEqual(len(aes), 12, "Expected 12 continuous v2 graphics/lighting outputs")
        for key in ("relight_strength", "godray_intensity", "flow_warp", "halation_bloom"):
            self.assertIn(key, aes)

        quiet_late_feats = [0.85, 1.0, 0.02, 1.45, 0.08, 0.85, 1.4, 0.6, 0.95, 1.0, 0.9, 0.6]
        act_late, probs_late, aes_late = eng.policy.predict(quiet_late_feats)
        self.assertIn(act_late, ("MODERATE_HAUNT", "STORY_CLIMAX"), f"Expected escalation, got {act_late} ({probs_late})")
        self.assertGreater(aes_late["dread_level"], aes["dread_level"])
        self.assertGreater(aes_late["relight_strength"], aes["relight_strength"])
        self.assertLessEqual(aes_late["dread_level"], 0.80)

    def test_03_zero_repeats_across_500_episodes_and_act_ramp(self):
        eng = cpd.StoryDirectorEngine(self.lib, {"idle_seconds": 15, "story_minutes": 120, "max_haunt_share": 25})
        sigs = set()
        blends_seen, luts_seen, rigs_seen = set(), set(), set()
        act_dreads = {a: [] for a in range(1, 6)}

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

        self.assertEqual(len(sigs), 500, f"Expected 500/500 unique animations, got {len(sigs)}")
        self.assertEqual(len(blends_seen), 10, "All 10 GPU blend modes should be exercised")
        self.assertEqual(len(luts_seen), 8, "All 8 cinema LUT grades should be exercised")
        self.assertEqual(len(rigs_seen), 6, "All 6 deferred 3D lighting rigs should be exercised")
        avg_a1 = sum(act_dreads[1]) / len(act_dreads[1])
        avg_a5 = sum(act_dreads[5]) / len(act_dreads[5])
        self.assertGreater(avg_a5, avg_a1 + 0.15)

    def test_04_live_chat_snaps_back_immediately(self):
        eng = cpd.StoryDirectorEngine(self.lib, {"idle_seconds": 15, "story_minutes": 120, "max_haunt_share": 22})
        eng.trigger_manual_episode("MODERATE_HAUNT")
        self.assertEqual(eng.get_state()["mode"], "MODERATE_HAUNT")

        res = eng.record_chat_message("PredViewer42", "yo what was that behind the door")
        self.assertTrue(res["snapped_to_chat"])
        self.assertEqual(eng.get_state()["mode"], "HOLD_CHAT")
        self.assertIn("PredViewer42", eng.get_state()["recent_viewers"])

    def test_05_http_server_favicon_and_geo_range_streaming(self):
        eng = cpd.StoryDirectorEngine(self.lib, {"idle_seconds": 20, "story_minutes": 120, "max_haunt_share": 22})
        srv = cpd.DirectorServer(self.lib, eng, port=17966)
        srv.start()
        try:
            with urllib.request.urlopen("http://127.0.0.1:17966/", timeout=3) as r:
                html = r.read().decode("utf-8")
                self.assertEqual(r.status, 200)
                self.assertIn("FS_FLOW", html)
                self.assertIn("acesFilm", html)
                self.assertIn("rainLayer", html)

            with urllib.request.urlopen("http://127.0.0.1:17966/favicon.ico", timeout=3) as r:
                self.assertEqual(r.status, 204)

            req = urllib.request.Request(
                "http://127.0.0.1:17966/api/next",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as r:
                st = json.loads(r.read().decode("utf-8"))
                ep = st["episode"]
                self.assertIsNotNone(ep)
                vid_url = "http://127.0.0.1:17966" + ep["deck_a"]["url"]
                geo_url = "http://127.0.0.1:17966" + ep["deck_a"]["geo_url"]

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
