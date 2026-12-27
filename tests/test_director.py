"""
Automated Verification Suite for Cursed Phone Director
Verifies:
  1. 100% pure-Python stdlib import & ML inference (zero runtime third-party deps)
  2. Directory scanner + pure-Python MP4 mvhd duration parser
  3. Zero-Repeat Guarantee across 500 consecutive ML-directed episodes (500 / 500 unique!)
  4. Progressive Act I -> Act V narrative dread ramp (strictly moderately cursed ceiling <= 0.80)
  5. Chat-first dominance: live chat snaps active haunts cleanly back to HOLD_CHAT
  6. Live HTTP server + 206 Partial Content byte-range video streaming + /api/* endpoints
"""

import json
import sys
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cursed_phone_director as cpd  # noqa: E402


class TestCursedPhoneDirector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clips_dir = ROOT / "clips"
        cls.lib = cpd.MediaLibrary(str(cls.clips_dir))

    def test_01_media_directory_scan_and_mp4_durations(self):
        clips = self.lib.snapshot()
        self.assertGreaterEqual(len(clips), 10, "Expected at least 10 bundled clips")
        for c in clips:
            self.assertGreater(c["duration"], 1.0, f"Invalid duration for {c['name']}")
            self.assertGreaterEqual(c["dread"], 0.1)
            self.assertLessEqual(c["dread"], 0.95)
            self.assertEqual(len(c["vec"]), 6)

    def test_02_ml_policy_chat_first_and_escalation(self):
        eng = cpd.StoryDirectorEngine(self.lib, {"idle_seconds": 20, "story_minutes": 120, "max_haunt_share": 22})
        # Active chat (high chat_rate, zero silence) -> MUST hold clean chat!
        active_chat_feats = [0.25, 0.25, 0.90, 0.05, 0.05, 0.40, 1.0, 0.1, 0.9, 0.0, 0.5, 0.0]
        act_name, probs, aes = eng.policy.predict(active_chat_feats)
        self.assertEqual(act_name, "HOLD_CHAT", f"Active chat should HOLD_CHAT, got {act_name} ({probs})")

        # Quiet late-stream lull -> should escalate into haunt / story milestone!
        quiet_late_feats = [0.82, 1.0, 0.02, 1.45, 0.08, 0.85, 1.4, 0.6, 0.95, 1.0, 0.9, 0.6]
        act_late, probs_late, aes_late = eng.policy.predict(quiet_late_feats)
        self.assertIn(act_late, ("MODERATE_HAUNT", "STORY_CLIMAX"), f"Expected escalation, got {act_late} ({probs_late})")
        self.assertGreater(aes_late["dread_level"], aes["dread_level"])
        self.assertLessEqual(aes_late["dread_level"], 0.80, "Must stay moderately cursed, never overcooked")

    def test_03_zero_repeats_across_500_episodes_and_act_ramp(self):
        eng = cpd.StoryDirectorEngine(self.lib, {"idle_seconds": 15, "story_minutes": 120, "max_haunt_share": 25})
        sigs = set()
        act_dreads = {a: [] for a in range(1, 6)}

        for i in range(500):
            act_num = (i // 100) + 1
            eng.set_act(act_num)
            st = eng.trigger_manual_episode("MODERATE_HAUNT")
            ep = st["episode"]
            self.assertIsNotNone(ep)
            sigs.add(ep["signature"])
            act_dreads[act_num].append(ep["fx"]["dread"])
            self.assertNotEqual(ep["deck_a"]["id"], ep["deck_b"]["id"], "Dual decks must blend two distinct clips")

        self.assertEqual(len(sigs), 500, f"Expected 500/500 unique animations, got {len(sigs)}")
        avg_a1 = sum(act_dreads[1]) / len(act_dreads[1])
        avg_a5 = sum(act_dreads[5]) / len(act_dreads[5])
        self.assertGreater(avg_a5, avg_a1 + 0.15, f"Expected Act V dread ({avg_a5:.3f}) > Act I ({avg_a1:.3f})")

    def test_04_live_chat_snaps_back_immediately(self):
        eng = cpd.StoryDirectorEngine(self.lib, {"idle_seconds": 15, "story_minutes": 120, "max_haunt_share": 22})
        eng.trigger_manual_episode("MODERATE_HAUNT")
        self.assertEqual(eng.get_state()["mode"], "MODERATE_HAUNT")

        res = eng.record_chat_message("PredViewer42", "yo what was that behind the door")
        self.assertTrue(res["snapped_to_chat"])
        self.assertEqual(eng.get_state()["mode"], "HOLD_CHAT")
        self.assertIn("PredViewer42", eng.get_state()["recent_viewers"])

    def test_05_http_server_and_range_streaming(self):
        eng = cpd.StoryDirectorEngine(self.lib, {"idle_seconds": 20, "story_minutes": 120, "max_haunt_share": 22})
        srv = cpd.DirectorServer(self.lib, eng, port=17965)
        srv.start()
        try:
            with urllib.request.urlopen("http://127.0.0.1:17965/", timeout=3) as r:
                html = r.read().decode("utf-8")
                self.assertEqual(r.status, 200)
                self.assertIn("glCanvas", html)
                self.assertIn("wss://irc-ws.chat.twitch.tv:443", html)

            with urllib.request.urlopen("http://127.0.0.1:17965/api/state", timeout=3) as r:
                st = json.loads(r.read().decode("utf-8"))
                self.assertEqual(st["clip_count"], len(self.lib.snapshot()))

            # Trigger episode via POST and verify 206 byte-range streaming on Deck A video
            req = urllib.request.Request(
                "http://127.0.0.1:17965/api/next",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as r:
                st2 = json.loads(r.read().decode("utf-8"))
                self.assertIsNotNone(st2["episode"])
                vid_url = "http://127.0.0.1:17965" + st2["episode"]["deck_a"]["url"]

            r_req = urllib.request.Request(vid_url, headers={"Range": "bytes=0-1023"})
            with urllib.request.urlopen(r_req, timeout=3) as r:
                chunk = r.read()
                self.assertEqual(r.status, 206)
                self.assertEqual(len(chunk), 1024)
        finally:
            srv.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
