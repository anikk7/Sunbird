"""Offline regression suite. Run with python -m unittest discover -s tests."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import json
import time

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

# All stores and caches are isolated, even if launched directly on a photographer's laptop.
_home = tempfile.TemporaryDirectory()
old_home = os.environ.get("HOME")
os.environ["HOME"] = _home.name
from kestrel import (
    autoedit,
    choices,
    cull,
    importer,
    photoio,
    pipeline,
    server,
    segment,
    taste,
    versions,
    wildlife,
)

if old_home:
    os.environ["HOME"] = old_home


def wait(job):
    limit = time.monotonic() + 120
    while job["status"] == "running" and time.monotonic() < limit:
        time.sleep(0.03)
    assert job["status"] == "done" and not job["errors"], job["errors"]
    return job


def metrics():
    return dict(
        area=0.011,
        sharp=1.25,
        acutance=5,
        focus_ratio=3,
        cut=False,
        eye_signal=0.4,
        clipped=0,
        subj_clipped=0,
        subj_y=0.4,
        mean_y=0.4,
        bg_busy=0.02,
        no_subject=False,
        emb=[1, 0],
        pose_emb=[1, 0],
        n_subjects=1,
    )


def items(n=3):
    return [dict(id=str(i), m=metrics(), timestamp=50 * i) for i in range(n)]


class Selection(unittest.TestCase):
    def test_pose_chain(self):
        group = items()
        for j, (b, angle) in enumerate(zip(group, [0, 0.31, 0.62])):
            b.update(burst=0, score=82 - 2 * j, flags=[])
            b["m"]["pose_emb"] = [float(np.cos(angle)), float(np.sin(angle))]
        cull.annotate_duplicates(group)
        self.assertEqual(group[2]["duplicates"], ["1"])
        self.assertEqual(cull.auto_select(group), ["0", "2"])

    def test_first_chance(self):
        batch = items(125)
        for b in batch:
            b["m"]["sharp"] = b["m"]["acutance"] = 0
        cull.score_batch(batch)
        self.assertEqual(len(cull.judge_tasks(batch, 0)), 125)
        self.assertEqual(len(cull.judge_tasks(batch, 3)), 3)
        self.assertTrue(all(b["tech"] < 25 for b in batch))

    def test_intents(self):
        for key, expected in [
            ("flight", "action"),
            ("interaction", "behaviour"),
            ("artistic", "environmental"),
            ("portrait", "portrait"),
        ]:
            self.assertEqual(cull.intent_for(metrics(), {"keeper_type": key}), expected)
        self.assertGreater(
            cull._heuristic_appeal(metrics(), [], "environmental")[1],
            cull._heuristic_appeal(metrics(), [], "portrait")[1],
        )

    def test_burst_strip_native_pixels(self):
        tile = np.random.default_rng(3).integers(0, 255, (420, 420, 3), dtype=np.uint8)
        with (
            patch.object(cull, "judge_view", return_value=tile),
            patch.object(cull, "head_crop", return_value=tile),
        ):
            strip = cull.burst_contact_strip(items(2), lambda b: b["id"])
        np.testing.assert_array_equal(strip[306:726, 8:428], tile)

    def test_analysis_completion(self):
        it = [dict(id="a", path="a", timestamp=1)]
        for enabled, provider in [(False, "auto"), (True, "off"), (True, "gemma")]:
            with (
                patch.object(server.scenes, "resolve", return_value=("animal", [])),
                patch.object(cull, "analyze", return_value=metrics()),
                patch.object(wildlife, "local_model", return_value=None),
                patch.object(cull, "judge_view", return_value=None),
                patch.object(cull, "head_crop", return_value=None),
                patch.object(
                    server.ai, "ask", return_value=({"keeper_type": "action", "moment": 9}, "gemma", None)
                ) as ask,
            ):
                result = wait(server.job(server.analyze(dict(items=it, ai=enabled, engine=provider))["job"]))
                self.assertIn("score", result["results"]["a"])
                self.assertEqual(ask.call_count, int(provider == "gemma"))
                if provider == "gemma":
                    self.assertEqual(result["results"]["a"]["intent"], "action")

    def test_finish_failure_is_not_success(self):
        j = importer.new_job("analyze", 0)
        importer.run_job(j, [], None, finish=lambda job: 1 / 0)
        for _ in range(100):
            if j["status"] != "running":
                break
            time.sleep(0.01)
        self.assertEqual(j["status"], "failed")


class Vision(unittest.TestCase):
    def test_geometry(self):
        data = {
            "animals": [
                {"box": [100, 500, 500, 700], "head": [200, 600], "eye": [-1, -1]},
                {"box": [1, 2, 3, 4]},
                {"box": [0, 0, 5, float("nan")]},
            ]
        }
        self.assertEqual(wildlife.normalize(data), [{"box": [0.5, 0.1, 0.7, 0.5], "head": [0.6, 0.2]}])

    def test_alternate_animal(self):
        mask = np.zeros((100, 100), np.float32)
        mask[20:40, 10:30] = 1
        tile = np.zeros((100, 100), np.float32)
        tile[28:72, 28:72] = 1
        with patch.object(segment, "_infer_raw", return_value=tile):
            adjusted = segment.grounded_mask(
                mask, np.zeros((200, 200, 3), np.uint8), [{"box": [0.65, 0.5, 0.85, 0.8]}]
            )
        self.assertTrue(adjusted[65, 75] > 0.5 and adjusted[30, 20] == 0)

    def test_long_tail_and_separate_perch(self):
        body = np.zeros((100, 100), np.float32)
        body[10:60, 40:60] = 1
        wide = body.copy()
        wide[55:94, 52:58] = 1
        wide[65:99, 39:47] = 1
        animal = {"box": [0.4, 0.1, 0.6, 0.6]}
        with patch.object(segment, "_infer_raw", return_value=wide[:, 30:70]):
            result = segment.grounded_mask(body, np.zeros((100, 100, 3), np.uint8), [animal])
        self.assertEqual(result[90, 55], 1)
        self.assertEqual(result[90, 42], 0)
        wide[60:65, :] = 0
        with patch.object(segment, "_infer_raw", return_value=wide[:, 30:70]):
            result = segment.grounded_mask(body, np.zeros((100, 100, 3), np.uint8), [animal])
        np.testing.assert_array_equal(result, body)

    def test_disputed_coordinates(self):
        result = choices.corrections({"eye": [0.8, 0.3]}, {"bbox": [0, 0, 0.2, 0.2]})
        self.assertEqual(result[0]["eye"], [0.8, 0.3])
        self.assertFalse(choices.corrections({"corrected_boxes": [[1, 0, 0, 1]]}, {}))

    def test_framing(self):
        a = dict(W=900, H=600, bbox=[0.35, 0.35, 0.6, 0.65], hard=np.zeros((30, 40), bool))
        a["hard"][12:18, 16:20] = True
        options = choices.candidates(a, dict(x=0.21, y=0.22, w=0.56, h=0.56))
        self.assertGreaterEqual(len(options), 3)
        self.assertIn(None, options)
        self.assertTrue(all(choices.safe_crop(a, c) for c in options))
        self.assertFalse(choices.safe_crop(a, dict(x=0.5, y=0.3, w=0.5, h=0.6)))

    def test_anonymous_original(self):
        images = [np.zeros((100, 100, 3), np.uint8)] * 4
        with (
            patch("random.SystemRandom.shuffle", lambda self, o: o.reverse()),
            patch.object(
                server.ai, "ask", return_value=({"winner": "A", "reason": "Natural"}, "codex", None)
            ),
        ):
            self.assertEqual(choices.vote(images, "", "codex", None, [])[0], 3)
        self.assertIsNone(choices.vote(images, "", "off", None, []))


class Workspace(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = str(Path(self.temp.name) / "bird.jpg")
        img = np.full((320, 480, 3), 70, np.uint8)
        img[85:230, 180:260] = [160, 110, 40]
        Image.fromarray(img).save(self.path)
        self.params = pipeline.defaults()
        self.params["exposure"] = 0.4
        self.recipe = {"params": self.params, "summary": {"engine": "off", "look_name": "Natural"}}
        self.client = TestClient(server.app)
        self.addCleanup(self.client.close)

    def test_scan_filters_preserve_pairs_and_library(self):
        folder = Path(self.temp.name)
        for name in ("one.NEF", "one.JPG", "two.Cr3", "three.ARW", "legacy.CR2", "small.NRW", "a.dng"):
            (folder / name).write_bytes(b"test")
        with patch.object(photoio, "read_exif", return_value={}):
            for camera, expected in [
                ("nikon", {"one.NEF", "small.NRW"}),
                ("canon", {"two.Cr3", "legacy.CR2"}),
                ("sony", {"three.ARW"}),
            ]:
                rows = importer.scan(str(folder), camera)
                raw = {r["name"] for r in rows if r["is_raw"]}
                self.assertEqual(raw, expected | {"a.dng"})
                if camera == "nikon":
                    self.assertTrue(next(r for r in rows if r["name"] == "one.NEF")["pair"].endswith(".JPG"))
                self.assertIn("bird.jpg", {r["name"] for r in rows})
            self.assertEqual(len(importer.list_folder(str(folder))), 7)

    def test_protect_files(self):
        tmp = Path(self.temp.name)
        dest = tmp / "copies"
        p = tmp / "sample.png"
        p.write_bytes(b"first")
        self.assertEqual(importer.copy_one(str(p), dest)[0], "copied")
        self.assertEqual(importer.copy_one(str(p), dest)[0], "skipped")
        p.write_bytes(b"other")
        self.assertEqual(importer.copy_one(str(p), dest)[0], "copied")
        self.assertEqual((dest / "sample.png").read_bytes(), b"first")
        with self.assertRaises(ValueError):
            importer.dest_folder(str(tmp), "{event}", "../../escape", None)
        with self.assertRaises(ValueError):
            server._exported_path(self.path, dest=self.temp.name)

    def test_first_launch(self):
        from kestrel import config

        with (
            patch.object(config, "SETTINGS_FILE", Path(self.temp.name) / "settings.json"),
            patch.object(server.ai, "ask", side_effect=AssertionError),
            patch.object(server.ai, "test_provider", side_effect=AssertionError),
            patch.object(server.ai, "_ollama_models", return_value=(True, [], None)),
        ):
            r = self.client.get("/api/status").json()
            self.assertFalse(r["settings"]["onboarded"])
            self.assertEqual(r["settings"]["recent_sources"], [])
            self.assertEqual(r["settings"]["architect_provider"], "off")
            self.assertFalse(r["ai"]["gemma"]["ok"])
            self.assertEqual(self.client.post("/api/settings", json={"camera": "bad"}).status_code, 422)
            self.client.post(
                "/api/settings", json={"subject_mode": "landscape", "camera": "sony", "onboarded": True}
            ).raise_for_status()
            saved = self.client.get("/api/status").json()["settings"]
            self.assertTrue(saved["onboarded"])
            self.assertEqual(saved["camera"], "sony")
            self.assertEqual(saved["subject_mode"], "landscape")

    def test_local_boundaries(self):
        self.assertEqual(
            self.client.post("/api/settings", json={}, headers={"origin": "https://example.org"}).status_code,
            403,
        )
        self.assertEqual(self.client.get("/api/status", headers={"host": "example.org"}).status_code, 400)
        self.assertEqual(self.client.get("/api/preview", params={"path": __file__}).status_code, 404)

    def test_landscape_and_portrait_no_wildlife(self):
        with (
            patch.object(segment, "subject_mask", side_effect=AssertionError),
            patch.object(wildlife, "locate", side_effect=AssertionError),
            patch.object(server.ai, "ask", side_effect=AssertionError),
            patch.object(server.scenes, "faces", return_value=[[0.4, 0.3, 0.6, 0.6]]),
        ):
            for mode in ("portrait", "landscape"):
                body = dict(path=self.path, engine="off", subject_mode=mode, auto_export=False)
                r = self.client.post("/api/autoedit", json=body)
                r.raise_for_status()
                params = r.json()["params"]
                self.assertEqual(params["_subject_mode"], mode)
                self.assertIsNone(params["crop"])
                self.assertEqual(
                    {m["type"] for m in params["masks"]}, {"radial"} if mode == "portrait" else {"linear"}
                )
                j = wait(
                    server.job(
                        server.analyze(
                            dict(items=[dict(id="f", path=self.path, timestamp=0)], subject_mode=mode)
                        )["job"]
                    )
                )
                entry = j["results"]["f"]
                self.assertEqual(entry["intent"], mode)
                self.assertNotIn("No subject", entry["flags"])
                self.assertFalse(entry["m"]["cut"])
                self.assertEqual(self.client.post("/api/auto/crop", json=body).json()["crop"], None)

    def test_landscape_auto_and_override(self):
        matte = np.zeros((320, 480), np.float32)
        matte[155:180, :] = 1
        with (
            patch.object(server.scenes, "faces", return_value=[]),
            patch.object(segment, "available", return_value=True),
            patch.object(segment, "subject_mask", return_value=matte),
        ):
            self.assertEqual(server.scenes.resolve(self.path, "auto")[0], "landscape")
            self.assertEqual(server.scenes.resolve(self.path, "bird")[0], "bird")
            matte[:] = 1
            self.assertEqual(server.scenes.resolve(self.path, "auto")[0], "animal")

    def test_new_modes_review_and_resume(self):
        self.assertNotEqual(
            versions.request_key(self.path, {"subject_mode": "portrait"}),
            versions.request_key(self.path, {"subject_mode": "landscape"}),
        )
        with patch.object(
            server.ai, "ask", return_value=({"exposure": 12, "reason": "tone"}, "codex", None)
        ) as ask:
            result = autoedit.auto_edit(
                self.path, subject_mode="landscape", engine="codex", reviewer_engine="gemini"
            )
            self.assertEqual([v.args[2] for v in ask.call_args_list], ["codex", "gemini"])
            self.assertLess(result["params"]["exposure"], 1.1)
        with patch.object(choices, "vote", return_value=(3, "gemini", "original")):
            result = autoedit.auto_edit(
                self.path, subject_mode="portrait", engine="off", reviewer_engine="gemini", compare=True
            )
            self.assertEqual(result["params"], pipeline.defaults())
            self.assertEqual(len(result["alternatives"]), 4)

    def test_named_provider_cannot_switch_services(self):
        with (
            patch.object(server.ai, "provider_installed", return_value=False),
            patch.object(server.ai, "frontier_failover_order", side_effect=AssertionError),
        ):
            self.assertIsNone(server.ai.ask("test", [], "codex")[0])

    def test_request_keys(self):
        key = versions.request_key(self.path, {})
        for option in [
            dict(look="natural"),
            dict(crop=False),
            dict(compare=True),
            dict(engine="codex"),
            dict(reviewer_engine="off"),
            dict(warmth="cool"),
        ]:
            self.assertNotEqual(key, versions.request_key(self.path, option))
        self.assertEqual(key, versions.request_key(self.path, dict(export_quality=70)))

    def test_reset_and_restore(self):
        versions.generated(self.path, self.recipe, "a")
        self.client.post(
            "/api/edit/save", json=dict(path=self.path, params=pipeline.defaults(), auto=None)
        ).raise_for_status()
        sc = photoio.read_sidecar(self.path)
        self.assertIsNone(sc["auto"])
        self.assertEqual(sc["source"], "reset")
        self.assertEqual(sc["generated"]["params"], self.params)
        self.assertEqual(versions.resume_mode(self.path, sc, "a", "", True, 92, 0), "protected")
        self.client.post("/api/edit/save", json=dict(path=self.path, params=self.params)).raise_for_status()
        self.assertEqual(photoio.read_sidecar(self.path)["source"], "generated")

    def test_preferences(self):
        other = str(Path(self.temp.name) / "new.jpg")
        Path(other).write_bytes(Path(self.path).read_bytes())
        self.params["contrast"] = 30
        taste.feedback(self.path, "prefer", self.params)
        self.assertFalse(taste.nearest(self.path))
        self.assertGreater(taste.adapt(pipeline.defaults(), taste.nearest(other))["contrast"], 0)
        taste.feedback(self.path, "reject", self.params)
        self.assertLess(taste.adapt(pipeline.defaults(), taste.nearest(other))["contrast"], 0)
        taste.feedback(self.path, "forget", self.params)
        self.assertFalse(taste.nearest(other))

    def test_resume_with_export_and_endpoint(self):
        body = dict(paths=[self.path], engine="off", reviewer_engine="off", resume=True, auto_export=True)

        def run():
            reply = self.client.post("/api/batch/autoedit", json=body)
            reply.raise_for_status()
            j = wait(server.job(reply.json()["job"]))
            self.client.get("/api/jobs/" + j["id"]).raise_for_status()
            return j

        with (
            patch.object(
                autoedit, "auto_edit", side_effect=lambda *a: json.loads(json.dumps(self.recipe))
            ) as fn,
            patch.object(segment, "subject_mask", return_value=np.ones((18, 24), np.float32)),
        ):
            self.assertEqual(run()["skipped"], 0)
            self.assertEqual(run()["skipped"], 1)
            body["export_long_edge"] = 220
            self.assertEqual(run()["results"][self.path]["status"], "exported_existing")
            self.assertEqual(fn.call_count, 1)
            out = Path(self.temp.name) / "Edited/bird.jpg"
            with Image.open(out) as img:
                self.assertEqual(img.width, 220)
            out.write_bytes(b"bad")
            self.assertEqual(run()["skipped"], 0)
            self.assertEqual(fn.call_count, 1)
            body["look"] = "moody"
            run()
            self.assertEqual(fn.call_count, 2)
            self.assertTrue(photoio.read_sidecar(self.path)["export"]["file"])

    def test_no_ai_calls_and_comparison(self):
        matte = np.zeros((320, 480), np.float32)
        matte[85:230, 180:260] = 1.0
        with (
            patch.object(segment, "subject_mask", return_value=matte),
            patch.object(autoedit.D, "depth_map", return_value=matte),
            patch.object(wildlife, "local_model", side_effect=AssertionError),
            patch.object(server.ai, "ask", side_effect=AssertionError),
        ):
            result = autoedit.auto_edit(self.path, engine="off", reviewer_engine="off", compare=True)
            self.assertEqual(result["summary"]["engine"], "off")
            json.dumps(result, allow_nan=False)
        with (
            patch.object(segment, "subject_mask", return_value=matte),
            patch.object(autoedit.D, "depth_map", return_value=matte),
            patch("random.SystemRandom.shuffle", lambda self, o: o.reverse()),
            patch.object(server.ai, "ask", return_value=({"winner": "A", "reason": "clean"}, "codex", None)),
        ):
            result = autoedit.auto_edit(self.path, engine="off", reviewer_engine="codex", compare=True)
            self.assertEqual(result["params"], pipeline.defaults())
            self.assertEqual(len(result["alternatives"]), 4)
            self.assertNotEqual(
                result["alternatives"][0]["params"]["tone_curve"],
                result["alternatives"][1]["params"]["tone_curve"],
            )

    def test_legacy_export_is_protected(self):
        self.assertEqual(versions.resume_mode(self.path, {}, "a", self.path, True, 92, 0), "protected")
        stale = {"params": pipeline.defaults(), "auto": {"look_name": "Legacy"}}
        self.assertEqual(versions.resume_mode(self.path, stale, "a", "", False, 92, 0), "protected")

    def test_automatic_localization_keeps_rgb_and_recipe(self):
        mask = np.zeros((320, 480), np.float32)
        mask[85:230, 180:260] = 1
        detection = [{"box": [0.37, 0.26, 0.55, 0.72], "head": [0.44, 0.3], "eye": [0.44, 0.31]}]
        with (
            patch.object(segment, "subject_mask", return_value=mask),
            patch.object(autoedit.D, "depth_map", return_value=mask),
        ):
            analysis = autoedit.analyze(self.path, detection)
            self.assertEqual(analysis["eye_auto"], [0.44, 0.31])
            self.assertTrue(analysis["hard"].any())
            plan = autoedit._algorithmic_plan(analysis, {})
            self.assertEqual(autoedit.plan_to_params(plan, analysis)["_animals"], detection)
            self.assertTrue(
                choices.safe_crop(analysis, autoedit.auto_crop(analysis, "left", analysis["head"]))
            )

    def test_frontier_correction_and_independent_review(self):
        mask = np.zeros((320, 480), np.float32)
        mask[85:230, 180:260] = 1.0
        with (
            patch.object(segment, "subject_mask", return_value=mask),
            patch.object(autoedit.D, "depth_map", return_value=mask),
        ):
            analysis = autoedit.analyze(self.path)
            plan = autoedit._algorithmic_plan(analysis, {})
            plan.update(corrected_boxes=[[0.36, 0.24, 0.56, 0.74]], eye=[0.41, 0.31], head=[0.41, 0.32])

            def reply(prompt, images, provider, schema, **kwargs):
                if provider == "codex":
                    self.assertEqual(len(images), 3)
                    return plan, provider, None
                self.assertEqual(provider, "gemini")
                if schema == server.prompts.EDITOR_REVIEW_SCHEMA:
                    return dict(keep_unchanged=True, verdict="OK", issues=[]), provider, None
                return dict(winner="A", reason="best"), provider, None

            with patch.object(server.ai, "ask", side_effect=reply):
                result = autoedit.auto_edit(self.path, engine="codex", reviewer_engine="gemini", detect=False)
            self.assertEqual(result["summary"]["review"]["provider"], "gemini")
            self.assertEqual(result["params"]["_animals"][0]["box"], [0.36, 0.24, 0.56, 0.74])

    def test_model_fallback_cache_separation(self):
        img = np.zeros((128, 200, 3), np.uint8)
        with patch.object(
            segment, "predict", side_effect=[np.zeros((128, 200)), np.ones((128, 200))]
        ) as model:
            for enabled in (False, True, True):
                with patch.object(segment, "available", return_value=enabled):
                    output = segment.subject_mask(self.path, preview=img, hires=img)
                    self.assertEqual(output.mean(), float(enabled))
            self.assertEqual(model.call_count, 2)

    def test_native_edge_and_depth_protection(self):
        m = np.zeros((240, 320), np.float32)
        m[50:190, 80:240] = 1
        d = np.full_like(m, 0.5)
        a = autoedit.D.depth_bg_mask(d, m)
        self.assertLess(float(a[m > 0.9].max()), 0.001)
        frame = np.full((240, 320, 3), 110, np.uint8)
        with patch.object(segment, "subject_mask", return_value=m):
            report = autoedit.inspect_native(self.path, {}, frame)
            self.assertEqual(report["status"], "inspected")
            self.assertEqual(report["edge_overshoot"], 0)

    def test_export_interruption_retains_recipe(self):
        body = dict(paths=[self.path], engine="off", auto_export=True, resume=True)
        with (
            patch.object(autoedit, "auto_edit", return_value=self.recipe),
            patch.object(server, "_export_photo", side_effect=OSError("disk full")),
            patch("traceback.print_exc"),
        ):
            job = server.job(server.batch_autoedit(body)["job"])
            for _ in range(200):
                if job["status"] != "running":
                    break
                time.sleep(0.01)
            self.assertIn("disk full", str(job["errors"]))
        sc = photoio.read_sidecar(self.path)
        self.assertEqual(sc["generated"]["params"], self.params)
        self.assertEqual(
            versions.resume_mode(
                self.path,
                sc,
                versions.request_key(self.path, body),
                Path(self.temp.name) / "missing.jpg",
                True,
                92,
                0,
            ),
            "export_only",
        )

    def test_feedback_endpoint(self):
        versions.generated(self.path, self.recipe, "a")
        body = {"path": self.path, "action": "publish"}
        self.client.post("/api/feedback", json=body).raise_for_status()
        self.assertEqual(photoio.read_sidecar(self.path)["feedback"], "publish")
        self.client.post("/api/feedback", json={**body, "action": "forget"}).raise_for_status()
        self.assertIsNone(photoio.read_sidecar(self.path)["feedback"])
