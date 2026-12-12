import os
import unittest
from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app
from backend.routers.analyze import object_detector, vqa_pipeline


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.photo = Image.new("RGB", (40, 30), "red")
        buffer = BytesIO()
        self.photo.save(buffer, "PNG")
        self.content = buffer.getvalue()

    def post(self, question="What color?", content=None):
        return self.client.post("/api/analyze", data={"question": question},
                                files={"image": ("test.png", self.content if content is None else content)})

    def test_dashboard(self):
        for url in ("/", "/style.css", "/script.js", "/api/health"):
            self.assertEqual(self.client.get(url).status_code, 200)

    def test_orientation(self):
        from backend.routers.analyze import read_image
        from fastapi import UploadFile

        exif = Image.Exif()
        exif[274] = 6  # Rotate 90 degrees clockwise.
        buffer = BytesIO()
        self.photo.save(buffer, "JPEG", exif=exif)
        buffer.seek(0)
        self.assertEqual(read_image(UploadFile(buffer)).size, (30, 40))

    def test_resize(self):
        from backend.routers.analyze import read_image
        from fastapi import UploadFile

        buffer = BytesIO()
        Image.new("L", (2400, 1200)).save(buffer, "PNG")
        buffer.seek(0)
        image = read_image(UploadFile(buffer))
        self.assertEqual(image.size, (1920, 960))
        self.assertEqual(image.mode, "RGB")

    def test_pixel_limit(self):
        buffer = BytesIO()
        Image.new("1", (5001, 4000)).save(buffer, "PNG")
        self.assertLess(len(buffer.getvalue()), 1024 * 1024)
        self.assertEqual(self.post(content=buffer.getvalue()).status_code, 413)

    def test_disguised_format(self):
        buffer = BytesIO()
        self.photo.save(buffer, "BMP")
        self.assertEqual(self.post(content=buffer.getvalue()).status_code, 400)

    @patch.object(object_detector, "detect_objects", return_value=(None, []))
    @patch.object(vqa_pipeline, "generate", return_value={"answer": "red"})
    def test_no_objects(self, generate, detect):
        result = self.post("  Color?  ").json()
        self.assertEqual(result["detected_objects"], [])
        self.assertNotIn("annotated_image", result)
        self.assertEqual(generate.call_args.args[1], "Color?")

    def test_retention(self):
        from backend.services.history_service import HistoryService

        service = HistoryService()
        session = None
        for index in range(105):
            session = service.add_entry(session, str(index), {"answer": "red"})
        questions = [item["question"] for item in service.get_history(session, 100)]
        self.assertEqual(questions, [str(i) for i in range(104, 4, -1)])

    def test_session_creation(self):
        from backend.services.history_service import HistoryService

        service = HistoryService()
        session = service.add_entry("unknown", "Color?", {"answer": "red"})
        self.assertNotEqual(session, "unknown")
        self.assertEqual(service.get_history("unknown", 10), [])
        self.assertEqual(len(service.get_history(session, 10)), 1)

    def test_validation(self):
        self.assertEqual(self.client.post("/api/analyze", data={"question": "test"}).status_code, 422)
        self.assertEqual(self.post("  ").status_code, 422)
        self.assertEqual(self.post("a" * 501).status_code, 422)
        self.assertEqual(self.post(content=b"bad").status_code, 400)
        self.assertEqual(self.post(content=b"x" * (10 * 1024**2 + 1)).status_code, 413)
        self.assertEqual(self.client.get("/api/history?limit=-1").status_code, 422)

    @patch.object(vqa_pipeline, "generate", side_effect=RuntimeError("offline"))
    def test_unavailable(self, generate):
        with self.assertLogs(level="ERROR"):
            self.assertEqual(self.post().status_code, 503)
        self.assertEqual(self.client.get("/api/history").json(), [])

    @patch.object(vqa_pipeline, "generate")
    @patch.object(object_detector, "detect_objects")
    def test_history_and_detection(self, detect, generate):
        generate.side_effect = lambda *_: dict(answer="red", confidence=.7,
            model="test", risk_level="Unassessed", inference_time_ms=5)
        detect.return_value = (self.photo, [{"label": "bus"}])
        response = self.post()
        self.assertIn("no-store", response.headers["cache-control"])
        self.assertIn("no-store", self.client.get("/api/history").headers["cache-control"])
        result = response.json()
        self.assertTrue(result["annotated_image"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(result["detected_objects"][0]["label"], "bus")
        detect.side_effect = RuntimeError()
        with self.assertLogs(level="ERROR"):
            self.assertIsNone(self.post("Second?").json()["detected_objects"])
        history = self.client.get("/api/history?limit=1").json()
        self.assertEqual([item["question"] for item in history], ["Second?"])
        self.assertNotIn("annotated_image", self.client.get("/api/history").json()[1])
        self.assertEqual(TestClient(app).get("/api/history").json(), [])

    @unittest.skipUnless(os.getenv("RUN_MODELS"), "requires BLIP and YOLO weights")
    def test_real_models(self):
        from ultralytics.utils import ASSETS
        response = self.post("What vehicle is in the picture?", (ASSETS / "bus.jpg").read_bytes())
        self.assertEqual(response.status_code, 200, response.text[:120])
        result = response.json()
        self.assertIn("bus", result["answer"].lower())
        self.assertIn("bus", [obj["label"] for obj in result["detected_objects"]])
        self.assertTrue(0 < result["confidence"] <= 1)
