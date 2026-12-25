import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
import app


class Dashboard(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app.app)

    def test_local_scan(self):
        for name in ("logistic", "nb"):
            reply = self.client.post("/api/scan", json={"model": name, "text": "Bank access के लिए ओटीपी भेजें 123456"})
            self.assertEqual(reply.status_code, 200)
            self.assertEqual(reply.json()["model"], name)
            self.assertEqual(reply.json()["risk"], "high")
            self.assertNotIn("123456", reply.text)
            self.assertEqual(reply.headers["cache-control"], "no-store")

    def test_validation(self):
        for body in ({"text": ""}, {"text": "  "}, {"text": "x"*5001}, {"text": "private", "model": "other"}):
            response = self.client.post("/api/scan", json=body)
            self.assertEqual(response.status_code, 422)
            self.assertNotIn("private",response.text)

    def test_model_setup(self):
        with patch.object(app, "unavailable", return_value="Setup required"):
            r = self.client.post("/api/scan", json={"model":"qlora", "text":"Hello"})
            self.assertEqual(r.status_code, 503)
        with patch.object(app, "unavailable", return_value=None), patch.object(app, "_active", None), \
                patch.object(app, "load_adapter", return_value=app.baseline("nb")) as load:
            for _ in range(2):
                r = self.client.post("/api/scan", json={"model":"lora", "text":"Hello"})
                self.assertEqual(r.json()["model"], "lora")
            load.assert_called_once_with(app.BUILD / "finguard-lora.zip", "lora", local_only=True)

    def test_endpoints(self):
        self.assertEqual(self.client.get("/").status_code,200)
        self.assertEqual(self.client.get("/build/splits.json").status_code,404)
        self.assertEqual(self.client.get("/", headers={"host":"other.invalid"}).status_code,400)
        self.assertEqual(set(self.client.get("/api/models").json()),set(app.NAMES))
        data = self.client.get("/api/benchmarks").json()
        self.assertEqual(data["splits"]["test"]["lora"]["n"],7946)
