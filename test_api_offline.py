"""API tests with YOLO/PaddleOCR stubbed out: python -m unittest test_api_offline"""
import os, sys, types, unittest
import numpy as np, cv2

class _Boxes:
    def __init__(self, conf, xyxy): self.conf, self.xyxy = conf, xyxy
    def __len__(self): return len(self.conf)

class FakeYOLO:
    conf = [0.99]
    def __init__(self, *a, **k): pass
    def predict(self, img, **k):
        b = _Boxes(_T(self.conf), _T([[10, 10, 90, 40]] * len(self.conf)))
        return [types.SimpleNamespace(boxes=b)]
class _T(list):
    def argmax(self): return types.SimpleNamespace(item=lambda: max(range(len(self)), key=lambda i: self[i]))
    def __getitem__(self, i):
        v = list.__getitem__(self, i)
        return types.SimpleNamespace(item=lambda: v, tolist=lambda: v) if not isinstance(v, list) else types.SimpleNamespace(tolist=lambda: v)
class FakeOCR:
    result = {"rec_texts": ["AB1234", "MH12"], "rec_scores": [0.99, 0.99],
              "rec_polys": [[[0, 30], [80, 30], [80, 50], [0, 50]], [[20, 0], [60, 0], [60, 20], [20, 20]]]}
    def __init__(self, *a, **k): pass
    def predict(self, img): return [self.result]

sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=FakeYOLO)
sys.modules["paddleocr"] = types.SimpleNamespace(PaddleOCR=FakeOCR)
os.environ["USE_MOCK_DB"] = "true"
os.environ["ANPR_API_KEY"] = "k"
from fastapi.testclient import TestClient
from src import api

client = TestClient(api.app)
png = cv2.imencode(".png", np.zeros((60, 120, 3), np.uint8))[1].tobytes()

class T(unittest.TestCase):
    def scan(self, data=png, key="k"):
        return client.post("/api/anpr/scan", files={"image": ("p.png", data, "image/png")}, headers={"X-API-Key": key})

    def test_requires_key(self):
        self.assertEqual(self.scan(key="nope").status_code, 401)

    def test_two_row_plate_read_in_order(self):
        r = self.scan(); self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["plate"], "MH12AB1234")
        self.assertEqual(r.json()["status"], "STUDENT")  # mock DB, explicitly enabled

    def test_bad_image_is_400(self):
        self.assertEqual(self.scan(data=b"not an image").status_code, 400)

    def test_oversize_is_413(self):
        api.MAX_UPLOAD_BYTES = 100
        try: self.assertEqual(self.scan().status_code, 413)
        finally: api.MAX_UPLOAD_BYTES = 10 * 1024 * 1024

    def test_db_failure_needs_a_guard(self):
        api.USE_MOCK_DB = False
        os.environ["DB_HOST"] = "127.0.0.1"; os.environ["DB_PORT"] = "1"
        try: self.assertEqual(api.query_vehicle_status("MH12AB1234"), "MANUAL_VERIFICATION")
        finally: api.USE_MOCK_DB = True

if __name__ == "__main__":
    unittest.main()
