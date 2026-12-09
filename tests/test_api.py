"""API tests use a fake detector; no model download or GPU is required."""

import io

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src import api


class FakeBoxes:
    def __len__(self):
        return 1

    def __init__(self):
        self.xyxy = FakeTensor([[1, 2, 20, 30]])
        self.conf = FakeTensor([0.91])
        self.cls = FakeTensor([0])


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class FakeResult:
    boxes = FakeBoxes()
    names = {0: "object"}

    def plot(self):
        return np.zeros((32, 32, 3), dtype=np.uint8)


class FakeModel:
    def predict(self, **kwargs):
        return [FakeResult()]


client = TestClient(api.app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_image_endpoint_returns_detections(monkeypatch):
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", image)
    assert success

    response = client.post(
        "/detect/image",
        files={"file": ("sample.jpg", io.BytesIO(encoded.tobytes()), "image/jpeg")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["detection_count"] == 1
    assert payload["detections"][0]["label"] == "object"
    assert payload["detections"][0]["confidence"] == 0.91
    assert payload["annotated_image_base64"]


def test_image_endpoint_rejects_invalid_file():
    response = client.post(
        "/detect/image",
        files={"file": ("not-image.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400


def test_image_endpoint_rejects_empty_file():
    response = client.post(
        "/detect/image",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert response.status_code == 400

class FakeVideoCapture:
    def __init__(self, path):
        self.frames = [np.zeros((32, 32, 3), dtype=np.uint8)]

    def isOpened(self):
        return True

    def get(self, prop):
        return 25.0

    def read(self):
        if self.frames:
            return True, self.frames.pop()
        return False, None

    def release(self):
        pass


class FakeVideoWriter:
    def __init__(self, path, *args):
        self.path = path

    def isOpened(self):
        return True

    def write(self, frame):
        pass

    def release(self):
        # A non-empty placeholder lets FileResponse exercise the response path.
        with open(self.path, "wb") as output:
            output.write(b"mock-mp4")


def test_video_endpoint_returns_mp4(monkeypatch):
    monkeypatch.setattr(api, "get_model", lambda: FakeModel())
    monkeypatch.setattr(api.cv2, "VideoCapture", FakeVideoCapture)
    monkeypatch.setattr(api.cv2, "VideoWriter", FakeVideoWriter)

    response = client.post(
        "/detect/video",
        files={"file": ("sample.mp4", io.BytesIO(b"mock-video"), "video/mp4")},
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "video/mp4"
    assert response.content == b"mock-mp4"
