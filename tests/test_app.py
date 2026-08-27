import io
from pathlib import Path

import numpy as np

from app import ElmaCheckApp, PredictionSpec, normalize_joints, prediction_arrays


def test_normalize_flowmdm_axes():
    motion = np.zeros((22, 3, 40), dtype=np.float32)
    assert normalize_joints(motion).shape == (40, 22, 3)


def test_flowmdm_results(tmp_path: Path):
    path = tmp_path / "results.npy"
    np.save(path, {"motion": np.zeros((2, 22, 3, 50)), "text": ["a", "b"], "lengths": [30, 40]})
    motions, metadata = prediction_arrays(path)
    assert [motion.shape for motion in motions] == [(30, 22, 3), (40, 22, 3)]
    assert metadata["text"] == ["a", "b"]


def test_real_v4_cases_are_available(tmp_path: Path):
    service = ElmaCheckApp(
        Path("/mnt/nas4/shun/ELMA/v4"),
        Path("/mnt/nas4/shun/ELMA/ELMA_test_visualize/tracks"),
        [],
        upload_root=tmp_path / "uploads",
    )
    client = service.flask.test_client()
    bootstrap = client.get("/api/bootstrap")
    assert bootstrap.status_code == 200
    payload = bootstrap.get_json()
    assert len(payload["cases"]) == 9
    for case_id, case in payload["cases"].items():
        assert case["video_available"]
        assert case["segments"]
        motion = client.get(f"/api/motion/{case_id}/gt")
        assert motion.status_code == 200
        assert len(motion.get_json()["frames"]) > 0


def test_upload_prediction_for_current_case(tmp_path: Path):
    service = ElmaCheckApp(
        Path("/mnt/nas4/shun/ELMA/v4"),
        Path("/mnt/nas4/shun/ELMA/ELMA_test_visualize/tracks"),
        [],
        upload_root=tmp_path / "uploads",
    )
    buffer = io.BytesIO()
    np.save(buffer, {"motion": np.zeros((1, 22, 3, 20)), "text": ["test"], "lengths": [20]})
    buffer.seek(0)
    response = service.flask.test_client().post(
        "/api/prediction/C00003983",
        data={"label": "FlowMDM test", "file": (buffer, "results.npy")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    source = next(item for item in response.get_json()["case"]["sources"] if item["kind"] == "prediction")
    motion = service.flask.test_client().get(f"/api/motion/C00003983/{source['id']}")
    assert motion.status_code == 200
    assert len(motion.get_json()["frames"]) == 20
