import pandas as pd
import pytest

from ml import source_shape_reference_replay as replay


def test_payload_rejects_mutation(tmp_path):
    shape = tmp_path / "payload" / "source_shape"
    native = shape / "native"
    native.mkdir(parents=True)
    packet = shape / "shape.bin"
    native_hist = native / "src_0.hist"
    packet.write_bytes(b"existing packet")
    native_hist.write_bytes(b"existing source histogram")
    protocol = {"shape_metadata": {"artifact_sha256": {
        "shape.bin": replay.runner._sha(packet),
        "native/src_0.hist": replay.runner._sha(native_hist),
    }}}
    assert replay._verify_payload(tmp_path, protocol) == {"shapeDir": native, "shapePacket": packet}
    native_hist.write_bytes(b"modified")
    with pytest.raises(ValueError, match="frozen payload"):
        replay._verify_payload(tmp_path, protocol)


def test_cohort_rejects_mutated_geometry_and_score_ids(tmp_path):
    query = tmp_path / "west.csv"
    query.write_text("1,2,3,4\n5,6,7,8\n", encoding="utf-8")
    (tmp_path / "west.csv.ids.csv").write_text("qId,source_qId\n0,101\n1,102\n", encoding="utf-8")
    memberships = pd.DataFrame([[1, 2, 3, 4, "west"], [5, 6, 7, 8, "west"]], index=[101, 102],
                               columns=[*replay.GEOMETRY_COLUMNS, "region"])
    scores = pd.DataFrame({"seed": [0, 0, 1, 1], "source_qId": [101, 102, 101, 102]})
    assert replay._cohort(tmp_path, query, memberships, scores, "west").tolist() == [101, 102]
    with pytest.raises(ValueError, match="score IDs"):
        replay._cohort(tmp_path, query, memberships, scores.iloc[:3], "west")
    query.write_text("1,2,3,4\n5,6,7,9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="geometry differs"):
        replay._cohort(tmp_path, query, memberships, scores, "west")
