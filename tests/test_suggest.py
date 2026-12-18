"""Stage 12: a VLM's suggestion on each new object for the leader (maps/suggest.py), with a stand-in model."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image

from vlmbaseline.maps.suggest import near_text, parse, suggest


def test_suggestions_from_the_pictures(tmp_path):
    Image.new("RGB", (40, 30)).save(tmp_path / "O1.jpg")
    Image.new("RGB", (40, 30)).save(tmp_path / "O2.jpg")
    Image.new("RGB", (40, 30)).save(tmp_path / "O3.jpg")
    rows = [{"symbol": "O1", "label": "door", "center": [0, 0, 1], "size": [0.2, 0.1, 2.0]},
            {"symbol": "O2", "label": "light", "center": [5, 0, 2.6], "size": [0.4, 0.4, 0.1]},
            {"symbol": "O3", "label": "sign", "center": [9, 0, 1.5], "size": [0.3, 0.1, 0.3]},
            {"symbol": "O4", "label": "box", "center": [9, 9, 0.2], "size": [0.3, 0.3, 0.3]}]  # no picture
    base = [SimpleNamespace(label="door", center=np.array([1.2, 0, 1.0])), SimpleNamespace(label="plant", center=np.array([20, 0, 0]))]
    asked = []

    def gen(im, prompt):
        asked.append(prompt)
        if "'door'" in prompt:
            return '설명: {"label": "Door", "이름": "문", "넣기": false, "이유": "지도에 이미 있는 문과 같음"}'
        if "'light'" in prompt:
            return "모르겠습니다"
        raise RuntimeError("GPU 메모리 부족")

    out = suggest(rows, tmp_path, gen, base)
    assert out["O1"]["넣기"] is False and out["O1"]["label"] == "door" and out["O1"]["이름"] == "문"
    assert out["O2"]["error"] == "답을 읽지 못함" and "GPU" in out["O3"]["error"] and "O4" not in out
    # the prompt says what the map already has near it, and the box's size
    assert "door 1.2 m" in asked[0] and "plant" not in asked[0] and "폭이 0.3 m" in asked[0] and "높이 2.0 m" in asked[0]
    assert near_text(rows[2], base) == "없음"
    assert parse('{"label": "x", "넣기": "yes"}') is None  # 넣기 must be true or false
    json.dumps(out, ensure_ascii=False)
