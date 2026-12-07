"""Mask checks and box scoring. No simulator and no model."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyse_boxes import (
    frame_label,
    iou,
    question_kind,
    report,
    rescale_box,
    score_run,
)
from render_masks import dist_close, mask_box, px_close, step_mismatch


def test_pixel_and_distance_tolerances():
    assert px_close(150, 100)
    assert not px_close(151, 100)
    assert px_close(4200, 4000)
    assert not px_close(4201, 4000)
    assert dist_close(1.52, 1.50)
    assert not dist_close(1.53, 1.50)
    assert not dist_close(None, 1.0)
    assert step_mismatch({"target": {"px": 150, "dist": 1.50}}, {"target": {"px": 100, "dist": 1.50}}) is None
    assert step_mismatch({"target": {"px": 10, "dist": 9.0}}, {"target": {"px": 50, "dist": 9.0}}) is None
    reason = step_mismatch({"target": {"px": 151, "dist": 1.0}}, {"target": {"px": 100, "dist": 1.0}})
    assert reason.startswith("target px")


def test_mask_box_uses_the_mask_extent():
    mask = [[0, 0, 0], [0, 1, 1], [0, 0, 0]]
    pixels, box, edge = mask_box(mask, 3, 3)
    assert pixels == 2
    assert edge is True
    assert box[0] == 1000.0 / 3
    assert box[2] == 1000.0
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0
    scaled, flagged = rescale_box([0.1, 0.2, 0.3, 0.4])
    assert flagged and scaled == [100, 200, 300, 400]
    unchanged, plain = rescale_box([10, 20, 30, 40])
    assert plain is False and unchanged == [10, 20, 30, 40]


def test_labels_and_question_kinds():
    target = {"role": "target", "px": 200, "bbox_2d": [0, 0, 100, 100]}
    other = {"role": "d_open", "px": 200, "bbox_2d": [200, 200, 300, 300]}
    assert frame_label([[0, 0, 100, 100]], [target, other])[0] == "box on target"
    assert frame_label([[200, 200, 300, 300]], [target, other])[:2] == ("box on distractor", True)
    assert frame_label([[500, 500, 600, 600]], [target])[:2] == ("box elsewhere", True)
    partial, missed, best = frame_label([[0, 0, 100, 40]], [target])
    assert partial == "partial" and missed and 0.3 <= best < 0.5
    assert question_kind("What is the object in the red box?") == "identity"
    assert question_kind("Is the object in the red box clean or dirty?") == "state"
    assert question_kind("Is the object in the red box on the counter?") == "placement"
    assert question_kind("Is the object in the red box next to the toaster?") == "nearby"
    assert question_kind("How far is the object in the red box from the camera, in meters?") == "distance"
    assert question_kind("Is the object you described definitely a bowl, and not another object?") == "contrastive check"


def test_report_counts_recall_and_wrong_accepts(tmp_path):
    masks = {
        ("a", 1): {
            "id": "a", "step": 1, "type": "Mug", "n_same_type": 1,
            "target_px": 2000, "target_dist": 1.0, "target_edge": False,
            "instances": [{"role": "target", "px": 2000, "bbox_2d": [0, 0, 100, 100], "edge": False, "dist": 1.0}],
        },
        ("a", 2): {
            "id": "a", "step": 2, "type": "Mug", "n_same_type": 2,
            "target_px": 500, "target_dist": 2.0, "target_edge": True,
            "instances": [
                {"role": "target", "px": 500, "bbox_2d": [0, 0, 40, 40], "edge": True, "dist": 2.0},
                {"role": "other", "px": 80, "bbox_2d": [400, 400, 500, 500], "edge": False, "dist": 2.0},
            ],
        },
    }
    frames = [
        {
            "id": "a", "step": 1, "localize_status": "boxes", "accepted": True,
            "boxes": [[0.0, 0.0, 0.1, 0.1]], "localize_attempts": ["3d", "2d"],
            "questions": [{"question": "What is the object in the red box?"}],
        },
        {
            "id": "a", "step": 2, "localize_status": "boxes", "accepted": True,
            "boxes": [[400, 400, 500, 500]], "localize_attempts": ["2d"],
            "questions": [{"question": "Is the object in the red box on the counter?"}],
        },
        {"id": "a", "step": 3, "localize_status": "empty"},
    ]
    gated = {("a", 1): False}
    block = score_run("plus_c2_v3", frames, masks, gated)
    assert block["rescaled"] == 1
    assert block["missing"] == 0
    text = report([block], 1)
    assert "| box on target | 0 | 1 | 0 | 0 |" in text
    assert "Box path recall, positive frames with a box on the target: 1/1." in text
    assert "Gated recall on the same frames gated judged: 0/1." in text
    assert "Wrong-accept rate, box elsewhere: 0/0." in text
    assert "| contrastive check | 0 |" in text
    out = tmp_path / "box_analysis.md"
    out.write_text(text)
    assert "3D" in out.read_text()
    saved = tmp_path / "masks" / "a.jsonl"
    saved.parent.mkdir()
    saved.write_text(json.dumps(masks[("a", 1)]) + "\n")
