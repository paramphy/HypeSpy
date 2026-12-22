import numpy as np
import pytest

from hypespy.utils import load_roi_mask, mask_from_shapes, save_roi_mask


def test_mask_from_circle_rectangle_and_freeform():
    shapes = [
        {"type": "circle", "center": (4, 4), "radius": 2},
        {"type": "rectangle", "bounds": (7, 1, 9, 3)},
        {"type": "freeform", "vertices": [(1, 1), (3, 1), (2, 3)]},
    ]
    mask = mask_from_shapes((12, 12), shapes)
    assert mask.dtype == bool
    assert mask[4, 4]
    assert mask[2, 8]
    assert mask[2, 2]
    assert mask.sum() > 0


def test_saved_roi_round_trip_and_size_validation(tmp_path):
    mask = np.zeros((8, 9), dtype=bool)
    mask[2:6, 3:7] = True
    shapes = [{"type": "rectangle", "bounds": (3, 2, 6, 5)}]
    path = save_roi_mask(mask, tmp_path / "film-mask.npz", shapes=shapes, source_id="sample.hdr")

    loaded, metadata = load_roi_mask(path, expected_shape=(8, 9, 3))
    np.testing.assert_array_equal(loaded, mask)
    assert metadata["shapes"] == [{"type": "rectangle", "bounds": [3, 2, 6, 5]}]
    assert metadata["source_id"] == "sample.hdr"
    with pytest.raises(ValueError, match="does not match"):
        load_roi_mask(path, expected_shape=(7, 9))


def test_save_rejects_empty_mask(tmp_path):
    with pytest.raises(ValueError, match="non-empty"):
        save_roi_mask(np.zeros((3, 4), dtype=bool), tmp_path / "empty.npz")
