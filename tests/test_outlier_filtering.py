"""Tests that every flag is an estimation method its OpenCV functions accept."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from opencv_utility import OpenCVOutlierFilteringFlag

_POINT_COUNT: int = 100
_OUTLIER_COUNT: int = 30
_THRESHOLD: float = 3.0

_FUNDAMENTAL_MATRIX_ONLY: list[OpenCVOutlierFilteringFlag] = [
    OpenCVOutlierFilteringFlag.SEVEN_POINT,
    OpenCVOutlierFilteringFlag.EIGHT_POINT,
]
_GENERAL_FLAGS: list[OpenCVOutlierFilteringFlag] = [
    flag for flag in OpenCVOutlierFilteringFlag if flag not in _FUNDAMENTAL_MATRIX_ONLY
]


@pytest.fixture
def homography() -> np.ndarray:
    return np.array([[1.1, 0.05, 20.0], [-0.03, 0.95, -10.0], [1e-5, 2e-5, 1.0]])


@pytest.fixture
def correspondences(homography: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return point pairs whose last ``_OUTLIER_COUNT`` pairs do not follow the homography.

    The outliers come last because PROSAC takes the pairs as sorted by quality.
    """
    generator = np.random.default_rng(0)
    origin = generator.uniform(0.0, 1000.0, (_POINT_COUNT, 2))
    projected = np.column_stack([origin, np.ones(_POINT_COUNT)]) @ homography.T
    destination = projected[:, :2] / projected[:, 2:]
    destination[-_OUTLIER_COUNT:] += generator.uniform(50.0, 200.0, (_OUTLIER_COUNT, 2))
    return origin, destination


@pytest.mark.parametrize("flag", _GENERAL_FLAGS, ids=[flag.name for flag in _GENERAL_FLAGS])
def test_cv2_flag_estimates_a_homography_despite_outliers(
    flag: OpenCVOutlierFilteringFlag,
    homography: np.ndarray,
    correspondences: tuple[np.ndarray, np.ndarray],
) -> None:
    origin, destination = correspondences
    estimated, mask = cv2.findHomography(origin, destination, flag.cv2_flag, _THRESHOLD)
    assert not mask[-_OUTLIER_COUNT:].any()
    corners = np.array([[[0.0, 0.0]], [[1000.0, 0.0]], [[0.0, 1000.0]], [[1000.0, 1000.0]]])
    np.testing.assert_allclose(
        cv2.perspectiveTransform(corners, estimated),
        cv2.perspectiveTransform(corners, homography),
        atol=_THRESHOLD,
    )


def test_magsac_is_the_same_method_for_every_estimator() -> None:
    flag = OpenCVOutlierFilteringFlag.MAGSAC
    assert flag.cv2_flag == cv2.USAC_MAGSAC
    assert flag.fundamental_matrix_flag == cv2.USAC_MAGSAC


@pytest.mark.parametrize(
    "flag", _FUNDAMENTAL_MATRIX_ONLY, ids=[flag.name for flag in _FUNDAMENTAL_MATRIX_ONLY]
)
def test_cv2_flag_rejects_fundamental_matrix_only_methods(
    flag: OpenCVOutlierFilteringFlag,
) -> None:
    with pytest.raises(ValueError, match="fundamental_matrix_flag"):
        _ = flag.cv2_flag
