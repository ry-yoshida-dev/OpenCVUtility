"""Tests that every flag is an estimation method its OpenCV functions accept."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from opencv_utility import OpenCVOutlierFilteringFlag

_POINT_COUNT: int = 100
_OUTLIER_COUNT: int = 30
_THRESHOLD: float = 3.0
_ROTATION: np.ndarray = np.array([0.1, -0.2, 0.05])
_TRANSLATION: np.ndarray = np.array([0.5, -0.1, 0.3])

_FUNDAMENTAL_MATRIX_ONLY: list[OpenCVOutlierFilteringFlag] = [
    OpenCVOutlierFilteringFlag.SEVEN_POINT,
    OpenCVOutlierFilteringFlag.EIGHT_POINT,
]
_GENERAL_FLAGS: list[OpenCVOutlierFilteringFlag] = [
    flag for flag in OpenCVOutlierFilteringFlag if flag not in _FUNDAMENTAL_MATRIX_ONLY
]
# The methods each function accepts, as listed in the README of the flag package.
_AFFINE_FLAGS: list[OpenCVOutlierFilteringFlag] = [
    flag for flag in _GENERAL_FLAGS if flag is not OpenCVOutlierFilteringFlag.RHO
]
_PARTIAL_AFFINE_FLAGS: list[OpenCVOutlierFilteringFlag] = [
    OpenCVOutlierFilteringFlag.RANSAC,
    OpenCVOutlierFilteringFlag.LMEDS,
]
_PNP_FLAGS: list[OpenCVOutlierFilteringFlag] = [
    flag
    for flag in _GENERAL_FLAGS
    if flag is OpenCVOutlierFilteringFlag.MAGSAC or flag.name.startswith("USAC_")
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


def _affine_correspondences(affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return point pairs whose last ``_OUTLIER_COUNT`` pairs do not follow the affine matrix."""
    generator = np.random.default_rng(0)
    origin = generator.uniform(0.0, 1000.0, (_POINT_COUNT, 2))
    destination = origin @ affine[:, :2].T + affine[:, 2]
    destination[-_OUTLIER_COUNT:] += generator.uniform(50.0, 200.0, (_OUTLIER_COUNT, 2))
    return origin, destination


def _solve_pnp_ransac(
    flag: OpenCVOutlierFilteringFlag,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate the pose of points whose last ``_OUTLIER_COUNT`` projections are displaced."""
    generator = np.random.default_rng(0)
    camera_matrix = np.array([[1000.0, 0.0, 500.0], [0.0, 1000.0, 500.0], [0.0, 0.0, 1.0]])
    object_points = generator.uniform([-2.0, -2.0, 4.0], [2.0, 2.0, 8.0], (_POINT_COUNT, 3))
    projected, _ = cv2.projectPoints(object_points, _ROTATION, _TRANSLATION, camera_matrix, None)
    image_points: np.ndarray = np.asarray(projected, dtype=np.float64).reshape(-1, 2)
    image_points[-_OUTLIER_COUNT:] += generator.uniform(50.0, 200.0, (_OUTLIER_COUNT, 2))
    return cv2.solvePnPRansac(
        object_points,
        image_points,
        camera_matrix,
        None,
        reprojectionError=_THRESHOLD,
        flags=flag.cv2_flag,
    )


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


@pytest.mark.parametrize("flag", _GENERAL_FLAGS, ids=[flag.name for flag in _GENERAL_FLAGS])
def test_estimate_affine_2d_accepts_the_listed_methods(flag: OpenCVOutlierFilteringFlag) -> None:
    affine = np.array([[1.1, 0.05, 20.0], [-0.03, 0.95, -10.0]])
    origin, destination = _affine_correspondences(affine)
    if flag not in _AFFINE_FLAGS:
        with pytest.raises(cv2.error, match="robust estimation method"):
            cv2.estimateAffine2D(origin, destination, method=flag.cv2_flag)
        return
    estimated, mask = cv2.estimateAffine2D(
        origin, destination, method=flag.cv2_flag, ransacReprojThreshold=_THRESHOLD
    )
    assert not mask[-_OUTLIER_COUNT:].any()
    np.testing.assert_allclose(estimated, affine, atol=1e-3)


@pytest.mark.parametrize("flag", _GENERAL_FLAGS, ids=[flag.name for flag in _GENERAL_FLAGS])
def test_estimate_affine_partial_2d_accepts_the_listed_methods(
    flag: OpenCVOutlierFilteringFlag,
) -> None:
    similarity = np.array([[1.1, -0.05, 20.0], [0.05, 1.1, -10.0]])
    origin, destination = _affine_correspondences(similarity)
    if flag not in _PARTIAL_AFFINE_FLAGS:
        with pytest.raises(cv2.error, match="robust estimation method"):
            cv2.estimateAffinePartial2D(origin, destination, method=flag.cv2_flag)
        return
    estimated, mask = cv2.estimateAffinePartial2D(
        origin, destination, method=flag.cv2_flag, ransacReprojThreshold=_THRESHOLD
    )
    assert not mask[-_OUTLIER_COUNT:].any()
    np.testing.assert_allclose(estimated, similarity, atol=1e-3)


@pytest.mark.parametrize("flag", _PNP_FLAGS, ids=[flag.name for flag in _PNP_FLAGS])
def test_solve_pnp_ransac_accepts_magsac_and_usac(flag: OpenCVOutlierFilteringFlag) -> None:
    is_solved, rotation, translation, inliers = _solve_pnp_ransac(flag)
    assert is_solved
    assert inliers.max() < _POINT_COUNT - _OUTLIER_COUNT
    np.testing.assert_allclose(rotation.ravel(), _ROTATION, atol=1e-3)
    np.testing.assert_allclose(translation.ravel(), _TRANSLATION, atol=1e-3)


@pytest.mark.parametrize(
    "flag",
    [OpenCVOutlierFilteringFlag.RANSAC, OpenCVOutlierFilteringFlag.RHO],
    ids=["RANSAC", "RHO"],
)
def test_solve_pnp_ransac_rejects_ransac_and_rho(flag: OpenCVOutlierFilteringFlag) -> None:
    with pytest.raises(cv2.error, match="SOLVEPNP_"):
        _ = _solve_pnp_ransac(flag)


def test_solve_pnp_ransac_finds_no_solution_with_lmeds() -> None:
    is_solved, _, _, _ = _solve_pnp_ransac(OpenCVOutlierFilteringFlag.LMEDS)
    assert not is_solved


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
