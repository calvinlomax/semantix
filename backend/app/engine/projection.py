"""Fixed display projections fitted once per game."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scoring import DIMENSIONS, cosine_similarity, normalize


def _orient_axes(components: np.ndarray) -> None:
    # Fix the arbitrary signs of SVD axes to keep retries from mirroring.
    for component in components:
        if component[np.argmax(np.abs(component))] < 0:
            component *= -1


@dataclass(frozen=True)
class Projection:
    mean: np.ndarray
    components: np.ndarray

    @classmethod
    def fit(cls, anchors: np.ndarray) -> "Projection":
        anchors = np.asarray(anchors, dtype=np.float32)
        if anchors.ndim != 2 or anchors.shape[1] != DIMENSIONS or len(anchors) < 2:
            raise ValueError("PCA needs at least two 300-dimensional anchors.")
        if not np.isfinite(anchors).all():
            raise ValueError("PCA anchors must be finite.")
        mean = anchors.mean(axis=0)
        # Keep the first two axes identical to the existing 2D map. With only
        # two anchors, the missing third axis is zero rather than invented.
        components = np.zeros((3, DIMENSIONS), dtype=np.float32)
        _, _, basis = np.linalg.svd(anchors - mean, full_matrices=False)
        components[:min(3, len(basis))] = basis[:3]
        _orient_axes(components)
        mean.flags.writeable = False
        components.flags.writeable = False
        return cls(mean, components)

    def project(self, vector: np.ndarray) -> list[float]:
        """Project onto the first two axes for existing API consumers."""
        return self.project3d(vector)[:2]

    def project3d(self, vector: np.ndarray) -> list[float]:
        """Project with the same retained basis; never used for game physics."""
        value = np.asarray(vector, dtype=np.float32)
        if value.shape != (DIMENSIONS,) or not np.isfinite(value).all():
            raise ValueError("Projection requires a finite 300-dimensional vector.")
        return ((value - self.mean) @ self.components.T).astype(float).tolist()

    def project_many(self, vectors: np.ndarray) -> list[list[float]]:
        return [self.project(vector) for vector in vectors]

    def project_many3d(self, vectors: np.ndarray) -> list[list[float]]:
        return [self.project3d(vector) for vector in vectors]


@dataclass(frozen=True)
class ProgressProjection:
    target: np.ndarray
    drift_axes: np.ndarray

    @classmethod
    def fit(cls, anchors: np.ndarray) -> "ProgressProjection":
        """The first two anchors are start and target, followed by landmarks."""
        anchors = np.asarray(anchors, dtype=np.float32)
        if anchors.ndim != 2 or anchors.shape[1] != DIMENSIONS or len(anchors) < 2:
            raise ValueError("Progress projection needs start and target vectors.")
        normalized = np.stack([normalize(anchor) for anchor in anchors]).astype(np.float64)
        # Remove the start/target plane so both endpoints sit on the progress rail.
        _, span_values, span = np.linalg.svd(normalized[:2], full_matrices=False)
        span = span[span_values > 1e-8]
        residuals = normalized - (normalized @ span.T) @ span
        centered = residuals - residuals.mean(axis=0)
        _, values, basis = np.linalg.svd(centered, full_matrices=False)
        drift_axes = np.zeros((2, DIMENSIONS))
        usable = basis[values > 1e-8][:2]
        drift_axes[:len(usable)] = usable
        _orient_axes(drift_axes)
        target = anchors[1].copy()
        target.flags.writeable = False
        drift_axes.flags.writeable = False
        return cls(target, drift_axes)

    def project(self, vector: np.ndarray) -> list[float]:
        value = np.asarray(vector, dtype=np.float32)
        if value.shape != (DIMENSIONS,):
            raise ValueError("Projection requires a 300-dimensional vector.")
        drift = self.drift_axes @ normalize(value)
        return [cosine_similarity(value, self.target), *drift.tolist()]
