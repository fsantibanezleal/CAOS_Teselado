"""Domains: where the values of a field live (grid, latitude-longitude grid, 2D triangle mesh, point cloud)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

KINDS = ("grid", "latlon", "mesh2d", "pointcloud")


def _ro(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


@dataclass(frozen=True, eq=False)
class Domain:
    """A frozen description of the support of a field.

    Build one with :meth:`grid`, :meth:`latlon`, :meth:`mesh2d` or :meth:`pointcloud`. Values are one per domain
    point in the canonical order: C order for grids and latitude-longitude grids ([lat, lon]), node order for meshes
    and point clouds.
    """

    kind: str
    grid_shape: tuple[int, ...] | None = None
    spacing: tuple[float, ...] | None = None
    lat: np.ndarray | None = None
    lon: np.ndarray | None = None
    coords: np.ndarray | None = None
    triangles: np.ndarray | None = None
    given_weights: np.ndarray | None = None

    # constructors -----------------------------------------------------------------------------------------------
    @classmethod
    def grid(cls, shape, spacing=None) -> "Domain":
        shape = tuple(int(n) for n in shape)
        if not 1 <= len(shape) <= 3:
            raise ValueError(f"a grid has 1 to 3 dimensions, got {len(shape)}")
        if any(n < 1 for n in shape):
            raise ValueError(f"grid shape must be positive, got {shape}")
        if spacing is None:
            spacing = (1.0,) * len(shape)
        spacing = tuple(float(s) for s in spacing)
        if len(spacing) != len(shape):
            raise ValueError(f"spacing has {len(spacing)} entries for {len(shape)} dimensions")
        if not all(np.isfinite(s) and s > 0 for s in spacing):
            raise ValueError(f"spacing must be finite and positive, got {spacing}")
        return cls("grid", grid_shape=shape, spacing=spacing)

    @classmethod
    def latlon(cls, lat_deg, lon_deg) -> "Domain":
        lat = np.array(lat_deg, dtype=np.float64)
        lon = np.array(lon_deg, dtype=np.float64)
        if lat.ndim != 1 or lon.ndim != 1 or lat.size < 1 or lon.size < 1:
            raise ValueError("lat_deg and lon_deg must be non-empty 1D arrays")
        if not (np.isfinite(lat).all() and np.isfinite(lon).all()):
            raise ValueError("coordinates must be finite")
        return cls("latlon", grid_shape=(lat.size, lon.size), lat=_ro(lat), lon=_ro(lon))

    @classmethod
    def mesh2d(cls, points, triangles) -> "Domain":
        p = np.array(points, dtype=np.float64)
        t = np.array(triangles, dtype=np.int64)
        if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 1:
            raise ValueError(f"mesh points must have shape (N, 2), got {p.shape}")
        if t.ndim != 2 or t.shape[1] != 3:
            raise ValueError(f"triangles must have shape (M, 3), got {t.shape}")
        if not np.isfinite(p).all():
            raise ValueError("mesh points must be finite")
        if t.size and (t.min() < 0 or t.max() >= p.shape[0]):
            raise ValueError("triangle indices out of range of the points")
        return cls("mesh2d", coords=_ro(p), triangles=_ro(t))

    @classmethod
    def pointcloud(cls, points, weights=None) -> "Domain":
        p = np.array(points, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] not in (2, 3) or p.shape[0] < 1:
            raise ValueError(f"point cloud points must have shape (N, 2) or (N, 3), got {p.shape}")
        if not np.isfinite(p).all():
            raise ValueError("points must be finite")
        w = None
        if weights is not None:
            w = np.array(weights, dtype=np.float64)
            if w.shape != (p.shape[0],):
                raise ValueError(f"weights must have shape ({p.shape[0]},), got {w.shape}")
            if not (np.isfinite(w).all() and (w >= 0).all()):
                raise ValueError("weights must be finite and non-negative")
            _ro(w)
        return cls("pointcloud", coords=_ro(p), given_weights=w)

    # properties -------------------------------------------------------------------------------------------------
    @property
    def n_values(self) -> int:
        if self.grid_shape is not None:
            return int(np.prod(self.grid_shape))
        return int(self.coords.shape[0])

    @property
    def shape(self) -> tuple[int, ...] | None:
        return self.grid_shape

    def weights(self) -> np.ndarray:
        """Quadrature weights in float64, one per value."""
        if self.kind == "grid":
            return np.full(self.n_values, float(np.prod(self.spacing)), dtype=np.float64)
        if self.kind == "latlon":
            dlat = _uniform_step(self.lat, "latitude")
            dlon = _uniform_step(self.lon, "longitude")
            w = np.cos(np.deg2rad(self.lat))[:, None] * np.deg2rad(dlat) * np.deg2rad(dlon)
            return np.broadcast_to(w, (self.lat.size, self.lon.size)).reshape(-1).copy()
        if self.kind == "mesh2d":
            p, t = self.coords, self.triangles
            a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
            area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
            w = np.zeros(p.shape[0], dtype=np.float64)
            for k in range(3):
                w += np.bincount(t[:, k], weights=area / 3.0, minlength=p.shape[0])
            return w
        if self.given_weights is not None:
            return self.given_weights.copy()
        return np.full(self.n_values, 1.0 / self.n_values, dtype=np.float64)

    def points(self) -> np.ndarray:
        """Coordinates of every value, shape (n_values, d): grid index times spacing, latlon as (lat, lon) degrees."""
        if self.kind == "grid":
            idx = np.indices(self.grid_shape, dtype=np.float64).reshape(len(self.grid_shape), -1).T
            return idx * np.array(self.spacing, dtype=np.float64)
        if self.kind == "latlon":
            la, lo = np.meshgrid(self.lat, self.lon, indexing="ij")
            return np.stack([la.reshape(-1), lo.reshape(-1)], axis=1)
        return np.array(self.coords)

    # identity ---------------------------------------------------------------------------------------------------
    def sha256(self) -> str:
        """Content hash of kind, shape, spacing, coordinates (float64 LE), connectivity (int64 LE) and given weights.
        The domain is immutable, so the digest is computed once and kept on the instance (10 ms on 160,000 points)."""
        memo = self.__dict__.get("_sha256")
        if memo is not None:
            return memo
        h = hashlib.sha256()

        def put(name: str, payload: bytes) -> None:
            h.update(name.encode("ascii") + b"\x00" + len(payload).to_bytes(8, "little") + payload)

        def f64(a) -> bytes:
            return np.ascontiguousarray(a, dtype="<f8").tobytes()

        put("kind", self.kind.encode("ascii"))
        if self.grid_shape is not None:
            put("shape", np.array(self.grid_shape, dtype="<i8").tobytes())
        if self.spacing is not None:
            put("spacing", f64(self.spacing))
        if self.lat is not None:
            put("lat", f64(self.lat))
            put("lon", f64(self.lon))
        if self.coords is not None:
            put("coords", f64(self.coords))
        if self.triangles is not None:
            put("connectivity", np.ascontiguousarray(self.triangles, dtype="<i8").tobytes())
        if self.kind == "pointcloud":
            put("weights", f64(self.given_weights) if self.given_weights is not None else b"uniform")
        digest = h.hexdigest()
        object.__setattr__(self, "_sha256", digest)
        return digest

    def to_header(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind}
        if self.grid_shape is not None:
            out["shape"] = [int(n) for n in self.grid_shape]
        out["n_values"] = self.n_values
        out["sha256"] = self.sha256()
        return out


def _uniform_step(a: np.ndarray, what: str) -> float:
    if a.size < 2:
        raise ValueError(f"{what} spacing is undefined for a single coordinate")
    d = np.diff(a)
    step = float(abs(d[0]))
    if step == 0.0 or not np.allclose(np.abs(d), step, rtol=1e-6, atol=1e-9):
        raise ValueError(f"{what} coordinates must be uniformly spaced")
    return step
