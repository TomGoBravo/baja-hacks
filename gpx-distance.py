import argparse
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType

import gpxpy
import numpy as np
from numpy.typing import NDArray

EARTH_RADIUS_M = 6_371_008.8


def _freeze_array(arr: NDArray, dtype: np.dtype | type) -> NDArray:
    """Copy into a contiguous, read-only NumPy array."""
    frozen = np.array(arr, dtype=dtype, copy=True)
    frozen.flags.writeable = False
    return frozen


def _to_naive_utc(dt: datetime) -> datetime:
    """Normalize a datetime to naive UTC for consistent NumPy datetime64 storage."""
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def haversine_m(
    lat1: NDArray[np.float64] | float,
    lng1: NDArray[np.float64] | float,
    lat2: NDArray[np.float64] | float,
    lng2: NDArray[np.float64] | float,
) -> NDArray[np.float64]:
    """Vectorized Haversine distance in meters."""
    rlat1, rlng1 = np.radians(lat1), np.radians(lng1)
    rlat2, rlng2 = np.radians(lat2), np.radians(lng2)
    dlat = rlat2 - rlat1
    dlng = rlng2 - rlng1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(rlat1) * np.cos(rlat2) * np.sin(dlng / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


@dataclass(frozen=True, slots=True)
class GpsTrack:
    """Immutable, NumPy-backed GPS track with precomputed geometry for fast projections."""

    name: str
    lat: NDArray[np.float64]
    lng: NDArray[np.float64]
    elevation: NDArray[np.float64] | None = None
    time: NDArray[np.datetime64] | None = None  # Stored as datetime64[ms]

    cumulative_distance_m: NDArray[np.float64] = field(init=False)
    cumulative_climb: NDArray[np.float64] | None = field(default=None, init=False)
    cumulative_descent: NDArray[np.float64] | None = field(default=None, init=False)

    # Precomputed unit-sphere ECEF geometry for fast multiply-add projections
    _ux: NDArray[np.float64] = field(init=False, repr=False)
    _uy: NDArray[np.float64] = field(init=False, repr=False)
    _uz: NDArray[np.float64] = field(init=False, repr=False)
    _dux: NDArray[np.float64] = field(init=False, repr=False)
    _duy: NDArray[np.float64] = field(init=False, repr=False)
    _duz: NDArray[np.float64] = field(init=False, repr=False)
    _inv_seg_len_sq: NDArray[np.float64] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        lat = _freeze_array(self.lat, np.float64)
        lng = _freeze_array(self.lng, np.float64)

        if lat.ndim != 1 or lng.ndim != 1 or lat.shape != lng.shape:
            raise ValueError("lat and lng must be 1D arrays of equal length.")
        if np.isnan(lat).any() or np.isnan(lng).any():
            raise ValueError("lat and lng cannot contain NaN values.")

        object.__setattr__(self, "lat", lat)
        object.__setattr__(self, "lng", lng)

        # Precompute cumulative Haversine distance
        cum_dist = np.zeros_like(lat)
        if lat.size > 1:
            cum_dist[1:] = np.cumsum(haversine_m(lat[:-1], lng[:-1], lat[1:], lng[1:]))
        cum_dist.flags.writeable = False
        object.__setattr__(self, "cumulative_distance_m", cum_dist)

        # Precompute unit-sphere 3D vectors and segment deltas
        rlat = np.radians(lat)
        rlng = np.radians(lng)
        cos_rlat = np.cos(rlat)

        ux = cos_rlat * np.cos(rlng)
        uy = cos_rlat * np.sin(rlng)
        uz = np.sin(rlat)

        dux = np.diff(ux)
        duy = np.diff(uy)
        duz = np.diff(uz)
        seg_len_sq = dux * dux + duy * duy + duz * duz
        inv_seg_len_sq = np.zeros_like(seg_len_sq)
        np.divide(1.0, seg_len_sq, out=inv_seg_len_sq, where=seg_len_sq > 0.0)
        for attr, arr in (
            ("_ux", ux),
            ("_uy", uy),
            ("_uz", uz),
            ("_dux", dux),
            ("_duy", duy),
            ("_duz", duz),
            ("_inv_seg_len_sq", inv_seg_len_sq),
        ):
            arr.flags.writeable = False
            object.__setattr__(self, attr, arr)

        # Strict all-or-nothing elevation validation and cumulative climb/descent
        if self.elevation is not None:
            ele = _freeze_array(self.elevation, np.float64)
            if ele.shape != lat.shape:
                raise ValueError("elevation must match lat/lng length.")
            if np.isnan(ele).any():
                raise ValueError("All points must have elevation, or elevation must be None.")
            object.__setattr__(self, "elevation", ele)

            climb = np.zeros_like(ele)
            descent = np.zeros_like(ele)
            if ele.size > 1:
                diffs = np.diff(ele)
                climb[1:] = np.cumsum(np.maximum(diffs, 0.0))
                descent[1:] = np.cumsum(np.maximum(-diffs, 0.0))

            climb.flags.writeable = False
            descent.flags.writeable = False
            object.__setattr__(self, "cumulative_climb", climb)
            object.__setattr__(self, "cumulative_descent", descent)

        # Strict all-or-nothing time validation
        if self.time is not None:
            t = _freeze_array(self.time, "datetime64[ms]")
            if t.shape != lat.shape:
                raise ValueError("time must match lat/lng length.")
            if np.isnat(t).any():
                raise ValueError("All points must have time, or time must be None.")
            object.__setattr__(self, "time", t)

    def __len__(self) -> int:
        return int(self.lat.shape[0])


@dataclass(frozen=True, slots=True)
class Waypoint:
    """Immutable GPX waypoint preserving standard fields and arbitrary extra tags."""

    lat: float
    lng: float
    name: str | None = None
    comment: str | None = None      # GPX <cmt>
    description: str | None = None  # GPX <desc>
    icon: str | None = None         # GPX <sym>
    elevation: float | None = None  # GPX <ele>
    time: datetime | None = None    # GPX <time>
    type: str | None = None         # GPX <type>
    extra: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "extra", MappingProxyType(dict(self.extra)))


@dataclass(frozen=True, slots=True)
class WaypointProjection:
    """Immutable result of projecting a Waypoint onto a GpsTrack."""

    waypoint: Waypoint
    track_name: str
    segment_index: int
    segment_fraction: float  # 0.0 to 1.0 along the matched segment
    projected_lat: float
    projected_lng: float
    distance_to_track_m: float
    distance_along_track_m: float
    interpolated_elevation: float | None = None
    interpolated_cumulative_climb: float | None = None
    interpolated_cumulative_descent: float | None = None
    interpolated_time: np.datetime64 | None = None


def _interp_scalar(
    arr: NDArray[np.float64] | None, idx: int, frac: float
) -> float | None:
    """Linearly interpolate a complete float64 array at idx + frac."""
    if arr is None:
        return None
    v0 = arr[idx]
    return float(v0 + frac * (arr[idx + 1] - v0))


def project_waypoint(waypoint: Waypoint, track: GpsTrack) -> WaypointProjection:
    """
    Project a Waypoint onto the closest point on a GpsTrack using precomputed
    unit-sphere geometry.
    """
    n = len(track)
    if n == 0:
        raise ValueError("Cannot project onto an empty track.")

    if n == 1:
        dist = float(haversine_m(waypoint.lat, waypoint.lng, track.lat[0], track.lng[0]))
        return WaypointProjection(
            waypoint=waypoint,
            track_name=track.name,
            segment_index=0,
            segment_fraction=0.0,
            projected_lat=float(track.lat[0]),
            projected_lng=float(track.lng[0]),
            distance_to_track_m=dist,
            distance_along_track_m=0.0,
            interpolated_elevation=float(track.elevation[0]) if track.elevation is not None else None,
            interpolated_cumulative_climb=float(track.cumulative_climb[0]) if track.cumulative_climb is not None else None,
            interpolated_cumulative_descent=float(track.cumulative_descent[0]) if track.cumulative_descent is not None else None,
            interpolated_time=track.time[0] if track.time is not None else None,
        )

    # Convert only the single waypoint to a 3D unit-sphere vector
    rlat = np.radians(waypoint.lat)
    rlng = np.radians(waypoint.lng)
    cos_rlat = np.cos(rlat)
    px = cos_rlat * np.cos(rlng)
    py = cos_rlat * np.sin(rlng)
    pz = np.sin(rlat)

    # Vectorized projection onto all precomputed segments
    ax, ay, az = track._ux[:-1], track._uy[:-1], track._uz[:-1]
    dx, dy, dz = track._dux, track._duy, track._duz

    t = ((px - ax) * dx + (py - ay) * dy + (pz - az) * dz) * track._inv_seg_len_sq
    np.clip(t, 0.0, 1.0, out=t)

    cx = ax + t * dx - px
    cy = ay + t * dy - py
    cz = az + t * dz - pz
    dist_sq = cx * cx + cy * cy + cz * cz

    best_idx = int(np.argmin(dist_sq))
    best_t = float(t[best_idx])

    # Interpolate coordinates on the winning segment
    proj_lat = float(track.lat[best_idx] + best_t * (track.lat[best_idx + 1] - track.lat[best_idx]))
    proj_lng = float(track.lng[best_idx] + best_t * (track.lng[best_idx + 1] - track.lng[best_idx]))

    # Exact Haversine distance to track; O(1) lookup for distance along track
    dist_to_track = float(haversine_m(waypoint.lat, waypoint.lng, proj_lat, proj_lng))
    d0 = track.cumulative_distance_m[best_idx]
    dist_along = float(d0 + best_t * (track.cumulative_distance_m[best_idx + 1] - d0))

    interp_ele = _interp_scalar(track.elevation, best_idx, best_t)
    interp_climb = _interp_scalar(track.cumulative_climb, best_idx, best_t)
    interp_descent = _interp_scalar(track.cumulative_descent, best_idx, best_t)

    interp_time: np.datetime64 | None = None
    if track.time is not None:
        t0 = track.time[best_idx]
        delta_ms = (track.time[best_idx + 1] - t0).astype("timedelta64[ms]").astype(np.float64)
        interp_time = t0 + np.timedelta64(int(round(best_t * delta_ms)), "ms")

    return WaypointProjection(
        waypoint=waypoint,
        track_name=track.name,
        segment_index=best_idx,
        segment_fraction=best_t,
        projected_lat=proj_lat,
        projected_lng=proj_lng,
        distance_to_track_m=dist_to_track,
        distance_along_track_m=dist_along,
        interpolated_elevation=interp_ele,
        interpolated_cumulative_climb=interp_climb,
        interpolated_cumulative_descent=interp_descent,
        interpolated_time=interp_time,
    )


def load_gpx(filepath: Path) -> tuple[list[GpsTrack], list[Waypoint]]:
    """Parse a GPX 1.0/1.1 file with gpxpy into immutable NumPy-backed objects."""
    with filepath.open("r", encoding="utf-8") as f:
        gpx = gpxpy.parse(f)

    waypoints = [
        Waypoint(
            lat=w.latitude,
            lng=w.longitude,
            name=w.name,
            comment=w.comment,
            description=w.description,
            icon=w.symbol,
            elevation=w.elevation,
            time=w.time,
            type=w.type,
            extra={
                ext.tag.split("}")[-1]: (ext.text or "").strip()
                for ext in w.extensions
                if ext.text and ext.text.strip()
            },
        )
        for w in gpx.waypoints
    ]

    tracks: list[GpsTrack] = []
    for i, trk in enumerate(gpx.tracks, start=1):
        pts = [pt for seg in trk.segments for pt in seg.points]
        if not pts:
            continue

        lats = np.array([p.latitude for p in pts], dtype=np.float64)
        lngs = np.array([p.longitude for p in pts], dtype=np.float64)

        has_all_ele = all(p.elevation is not None for p in pts)
        has_all_time = all(p.time is not None for p in pts)

        tracks.append(
            GpsTrack(
                name=trk.name or f"Track {i}",
                lat=lats,
                lng=lngs,
                elevation=np.array([p.elevation for p in pts], dtype=np.float64) if has_all_ele else None,
                time=np.array([_to_naive_utc(p.time) for p in pts], dtype="datetime64[ms]") if has_all_time else None,
            )
        )

    return tracks, waypoints


def project_waypoints_to_tracks(
    waypoints: Sequence[Waypoint],
    tracks: Sequence[GpsTrack],
    tolerance_ratio: float = 1.10,
) -> list[tuple[WaypointProjection, float]]:
    """
    Project each waypoint onto all tracks.
    Keep the closest projection and any other projection with distance_to_track_m
    strictly less than tolerance_ratio * min_distance.
    Returns (projection, extra_distance_to_track_m) pairs.
    """
    if not tracks:
        return []

    results: list[tuple[WaypointProjection, float]] = []
    for wpt in waypoints:
        projections = [project_waypoint(wpt, trk) for trk in tracks]
        projections.sort(key=lambda p: p.distance_to_track_m)

        min_dist = projections[0].distance_to_track_m
        cutoff = min_dist * tolerance_ratio

        for proj in projections:
            if proj.distance_to_track_m == min_dist or proj.distance_to_track_m < cutoff:
                extra_dist = proj.distance_to_track_m - min_dist
                results.append((proj, extra_dist))

    return results


def write_projections_csv(
    output_path: Path,
    rows: Sequence[tuple[WaypointProjection, float]],
) -> None:
    """Write projected waypoints and extra distances to a CSV file."""
    fieldnames = [
        "waypoint_name",
        "waypoint_lat",
        "waypoint_lng",
        "waypoint_icon",
        "waypoint_comment",
        "track_name",
        "segment_index",
        "segment_fraction",
        "projected_lat",
        "projected_lng",
        "distance_to_track_m",
        "extra_distance_to_track_m",
        "distance_along_track_m",
        "interpolated_elevation",
        "interpolated_cumulative_climb",
        "interpolated_cumulative_descent",
        "interpolated_time",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for proj, extra_dist in rows:
            writer.writerow(
                {
                    "waypoint_name": proj.waypoint.name or "",
                    "waypoint_lat": f"{proj.waypoint.lat:.7f}",
                    "waypoint_lng": f"{proj.waypoint.lng:.7f}",
                    "waypoint_icon": proj.waypoint.icon or "",
                    "waypoint_comment": proj.waypoint.comment or "",
                    "track_name": proj.track_name,
                    "segment_index": proj.segment_index,
                    "segment_fraction": f"{proj.segment_fraction:.6f}",
                    "projected_lat": f"{proj.projected_lat:.7f}",
                    "projected_lng": f"{proj.projected_lng:.7f}",
                    "distance_to_track_m": f"{proj.distance_to_track_m:.3f}",
                    "extra_distance_to_track_m": f"{extra_dist:.3f}",
                    "distance_along_track_m": f"{proj.distance_along_track_m:.3f}",
                    "interpolated_elevation": (
                        f"{proj.interpolated_elevation:.2f}"
                        if proj.interpolated_elevation is not None
                        else ""
                    ),
                    "interpolated_cumulative_climb": (
                        f"{proj.interpolated_cumulative_climb:.2f}"
                        if proj.interpolated_cumulative_climb is not None
                        else ""
                    ),
                    "interpolated_cumulative_descent": (
                        f"{proj.interpolated_cumulative_descent:.2f}"
                        if proj.interpolated_cumulative_descent is not None
                        else ""
                    ),
                    "interpolated_time": (
                        str(proj.interpolated_time)
                        if proj.interpolated_time is not None
                        else ""
                    ),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Project GPX waypoints onto GPX tracks and export results to CSV."
    )
    parser.add_argument("input_gpx", type=Path, help="Path to the input .gpx file")
    parser.add_argument("output_csv", type=Path, help="Path to the output .csv file")
    args = parser.parse_args()

    tracks, waypoints = load_gpx(args.input_gpx)
    if not tracks:
        raise SystemExit(f"No non-empty tracks found in {args.input_gpx}")
    if not waypoints:
        raise SystemExit(f"No waypoints found in {args.input_gpx}")

    projected = project_waypoints_to_tracks(waypoints, tracks)
    write_projections_csv(args.output_csv, projected)
    print(
        f"Projected {len(waypoints)} waypoint(s) across {len(tracks)} track(s) "
        f"-> {len(projected)} row(s) written to {args.output_csv}"
    )


if __name__ == "__main__":
    main()
