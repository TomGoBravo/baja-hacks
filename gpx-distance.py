import argparse
import csv
from pathlib import Path
import time
import gpxpy
import numpy as np

EARTH_RADIUS_KM = 6371.0088
EARTH_RADIUS_M = 6_371_008.8


def log(msg: str) -> None:
  print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def haversine_km_vec(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
  """Vectorized Haversine distance in kilometers."""
  lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
  lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
  dlat = lat2_r - lat1_r
  dlon = lon2_r - lon1_r
  a = (
      np.sin(dlat * 0.5) ** 2
      + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon * 0.5) ** 2
  )
  return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def haversine_m_vec(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
  """Vectorized Haversine distance in meters."""
  return haversine_km_vec(lat1, lon1, lat2, lon2) * 1000.0


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description=(
          "Project GPX waypoints onto track segments using NumPy and export a"
          " CSV."
      )
  )
  parser.add_argument("input_gpx", type=Path, help="Path to the input .gpx file")
  parser.add_argument(
      "output_csv",
      type=Path,
      nargs="?",
      default=Path("waypoint_distances.csv"),
      help="Path to the output .csv file (default: ./waypoint_distances.csv)",
  )
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  input_file: Path = args.input_gpx
  output_file: Path = args.output_csv

  if not input_file.is_file():
    raise FileNotFoundError(f"Input GPX file not found: {input_file}")

  t0 = time.time()
  log(f"Reading GPX file: {input_file}")
  with input_file.open("r", encoding="utf-8") as f:
    gpx = gpxpy.parse(f)

  num_tracks = len(gpx.tracks)
  total_track_pts = sum(
      len(seg.points) for trk in gpx.tracks for seg in trk.segments
  )
  num_wpts = len(gpx.waypoints)

  log(f"Parsed GPX in {time.time() - t0:.1f}s.")
  log(
      f"Summary: {num_tracks} track(s), {total_track_pts:,} total track"
      f" points, {num_wpts:,} waypoint(s)."
  )

  # 1. Build segment arrays (A -> B) and cumulative distance at start of each segment
  log("Building track segments and cumulative distances...")
  a_lat_list, a_lon_list, b_lat_list, b_lon_list, cum_km_list = (
      [],
      [],
      [],
      [],
      [],
  )
  cumulative_km = 0.0
  chunk_size = 50_000
  processed_pts = 0

  for track in gpx.tracks:
    for segment in track.segments:
      pts = segment.points
      if len(pts) < 2:
        processed_pts += len(pts)
        continue

      lats = np.array([p.latitude for p in pts], dtype=np.float64)
      lons = np.array([p.longitude for p in pts], dtype=np.float64)

      # Compute segment lengths in chunks to keep memory & progress logging smooth
      seg_lens = np.empty(len(pts) - 1, dtype=np.float64)
      for start in range(0, len(seg_lens), chunk_size):
        end = min(start + chunk_size, len(seg_lens))
        seg_lens[start:end] = haversine_km_vec(
            lats[start:end],
            lons[start:end],
            lats[start + 1 : end + 1],
            lons[start + 1 : end + 1],
        )

      seg_start_km = cumulative_km + np.concatenate(
          ([0.0], np.cumsum(seg_lens[:-1]))
      )
      cumulative_km += float(np.sum(seg_lens))

      a_lat_list.append(lats[:-1])
      a_lon_list.append(lons[:-1])
      b_lat_list.append(lats[1:])
      b_lon_list.append(lons[1:])
      cum_km_list.append(seg_start_km)

      processed_pts += len(pts)
      log(
          f"  Track progress: {processed_pts:,}/{total_track_pts:,} pts"
          f" ({cumulative_km:,.1f} km so far)"
      )

  if not a_lat_list:
    raise ValueError("No valid track segments found in GPX.")

  a_lat = np.concatenate(a_lat_list)
  a_lon = np.concatenate(a_lon_list)
  b_lat = np.concatenate(b_lat_list)
  b_lon = np.concatenate(b_lon_list)
  seg_start_km = np.concatenate(cum_km_list)

  log(
      f"Built {len(a_lat):,} segments in {time.time() - t0:.1f}s"
      f" ({cumulative_km:,.1f} km total)."
  )

  # 2. Vectorized projection of each waypoint onto all segments
  log(f"Projecting {num_wpts:,} waypoints onto track segments...")
  rows = []
  wpt_report_every = max(1, num_wpts // 5)

  for idx, wpt in enumerate(gpx.waypoints, start=1):
    w_lat, w_lon = float(wpt.latitude), float(wpt.longitude)

    # Local meters relative to each segment's start point A
    m_per_deg_lat = 111_132.0
    m_per_deg_lon = 111_319.5 * np.cos(np.radians(a_lat))

    bx = (b_lon - a_lon) * m_per_deg_lon
    by = (b_lat - a_lat) * m_per_deg_lat
    px = (w_lon - a_lon) * m_per_deg_lon
    py = (w_lat - a_lat) * m_per_deg_lat

    ab_len_sq = bx * bx + by * by
    with np.errstate(divide="ignore", invalid="ignore"):
      t = np.where(ab_len_sq > 0.0, (px * bx + py * by) / ab_len_sq, 0.0)
    t = np.clip(t, 0.0, 1.0)

    proj_lat = a_lat + t * (b_lat - a_lat)
    proj_lon = a_lon + t * (b_lon - a_lon)

    offsets_m = haversine_m_vec(
        np.full_like(proj_lat, w_lat),
        np.full_like(proj_lon, w_lon),
        proj_lat,
        proj_lon,
    )

    best_i = int(np.argmin(offsets_m))
    best_offset_m = float(offsets_m[best_i])
    along_seg_km = float(
        haversine_km_vec(
            np.array([a_lat[best_i]]),
            np.array([a_lon[best_i]]),
            np.array([proj_lat[best_i]]),
            np.array([proj_lon[best_i]]),
        )[0]
    )
    best_dist_along_km = float(seg_start_km[best_i]) + along_seg_km

    rows.append({
        "Name": wpt.name or f"Point_{idx}",
        "Latitude": w_lat,
        "Longitude": w_lon,
        "Distance_Along_Track_km": round(best_dist_along_km, 2),
        "Off_Track_Offset_m": round(best_offset_m, 1),
    })

    if idx % wpt_report_every == 0 or idx == num_wpts:
      log(f"  Waypoints projected: {idx:,}/{num_wpts:,}")

  rows.sort(key=lambda r: r["Distance_Along_Track_km"])

  # 3. Export CSV
  output_file.parent.mkdir(parents=True, exist_ok=True)
  log(f"Writing CSV to {output_file}...")
  with output_file.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "Name",
            "Latitude",
            "Longitude",
            "Distance_Along_Track_km",
            "Off_Track_Offset_m",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

  log(f"Done in {time.time() - t0:.1f}s! Saved {len(rows)} rows.")


if __name__ == "__main__":
  main()
