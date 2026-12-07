import csv
import gpxpy
from geopy.distance import geodesic

INPUT_FILE = "baja_route.gpx"
OUTPUT_FILE = "waypoint_distances.csv"

with open(INPUT_FILE, "r", encoding="utf-8") as f:
  gpx = gpxpy.parse(f)

# 1. Extract all track points and compute cumulative distance along the track
track_points = []
cumulative_km = 0.0
prev_coords = None

for track in gpx.tracks:
  for segment in track.segments:
    for pt in segment.points:
      coords = (pt.latitude, pt.longitude)
      if prev_coords is not None:
        cumulative_km += geodesic(prev_coords, coords).kilometers
      track_points.append((coords, cumulative_km))
      prev_coords = coords

# 2. Match each waypoint (<wpt>) to the nearest track point
rows = []
for wpt in gpx.waypoints:
  wpt_coords = (wpt.latitude, wpt.longitude)

  # Find the track point with the minimum distance to this waypoint
  nearest_pt, dist_along_km = min(
      track_points, key=lambda tp: geodesic(wpt_coords, tp[0]).meters
  )
  off_route_m = geodesic(wpt_coords, nearest_pt).meters

  rows.append({
      "Name": wpt.name or "Unnamed",
      "Latitude": wpt.latitude,
      "Longitude": wpt.longitude,
      "Distance_Along_Track_km": round(dist_along_km, 2),
      "Off_Track_Offset_m": round(off_route_m, 1),
  })

# Optional: Sort by distance along the route rather than GPX file order
rows.sort(key=lambda r: r["Distance_Along_Track_km"])

# 3. Export to CSV
with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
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

print(f"Done! Saved {len(rows)} points to {OUTPUT_FILE}.")
