"""The warehouse: single source of truth for the sim and the map."""
BOUNDS = (-5.0, 5.0, -4.0, 4.0)                       # xmin, xmax, ymin, ymax
SHELVES = [(0.0, 0.5, 0.3, 2.0), (2.0, -1.0, 1.0, 0.25)]  # cx, cy, half_x, half_y
STATIONS = {"station_a": (-3.5, 2.5), "station_b": (3.5, 2.5)}
BOXES = {"red_box": (3.0, -2.5, "1 0 0 1"), "blue_box": (-3.0, -2.5, "0 0 1 1")}
START = (-4.0, 0.0, 0.0)
