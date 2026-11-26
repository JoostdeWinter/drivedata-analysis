"""Paths and analysis constants."""
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
DATA_DIR = PKG_DIR / "data"
OUT_DIR = PKG_DIR / "outputs"
ROAD_GRAPHML = DATA_DIR / "road_network.graphml"     # OpenStreetMap road network
POSITIONS_CSV = DATA_DIR / "synthetic_positions.csv"  # input positions

CRS_WGS84 = "EPSG:4326"
CRS_RD = "EPSG:28992"       # Amersfoort / RD New, metres

# Cleaning of positions
SPEED_VALID_LO, SPEED_VALID_HI = 0, 150    # km/h; samples outside are removed
LON_VALID = (3.0, 8.0)                      # bounds of the Netherlands
LAT_VALID = (50.0, 54.0)

# Ride measures (Table 2)
MOVING_KMH = 5        # km/h; moving above this speed (mean speed, road coverage)
STOPPED_KMH = 1       # km/h; at or below this a sample counts as stopped
MIN_POSITIONS = 5     # rides with fewer positions are skipped
MAX_GAP_S = 5.0       # s; intervals of this length or more carry no weight
URBAN_SPEED_LIMIT = 50  # km/h; at or below this a sample counts as urban

# Ride selection
SEGMENT_DEFAULT_RADIUS_M = 50.0   # radius of the starting area, m
SEGMENT_WINDOW_PRIMARY = (20.0, 50.0)   # ride duration, min (inclusive)

# U-turn detector
UTURN_WIN_S = 12.0            # maximum window length, s
UTURN_DEG = 160.0             # minimum absolute net heading change in the window
UTURN_MAX_KMH = 25.0          # maximum speed in the window
UTURN_FLANK_S = 6.0           # length of the flanks before and after the window
UTURN_REVERSAL_DEG = 170.0    # minimum difference between flank headings
UTURN_DEDUP_S = 20.0          # no new detection within this time after one
UTURN_YARD_RADIUS_M = 150.0   # candidates this close to the centre are not shown
UTURN_MIN_FLANK_SAMPLES = 2
UTURN_FLANK_SPEED_HI = 25.0   # maximum speed of flank samples
UTURN_FLANK_SPREAD_DEG = 60.0  # maximum circular spread of flank headings
MIN_STEP_M = 0.5              # minimum step between positions for a heading

# Figure 3
FIG3_MARGIN_M = 200.0
FIG3_FIGSIZE = (20.0, 16.0)
FIG3_RESAMPLE_M = 3.0
FIG3_LAND_COLOUR = "#ededed"
FIG3_UNDRIVEN_COLOUR = "#3a3a3a"
FIG3_UNDRIVEN_WIDTH = 0.4
FIG3_UNDRIVEN_ALPHA = 0.30
FIG3_DRIVEN_WIDTH = 4.5
FIG3_COLOUR_FLOOR = 0.30
FIG3_TICK_MIN_RATIO = 1.18
FIG3_TICK_STEP_M = 1000.0
FIG3_ARROW_COLOUR = "#0a3fbf"
FIG3_ARROW_WIDTH = 3.2
FIG3_ARROW_HEAD = 32
FIG3_ARROW_TAIL_M = 280.0
FIG3_ARROW_MIN_SEP_M = 330.0
FIG3_CLUSTER_M = 120.0
FIG3_REFERENCE_EXTENT_M = 9600.0  # map extent at which the arrow lengths above apply
FIG3_FAN_STAGGER = 0.60
FIG3_RING_COLOUR = "#ffd400"
FIG3_RING_SIZE = 520
FIG3_RING_WIDTH = 4.0
FIG3_LEGEND_ARROW_HEAD = 18
FIG3_LEGEND_FONTSIZE = 20
FIG3_LABEL_FONTSIZE = 22
FIG3_TICK_FONTSIZE = 20
