# DriveData analysis code

Analysis code for ride selection, ride measures (Table 2), road coverage, and U-turn candidates (Figure 3) in

Stefan, D. A., Schippers, D. A. F., Heikoop, D. D., Dodou, D., & de Winter, J. C. F. DriveData: A data-driven tool for driving examination: Design, implementation, and feasibility pilot at the Dutch CBR.

The analysis code was written at Delft University of Technology. It contains no CBR software or data. The ride data of the pilot cannot be shared, because the GPS trajectories could be linked to individual participants. The package therefore includes synthetic recordings, simulated on the same road network, with which every step can be run.

## Contents

| File | Content |
|---|---|
| `run.py` | Runs the analysis and writes the results to `outputs/` |
| `make_synthetic.py` | Generates `data/synthetic_positions.csv` |
| `config.py` | Thresholds and settings |
| `src/segmentation.py` | Ride selection: departures from and returns to the starting area |
| `src/metrics.py` | Ride measures of Table 2 |
| `src/matching.py` | Assignment of positions to OpenStreetMap road segments |
| `src/uturns.py` | Heading-based U-turn detector |
| `src/geo.py` | Projection and heading calculations |
| `src/figure3.py` | Road-coverage map |
| `data/road_network.graphml` | OpenStreetMap road network of the Eindhoven area |
| `data/synthetic_positions.csv` | Synthetic recordings |
| `data/synthetic_uturns.csv` | Locations of the U-turns placed in the synthetic recordings |

## Use

Python 3.12 was used.

```bash
pip install -r requirements.txt
python run.py
```

`python run.py positions.csv` runs the analysis on another file in the same format. `python make_synthetic.py` regenerates the synthetic recordings.

## Input format

A semicolon-separated file with one row per position, logged at 1 Hz:

| Column | Content |
|---|---|
| `recording_id` | Identifier of the recording |
| `t_s` | Time in the recording (s) |
| `lon`, `lat` | WGS84 coordinates |
| `speed_kmh` | GPS speed (km/h) |
| `speed_limit` | Posted speed limit (km/h), empty if unknown |

## Method

Positions without a speed between 0 and 150 km/h are removed. Coordinates are projected to RD New (EPSG:28992).

**Ride selection.** The location centre is the median of the first and last positions of all recordings. A ride starts at the last position within 50 m of the centre before the vehicle leaves this area, and ends at the first position within 50 m on its return. Rides of 20–50 min are selected. A recording can contain more than one ride.

**Ride measures.** Each position represents the interval until the next position. Intervals of 5 s or longer carry no weight. Mean speed is weighted by time, stop time is the time at 1 km/h or less, distance is speed integrated over time, and the urban shares are the shares of time and distance at a posted limit of 50 km/h or less, among positions with a known limit.

**Road coverage.** Each position is assigned to the nearest road segment. A ride counts once for each segment it traversed above 5 km/h.

**U-turn candidates.** Within each ride, a candidate requires an absolute net heading change of at least 160° within at most 12 s at speeds of at most 25 km/h, and median headings in the 6 s before and after that differ by at least 170°, in opposite directions along the same OpenStreetMap way. Candidates within 150 m of the location centre are not shown. The detections are algorithmic and were not verified against observations.

## Outputs

| File | Content |
|---|---|
| `excursions.csv` | All departures and returns, complete or not |
| `rides.csv` | Selected rides |
| `per_ride.csv` | Measures per ride |
| `table2.csv` | Mean, SD, median, minimum, and maximum of each measure |
| `segment_counts.csv` | Number of rides per road segment |
| `uturn_candidates.csv` | U-turn candidates with location and heading data |
| `figure3.png` | Road-coverage map with U-turn candidates |

## Synthetic data

`data/synthetic_positions.csv` contains 70 simulated recordings on the same road network. They start and end at a common point and follow random routes at the posted speed limits, with stops and slowing in turns. Most recordings contain one ride. Some contain two rides, a drive shorter than 20 min, or no return to the starting point. `data/synthetic_uturns.csv` gives the recording and location of each of the 13 U-turns placed in the routes.

With these data, `run.py` selects 76 rides in 68 recordings. The ride measures are in the same range as those of the pilot (median duration 33.5 min, distance 16.3 km, mean speed including stops 30.9 km/h, and stop time 6.4 min). Twelve of the placed U-turns lie in selected rides. The detector finds 11 of them and reports no other candidates.

## Road data

`data/road_network.graphml` is the drivable road network of the Eindhoven area, downloaded from OpenStreetMap with OSMnx 2.1.0 on 10 March 2026. Road network © OpenStreetMap contributors, available under the Open Database License (ODbL).

## Licence

The code is released under the MIT licence (`LICENSE`). The road network in `data/road_network.graphml` is licensed under the ODbL, and the synthetic data and outputs derived from it are © OpenStreetMap contributors.
