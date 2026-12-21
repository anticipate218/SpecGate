"""Specifications of the ten benchmarks used in the paper (Table II).

GSD is that of the images as processed. Where a benchmark mixes resolutions,
the finer value is listed; the decision is the same for every value in range.
"""

from specgate.gate import DatasetSpec

BENCHMARKS = {
    "LoveDA": DatasetSpec(gsd=0.30, parcel_scale=True, bg_scored=False, theta=0.5, k_max=3),
    "OpenEarthMap": DatasetSpec(gsd=0.25, parcel_scale=True, bg_scored=False, theta=0.1, k_max=3),
    "DeepGlobe": DatasetSpec(gsd=1.20, parcel_scale=True, bg_scored=False, theta=0.1, k_max=3),
    "FloodNet": DatasetSpec(gsd=0.06, parcel_scale=True, bg_scored=True, theta=0.1, k_max=3),
    "LandCover.ai": DatasetSpec(gsd=0.25, parcel_scale=False, bg_scored=True, theta=0.1, k_max=4),
    "Mass. Buildings": DatasetSpec(gsd=1.46, parcel_scale=False, bg_scored=True, theta=0.1, k_max=3),
    "Mass. Roads": DatasetSpec(gsd=1.46, parcel_scale=False, bg_scored=True, theta=0.1, k_max=3),
    "Potsdam": DatasetSpec(gsd=0.05, parcel_scale=False, bg_scored=False, theta=0.1, k_max=1),
    "Vaihingen": DatasetSpec(gsd=0.09, parcel_scale=False, bg_scored=False, theta=0.1, k_max=1),
    "Landslide": DatasetSpec(gsd=0.20, parcel_scale=False, bg_scored=True, theta=0.4, k_max=6),
}
