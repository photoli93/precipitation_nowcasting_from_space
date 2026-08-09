"""
Cross-satellite channel alignment.

GOES (ABI), Himawari (AHI), and Meteosat (FCI) each provide 16 spectral bands, but
their native ordering does NOT correspond to the same physical wavelength at each
index. For example: GOES's ABI has no ~0.51um "green" visible band (AHI and FCI
do); Himawari's AHI has no ~1.37um cirrus band (GOES and FCI do). Feeding all three
into one model without reordering means "channel index k" - and the shared conv
weights that look at it - sees a different physical quantity depending on which
satellite produced the sample. That's a real obstacle to generalizing across
satellites/regions, since e.g. Meteosat likely covers different regions than
GOES/Himawari.

This module reorders each satellite's 16 raw bands into one shared canonical
sequence, so "channel k" means approximately the same wavelength for every
satellite. Sourcing:
  - GOES-16 ABI and Himawari-8/9 AHI band-to-wavelength tables are well-established,
    stable public instrument specs.
  - Meteosat's bands in this dataset are matched using this project's own
    self-describing band names (e.g. "wv_63" = 6.3um) - no external Meteosat/FCI
    spec had to be guessed at, since the wavelength is already in the name.

13 of 16 slots have a clean 3-way match. The remaining 3 (last in CANONICAL_BANDS)
are bands that only exist natively on some satellites - GOES's 1.37um cirrus
channel and 6.9um mid-level water vapor channel have no Meteosat equivalent, since
Meteosat trades those two slots for extra visible bands instead. These three are
placed last and are inherently satellite-specific: expect the model to rely on
them less consistently across satellites than the first 13.
"""

CANONICAL_BANDS = [
    "blue_vis_0.47um",
    "red_vis_0.64um",
    "veg_nir_0.86um",
    "snow_ice_1.6um",
    "cloud_particle_2.2um",
    "swir_window_3.9um",
    "wv_upper_6.2um",
    "wv_lower_7.3um",
    "cloud_phase_8.6um",
    "ozone_9.6um",
    "ir_window_10.4um",
    "split_window_12.3um",
    "co2_13.3um",
    "extra_1",  # GOES: cirrus 1.37um | himawari/meteosat: green 0.51um
    "extra_2",  # GOES/himawari: mid wv 6.9um | meteosat: nir 0.91um
    "extra_3",  # GOES/himawari: ir window 11.2um | meteosat: cirrus 1.37um
]

# For each satellite, the native 0-based band index that fills each canonical
# slot above, in order. Derived from the band ordering in configs/config.yaml.
BAND_ALIGNMENT = {
    "goes":     [0, 1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15, 3, 8, 13],
    "himawari": [0, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15, 1, 8, 13],
    "meteosat": [0, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 1, 4, 5],
}