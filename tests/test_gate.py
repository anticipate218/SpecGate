from specgate import BENCHMARKS, DatasetSpec, inflation_bound, select_modules

# (pi_ref, pi_bc) of Table II in the paper
TABLE_II = {
    "LoveDA": (1, 0), "OpenEarthMap": (1, 0), "DeepGlobe": (1, 0), "FloodNet": (0, 1),
    "LandCover.ai": (0, 1), "Mass. Buildings": (0, 1), "Mass. Roads": (0, 1),
    "Potsdam": (0, 0), "Vaihingen": (0, 0), "Landslide": (0, 0),
}


def test_table_ii_decisions():
    assert set(TABLE_II) == set(BENCHMARKS)
    for name, (ref, bc) in TABLE_II.items():
        s = select_modules(BENCHMARKS[name])
        assert (s["mse"], s["pamr"], s["bias_correct"]) == (bool(ref), bool(ref), bool(bc)), name


def test_sep_and_tta_always_on():
    for spec in BENCHMARKS.values():
        s = select_modules(spec)
        assert s["sep"] and s["tta"]


def test_spatial_threshold_is_inclusive():
    on = DatasetSpec(gsd=0.20, parcel_scale=True, bg_scored=False, theta=0.1, k_max=1)
    off = DatasetSpec(gsd=0.19, parcel_scale=True, bg_scored=False, theta=0.1, k_max=1)
    assert select_modules(on)["pamr"] and not select_modules(off)["pamr"]


def test_object_labels_never_refine():
    spec = DatasetSpec(gsd=2.0, parcel_scale=False, bg_scored=False, theta=0.1, k_max=1)
    assert not select_modules(spec)["pamr"]


def test_inflation_bound():
    assert inflation_bound(1) == 0.0
    assert abs(inflation_bound(3) - 0.07 * 1.0986122886681098) < 1e-12


def test_bias_switch_needs_scored_background():
    spec = DatasetSpec(gsd=0.3, parcel_scale=False, bg_scored=False, theta=0.01, k_max=6)
    assert not select_modules(spec)["bias_correct"]
