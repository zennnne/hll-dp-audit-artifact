"""Main Part A figure · tests assembling the data from the CSVs in results/summary/"""

from figures.fig_part_a import assemble_points


def test_all_44_points_x10_grid_and_left_extension():
    pts = assemble_points()
    assert len(pts) == 44
    assert sum(pt.family == "x10" for pt in pts) == 30
    assert sum(pt.family == "left" for pt in pts) == 14


def test_11_zero_points_go_to_the_zero_band_9_from_x10_and_2_from_left():
    # 11 points are = 0 (×10: 9 · left: 2) — they must not silently vanish from the log axis
    zero = [pt for pt in assemble_points() if pt.in_zero_band]
    assert len(zero) == 11
    assert sum(pt.family == "x10" for pt in zero) == 9
    assert sorted((pt.p, pt.n) for pt in zero if pt.family == "left") == [(10, 128), (12, 512)]


def test_every_point_has_a_J_ceiling_and_J_zero_goes_to_the_zero_band():
    pts = assemble_points()
    assert all(pt.J is not None for pt in pts)
    # p = 12 far right (n = 16384, 32768) has J ceiling = 0 → must go into the strip, not vanish silently
    assert sorted((pt.p, pt.n) for pt in pts if pt.J_in_zero_band) == [(12, 16384), (12, 32768)]
    # sample values from pred45_j_ceiling.csv (x10 · p = 4, n = 4) and pred45_left_events.csv (p = 4, n = 2)
    by = {(pt.family, pt.p, pt.n): pt for pt in pts}
    assert abs(by["x10", 4, 4].J - 8.088799643031505) < 1e-12
    assert abs(by["left", 4, 2].J - 7.248131906035937) < 1e-12


def test_true_eps_of_zero_band_points_splits_7_ln2_3_inf_1_ln_m_plus_1():
    # true ε of the points in the = 0 strip → ln 2 = 7 · ∞ = 3 · ln(m+1) = 1
    zero = [pt.eps_true_class for pt in assemble_points() if pt.in_zero_band]
    assert {c: zero.count(c) for c in set(zero)} == {"ln2": 7, "inf": 3, "ln(m+1)": 1}


def test_true_eps_class_follows_n_relative_to_n0_and_m():
    # ln 2 (n ≥ n₀) · ln(m+1) (n/n₀ = ½) · ∞ (n < m = 2^p)
    for pt in assemble_points():
        m = 2 ** pt.p
        want = "ln2" if pt.n_over_n0 >= 1 else "ln(m+1)" if pt.n_over_n0 == 0.5 else "inf" if pt.n < m else None
        assert pt.eps_true_class == want, pt


def test_caption_states_T_per_set_J_is_computation_ideal_hash_and_indicative_lower_bound():
    from figures.fig_part_a import caption, summarize
    c = caption(summarize(assemble_points()))
    assert "T = 10⁶" in c and "T = 10⁵" in c
    assert "computation, not an audit result, and not an ε_LB" in c  #
    assert "ideal-hash model (not the keyed hash used in the audit)" in c  #
    assert "indicative empirical lower bound" in c
    assert "ln 2 for 7, ∞ for 3, and ln(m+1) for 1" in c


def test_caption_alpha_comes_from_the_run_configs():
    # family_alpha = 0.01 in full_grid_x10.config.json and left_grid.config.json
    from figures.fig_part_a import summarize
    assert summarize(assemble_points())["family_alpha"] == 0.01


def test_rendered_files_are_byte_stable_across_runs(tmp_path):
    # no embedded timestamps (PDF CreationDate · SVG Date) → re-running gives no git diff
    import time
    from figures.fig_part_a import render
    pts = assemble_points()
    render(pts, tmp_path / "a")
    time.sleep(1.1)
    render(pts, tmp_path / "b")
    for ext in ("pdf", "svg", "png"):
        name = f"fig_part_a.{ext}"
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), ext
