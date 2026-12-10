import json

from plot_summary import load_groups, main, summarize


def write_result(folder, name, isnr65):
    steps = list(range(1, 66))
    res = {"steps": steps, "isnr65": isnr65, "score65": 10 * isnr65, "isnr": isnr65 - 1, "score": 9 * isnr65,
           "isnr_curve": [isnr65 * t / 65 for t in steps], "score_curve": [10 * isnr65 * t / 65 for t in steps]}
    (folder / f"{name}.json").write_text(json.dumps(res))


def test_seeds_are_grouped_by_method(tmp_path):
    for name, v in [("ppo_s0", 7.0), ("ppo_s1", 7.2), ("ppo_abs_s0", 6.0), ("middle_p0.25_q0.75_c0.5", 6.5)]:
        write_result(tmp_path, name, v)
    groups = load_groups(tmp_path)
    assert sorted(groups) == ["middle_p0.25_q0.75_c0.5", "ppo", "ppo_abs"]
    assert len(groups["ppo"]) == 2
    rows = {r["method"]: r for r in summarize(groups, ["isnr65"])}
    assert abs(rows["ppo"]["isnr65_mean"] - 7.1) < 1e-9
    assert rows["middle_p0.25_q0.75_c0.5"]["n"] == 1


def test_main_writes_figures_and_table(tmp_path, monkeypatch):
    src = tmp_path / "eval"
    src.mkdir()
    for name, v in [("ppo_s0", 7.0), ("ppo_s1", 7.2), ("fixed_p0.5_q1_c0.7", 7.6)]:
        write_result(src, name, v)
    out = tmp_path / "fig"
    monkeypatch.setattr("sys.argv", ["plot_summary.py", "--dir", str(src), "--out", str(out)])
    main()
    for name in ["summary_isnr65.png", "summary_score.png", "curves_isnr.png", "curves_score.png", "summary.csv"]:
        assert (out / name).is_file()
    lines = (out / "summary.csv").read_text().splitlines()
    assert lines[1].startswith("fixed_p0.5_q1_c0.7")
