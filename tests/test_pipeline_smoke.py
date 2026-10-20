from pathlib import Path


def test_smoke_outputs_exist_after_pipeline_run():
    root = Path(__file__).resolve().parents[1]
    if not (root / "data" / "labels.csv").exists():
        return
    for path in ["results/stat_detectors.csv", "results/fusion_predictions.csv",
                 "results/T1_main_benchmark.csv", "results/T6_robustness.csv",
                 "results/figures/F9_rs_heatmap_example.png"]:
        assert (root / path).exists(), path
