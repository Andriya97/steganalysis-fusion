import pandas as pd


def test_cover_splits_are_disjoint_if_prepared():
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "data" / "splits.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    assert frame.cover_id.is_unique
    assert frame.groupby("cover_id").split.nunique().max() == 1
