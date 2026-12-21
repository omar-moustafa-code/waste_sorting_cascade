import pandas as pd

from greeno.duplicates import UnionFind, count_removable, label_pairs, summarize_review


def test_union_find_groups_transitively():
    uf = UnionFind()
    uf.union("a", "b")
    uf.union("b", "c")
    uf.union("x", "y")
    groups = sorted(sorted(g) for g in uf.groups())
    assert groups == [["a", "b", "c"], ["x", "y"]]


def test_count_removable_keeps_one_per_group():
    assert count_removable([("a", "b"), ("b", "c"), ("a", "c"), ("x", "y")]) == 3


def _info():
    return pd.DataFrame({"path": ["p0", "p1", "p2"],
                         "split": ["train", "test", "train"],
                         "class": ["paper", "paper", "plastic"]})


def test_label_pairs_criterion_and_sides():
    pairs = pd.DataFrame({"i": [0, 0], "j": [1, 2], "hamming": [4, 30], "cosine": [0.95, 0.91]})
    df = label_pairs(pairs, _info())
    assert list(df.pair_id) == [0, 1]
    row = df.set_index("path_b").loc["p1"]
    assert row.criterion == "both" and row.split_b == "test"
    assert df.set_index("path_b").loc["p2"].criterion == "cosine"
    assert (df.decision == "").all()


def test_summarize_review(tmp_path):
    pairs = pd.DataFrame({"i": [0, 0], "j": [1, 2], "hamming": [4, 30], "cosine": [0.95, 0.91]})
    df = label_pairs(pairs, _info())
    assert summarize_review(df, tmp_path) is None  # not reviewed yet

    df["decision"] = ["d", "n"]
    summary = summarize_review(df, tmp_path)
    assert summary["confirmed_pairs"] == 1
    assert summary["redundant_images"] == 1
    assert summary["cross_split_pairs"] == 1
    assert (tmp_path / "duplicate_groups.csv").exists()
