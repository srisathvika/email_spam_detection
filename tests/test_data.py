from src.data import _balanced_reservoir_sample


def test_balanced_sampler_handles_label_sorted_stream():
    # Simulate a dataset whose records are grouped by class, as in a CSV.
    rows = (
        [{"text": f"ham {i}", "label": 0} for i in range(100)]
        + [{"text": f"phish {i}", "label": 1} for i in range(80)]
        + [{"text": f"spam {i}", "label": 2} for i in range(60)]
    )
    sample, source_counts = _balanced_reservoir_sample(rows, limit=30, seed=42)
    assert len(sample) == 30
    assert {row["label"] for row in sample} == {0, 1, 2}
    assert source_counts == {0: 100, 1: 80, 2: 60}
    assert len({row["text"] for row in sample}) == 30


def test_sampler_is_reproducible():
    rows = [{"text": f"row {i}", "label": i % 3} for i in range(300)]
    first, _ = _balanced_reservoir_sample(rows, limit=30, seed=42)
    second, _ = _balanced_reservoir_sample(rows, limit=30, seed=42)
    assert first == second
