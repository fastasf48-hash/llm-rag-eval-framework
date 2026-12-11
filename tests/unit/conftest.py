import pytest


@pytest.fixture(scope="session")
def seeded_db(tmp_path_factory):
    """A results database with five real offline runs (run 5 is the top_k=1 retrieval regression)."""
    from aijudge.seed import seed_runs

    url = f"sqlite:///{tmp_path_factory.mktemp('seeded') / 'results.db'}"
    codes = seed_runs(url, runs=5, judge_samples=3)
    assert codes == [0, 0, 0, 0, 1]
    return url
