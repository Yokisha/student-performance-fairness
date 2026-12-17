from src.report import README, render


def test_readme_matches_saved_results():
    assert README.read_text() == render()
