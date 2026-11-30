"""Setup check: the folders exist and the core packages import."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_layout_exists():
    for folder in ["src/data", "src/learning", "src/vision", "src/planner", "src/game", "results", "docs"]:
        assert (ROOT / folder).is_dir(), f"missing folder: {folder}"


def test_core_packages_import():
    import h5py  # noqa: F401
    import matplotlib  # noqa: F401
    import numpy  # noqa: F401
    import pandas  # noqa: F401


def test_python_version_suits_tensorflow():
    # TensorFlow 2.19 publishes packages for Python 3.9 to 3.12
    import sys
    assert (3, 9) <= sys.version_info[:2] <= (3, 12)


def test_runs_inside_the_sunpilot_environment():
    import sys
    assert Path(sys.prefix).name == "sunpilot"


def test_skills_are_moved():
    for skill in ["finish-module", "explain-back"]:
        assert (ROOT / ".claude" / "skills" / skill / "SKILL.md").is_file()
    assert not (ROOT / "claude-skills").exists()


def test_git_is_initialised():
    assert (ROOT / ".git").is_dir()
