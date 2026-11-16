"""Output-directory naming by runner._output_dirs."""

import pytest

from vmc.experiments import runner


@pytest.fixture(autouse=True)
def _isolate_results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_RESULTS_DIR", tmp_path / "results")


def _base_config(**overrides):
    config = dict(
        num_particles=4,
        dim=3,
        omega=1.0,
        interaction_strength=2.0,
        model_name="deep_sets",
    )
    config.update(overrides)
    return config


def test_output_dirs_basic_naming():
    config = _base_config()
    run_dir, run_suffix = runner._output_dirs(config, b_opt=None)
    assert run_dir.name == "deep_sets"
    assert run_dir.parent.name == "harmonic_n4_d3_omega1_k2"
    assert run_suffix == "_aug"


def test_output_dirs_jastrow_suffix():
    config = _base_config(use_jastrow=True)
    run_dir, _ = runner._output_dirs(config, b_opt=0.37)
    assert run_dir.name == "deep_sets_jastrow0.37"
