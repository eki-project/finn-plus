"""The search space configs shipped for the CI (ci/nas/*.json) are valid and match the code."""

import pytest

import json
import random
from pathlib import Path

space = pytest.importorskip("finn.nas.space")

CI_DIR = Path(__file__).resolve().parents[2] / "ci" / "nas"
CI_CONFIG = CI_DIR / "default.json"
RADIOML_CONFIG = CI_DIR / "radioml.json"


@pytest.mark.util
def test_default_ci_space_config_matches_code_defaults() -> None:
    """A changed default in SpaceConfig must be reflected in the CI config (and vice versa)."""
    if not CI_CONFIG.exists():
        pytest.skip(f"{CI_CONFIG} not available (tests run outside the repository checkout)")
    data = json.loads(CI_CONFIG.read_text())
    assert space.SpaceConfig.from_dict(data) == space.SpaceConfig()
    assert data == space.SpaceConfig().to_dict()


@pytest.mark.util
def test_radioml_ci_space_config() -> None:
    """The RadioML config is a complete SpaceConfig of the registered task, the VGG-10 seed is
    a member of its space and sampling from it yields valid one-dimensional genotypes."""
    if not RADIOML_CONFIG.exists():
        pytest.skip(f"{RADIOML_CONFIG} not available (tests run outside the repository checkout)")
    from finn.nas.tasks import get_task

    data = json.loads(RADIOML_CONFIG.read_text())
    config = space.SpaceConfig.from_dict(data)
    # no unknown and no missing settings: the file pins every choice list of the study
    assert config.to_dict() == data
    task = get_task(config.task)
    assert task.name == "radioml"
    assert config.input_shape == task.input_shape == (2, 1, 1024)
    assert config.num_classes == task.num_classes == 24
    for name, seed in space.seed_genotypes(config.task).items():
        info = space.validate(seed, config)
        assert info.one_d and info.params <= config.max_params, name
    search_space = space.SearchSpace(config)
    for seed in range(100):
        genotype = search_space.sample(random.Random(seed))
        info = space.validate(genotype, config)
        assert info.one_d and info.output_shape == (24,)
        assert all(len(n.out_shape) == 1 or n.out_shape[1] == 1 for n in info.nodes.values())
    child = search_space.mutate(genotype, random.Random(0))
    assert space.validate(child, config).one_d
