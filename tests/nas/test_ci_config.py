"""The CI configuration of the NAS experiments is consistent with the code and with itself.

``ci/nas/default.json`` matches the defaults of the search space, every arm of
``ci/nas/arms.json`` is a valid search, and the child pipeline ``ci/.gitlab-nas.yml`` has one
job per arm and only refers to jobs, stages, templates and variables that exist.
"""

import pytest

import importlib.util
import json
import random
import re
import yaml
from pathlib import Path
from typing import Any

space = pytest.importorskip("finn.nas.space")

REPO = Path(__file__).resolve().parents[2]
CI_CONFIG = REPO / "ci" / "nas" / "default.json"
RADIOML_CONFIG = REPO / "ci" / "nas" / "radioml.json"
ARMS_FILE = REPO / "ci" / "nas" / "arms.json"
ARM_ARGS_SCRIPT = REPO / "ci" / "nas" / "arm_args.py"
NAS_PIPELINE = REPO / "ci" / ".gitlab-nas.yml"
FIDELITY_PIPELINE = REPO / "ci" / ".gitlab-nas-fidelity.yml"
PARENT_PIPELINE = REPO / ".gitlab-ci.yml"
SETUP_INCLUDE = REPO / "ci" / ".gitlab-setup.yml"

#: The arms the experiment plan and the reports refer to by name:
#: (algorithm, feasibility, violation, quality, cost model, needs a GPU).
EXPECTED_ARMS = {
    "graded_synflow": ("nsga2", "constraint", "graded", "proxy:synflow", "analytical", False),
    "binary_synflow": ("nsga2", "constraint", "binary", "proxy:synflow", "analytical", False),
    "discard_synflow": ("nsga2", "discard", "graded", "proxy:synflow", "analytical", False),
    "random_synflow": ("random", "constraint", "graded", "proxy:synflow", "analytical", False),
    "graded_params": ("nsga2", "constraint", "graded", "params", "analytical", False),
    "graded_train3": ("nsga2", "constraint", "graded", "train:3", "analytical", True),
    "graded_synflow_emp": ("nsga2", "constraint", "graded", "proxy:synflow", "emp", False),
    "graded_train3_emp": ("nsga2", "constraint", "graded", "train:3", "emp", True),
    "graded_train3_seeded": ("nsga2", "constraint", "graded", "train:3", "analytical", True),
}
#: Arms that start generation 0 from the seed architectures of the task.
SEEDED_ARMS = {"graded_train3_seeded"}
ARM_JOB_PREFIX = "NAS Search: "
#: Keys of a GitLab CI file that are not jobs.
NON_JOB_KEYS = {"include", "stages", "variables", "workflow", "default"}

needs_checkout = pytest.mark.skipif(
    not NAS_PIPELINE.exists(), reason="tests run outside the repository checkout"
)


class _Reference:
    """A GitLab ``!reference [job, key]`` tag, kept as the path it points to."""

    def __init__(self, path: list[str]) -> None:
        self.path = path


class _GitlabLoader(yaml.SafeLoader):
    """YAML loader that understands GitLab's ``!reference`` tag."""


_GitlabLoader.add_constructor(
    "!reference", lambda loader, node: _Reference(loader.construct_sequence(node))
)


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.load(path.read_text(), Loader=_GitlabLoader)  # noqa: S506 - a SafeLoader subclass


def _arm_args_module() -> Any:
    spec = importlib.util.spec_from_file_location("nas_arm_args", ARM_ARGS_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


class _Pipeline:
    """The NAS child pipeline with ``extends`` resolved the way GitLab merges it."""

    def __init__(self) -> None:
        self.raw = _load_yaml(NAS_PIPELINE)
        self.templates = {**_load_yaml(SETUP_INCLUDE), **self.raw}
        self.parent = _load_yaml(PARENT_PIPELINE)
        self.text = NAS_PIPELINE.read_text()
        self.jobs = {
            name: self.resolve(name)
            for name in self.raw
            if name not in NON_JOB_KEYS and not name.startswith(".")
        }

    def resolve(self, name: str) -> dict[str, Any]:
        """Merge the job with what it extends: hashes deeply, everything else replaced."""
        job = self.templates[name]
        merged: dict[str, Any] = {}
        for base in _as_list(job.get("extends")):
            assert base in self.templates, f"{name} extends the unknown template {base}"
            self._merge(merged, self.resolve(base))
        self._merge(merged, {k: v for k, v in job.items() if k != "extends"})
        return merged

    def _merge(self, target: dict[str, Any], source: dict[str, Any]) -> None:
        for key, value in source.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                merged = dict(target[key])
                self._merge(merged, value)
                target[key] = merged
            else:
                target[key] = value

    def chain(self, name: str) -> set[str]:
        """All templates a job extends, directly or indirectly."""
        found: set[str] = set()
        for base in _as_list(self.templates[name].get("extends")):
            found |= {base} | self.chain(base)
        return found

    def arm_jobs(self) -> dict[str, dict[str, Any]]:
        return {
            name[len(ARM_JOB_PREFIX) :]: job
            for name, job in self.jobs.items()
            if name.startswith(ARM_JOB_PREFIX)
        }

    def is_conditional(self, name: str) -> bool:
        """Whether the job only exists in some pipelines (a rule with a condition)."""
        return any("if" in rule for rule in self.jobs[name].get("rules", []))

    def script_text(self, name: str) -> str:
        """The script of a job with its ``!reference`` parts expanded."""
        lines: list[str] = []
        for item in self.jobs[name]["script"]:
            if isinstance(item, _Reference):
                template, key = item.path
                lines += [str(line) for line in self.templates[template][key]]
            else:
                lines.append(str(item))
        return "\n".join(lines)


@pytest.fixture(scope="module")
def pipeline() -> _Pipeline:
    return _Pipeline()


@pytest.mark.util
def test_default_ci_space_config_matches_code_defaults() -> None:
    """A changed default in SpaceConfig must be reflected in the CI config (and vice versa)."""
    if not CI_CONFIG.exists():
        pytest.skip(f"{CI_CONFIG} not available (tests run outside the repository checkout)")
    data = json.loads(CI_CONFIG.read_text())
    assert space.SpaceConfig.from_dict(data) == space.SpaceConfig()
    assert data == space.SpaceConfig().to_dict()


@needs_checkout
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


@pytest.mark.util
class TestArms:
    """``ci/nas/arms.json`` and the helper that turns an arm into search options."""

    def test_the_planned_arms_are_defined(self) -> None:
        arms = json.loads(ARMS_FILE.read_text())
        assert set(arms) == set(EXPECTED_ARMS)
        for name, expected in EXPECTED_ARMS.items():
            arm = arms[name]
            settings = (
                arm["algorithm"],
                arm["feasibility"],
                arm["violation"],
                arm["quality"],
                arm["cost_model"],
                arm["gpu"],
            )
            assert settings == expected, name
            assert arm["objectives"] == ["quality", "LUT", "BRAM"], name
            assert arm.get("seeded", False) == (name in SEEDED_ARMS), name

    def test_every_arm_is_a_valid_search(self) -> None:
        """The options of every arm parse as ``finn nas search`` options and configure it."""
        from finn.interface.run_finn import nas_search
        from finn.nas.search import SearchConfig

        module = _arm_args_module()
        arms = module.load_arms()
        assert list(arms) == list(json.loads(ARMS_FILE.read_text()))
        for name, arm in arms.items():
            args = module.search_args(arm)
            context = nas_search.make_context(
                "search", [*args, "--fpga-part", "part", "--target-fps", "1", "out"]
            )
            params = context.params
            config = SearchConfig(
                algorithm=params["algorithm"],
                objectives=params["objectives"].split(","),
                proxy=params["proxy"],
                quality=params["quality"],
                feasibility=params["feasibility"],
                violation=params["violation"],
            )
            assert config.has_quality_objective and "cycles" not in config.objectives, name
            assert config.quality_spec == arm["quality"], name
            # arms that train need a GPU job, the others must not ask for one
            assert (config.train_epochs > 0) == arm["gpu"], name
            assert params["cost_model"] == arm["cost_model"], name
            assert params["seeded"] == (name in SEEDED_ARMS), name
            # proxies are recorded for every arm, so all fronts can be drawn in one plane
            assert params["proxies"] is True, name
            if config.needs_proxies:
                assert config.quality_spec == f"proxy:{config.proxy}", name

    def test_command_line(self, capsys: pytest.CaptureFixture[str]) -> None:
        module = _arm_args_module()
        assert module.main(["--list"]) == 0
        assert capsys.readouterr().out.split() == list(EXPECTED_ARMS)
        assert module.main(["graded_train3_emp"]) == 0
        words = capsys.readouterr().out.split()
        assert words[words.index("--quality") + 1] == "train:3"
        assert words[words.index("--cost-model") + 1] == "emp"
        assert words[words.index("--objectives") + 1] == "quality,LUT,BRAM"
        assert module.main(["--field", "cost_model", "graded_synflow"]) == 0
        assert capsys.readouterr().out.strip() == "analytical"
        assert module.main(["--field", "gpu", "graded_train3"]) == 0
        assert capsys.readouterr().out.strip() == "1"
        assert module.main(["--check", *EXPECTED_ARMS]) == 0
        assert module.main(["--check"]) == 0
        assert capsys.readouterr().out == ""
        assert module.main(["--check", "graded_synflow", "graded_typo"]) == 1
        assert "unknown search arm 'graded_typo'" in capsys.readouterr().err
        assert module.main(["graded_typo"]) == 1
        assert module.main(["--field", "nothing", "graded_synflow"]) == 1


@needs_checkout
@pytest.mark.util
class TestNasPipeline:
    """Structural invariants of ``ci/.gitlab-nas.yml`` (the pipeline itself cannot run here)."""

    def test_stages_exist(self, pipeline: _Pipeline) -> None:
        stages = pipeline.raw["stages"]
        assert len(stages) == len(set(stages))
        for name, job in pipeline.jobs.items():
            assert job.get("stage") in stages, name
            assert job.get("script"), name
            assert "SCHEDULER_PARAMETERS" in job["variables"], name

    def test_references_exist(self, pipeline: _Pipeline) -> None:
        for name, job in pipeline.jobs.items():
            for item in job["script"]:
                if isinstance(item, _Reference):
                    template, key = item.path
                    assert key in pipeline.templates[template], (name, item.path)

    def test_needs_name_existing_jobs(self, pipeline: _Pipeline) -> None:
        stage_index = {stage: i for i, stage in enumerate(pipeline.raw["stages"])}
        for name, job in pipeline.jobs.items():
            needs = job["needs"]
            parent = [need for need in needs if "pipeline" in need]
            # the wheel comes from the Build job of the parent pipeline
            assert [need["job"] for need in parent] == ["Build"], name
            assert "Build" in pipeline.parent
            local = [need for need in needs if "pipeline" not in need]
            assert len({need["job"] for need in local}) == len(local), name
            for need in local:
                assert need["job"] in pipeline.jobs, (name, need["job"])
                # GitLab rejects needs on jobs of later stages
                assert (
                    stage_index[pipeline.jobs[need["job"]]["stage"]] <= stage_index[job["stage"]]
                ), (name, need["job"])
                # a job that is absent from some pipelines can only be an optional need
                assert need.get("optional", False) == pipeline.is_conditional(need["job"]), (
                    name,
                    need["job"],
                )

    def test_arm_jobs_match_the_arms(self, pipeline: _Pipeline) -> None:
        arms = json.loads(ARMS_FILE.read_text())
        jobs = pipeline.arm_jobs()
        assert set(jobs) == set(arms)
        for arm, job in jobs.items():
            name = ARM_JOB_PREFIX + arm
            assert job["variables"]["NAS_ARM"] == arm
            assert job["rules"] == [{"if": f"$NAS_ARMS =~ /(^| ){arm}( |$)/"}]
            assert job["stage"] == "evaluate"
            assert job["artifacts"]["paths"] == ["nas_artifacts/search_$NAS_ARM/"]
            on_gpu = ".nas_node_gpu" in pipeline.chain(name)
            assert on_gpu == arms[arm]["gpu"], name
            assert job["variables"]["NAS_SEARCH_NODE"] == ("gpu" if on_gpu else "cpu")
            assert ("$NAS_GPU_PARTITION" in job["variables"]["SCHEDULER_PARAMETERS"]) == on_gpu

    def test_arm_rules_select_exactly_the_listed_arms(self, pipeline: _Pipeline) -> None:
        """The rule patterns (RE2 syntax, a subset Python shares) match whole names only."""
        arms = list(pipeline.arm_jobs())
        selections = [[], arms, arms[:1], arms[-1:], ["graded_synflow_emp", "graded_train3"]]
        for selection in selections:
            value = " ".join(selection)
            for arm, job in pipeline.arm_jobs().items():
                match = re.fullmatch(r"\$NAS_ARMS =~ /(.*)/", job["rules"][0]["if"])
                assert match is not None
                assert bool(re.search(match.group(1), value)) == (arm in selection), (arm, value)

    def test_downstream_jobs_wait_for_every_arm(self, pipeline: _Pipeline) -> None:
        arm_jobs = {ARM_JOB_PREFIX + arm for arm in pipeline.arm_jobs()}
        for name in ("NAS Export", "NAS Train Fronts", "NAS Rescore", "NAS Report"):
            needed = {need["job"] for need in pipeline.jobs[name]["needs"]}
            assert arm_jobs <= needed, name
        # the report is the last job: it waits for everything else
        report = {need["job"] for need in pipeline.jobs["NAS Report"]["needs"]}
        others = set(pipeline.jobs) - {"NAS Report", "NAS Snapshot"}
        assert others <= report

    def test_jobs_that_handle_partial_results_always_run(self, pipeline: _Pipeline) -> None:
        """A skipped need would start the report before the other jobs finished."""
        for name, job in pipeline.jobs.items():
            if name in ("NAS Snapshot", "NAS Sample") or name.startswith(ARM_JOB_PREFIX):
                continue
            assert [rule.get("when") for rule in job["rules"]] == ["always"], name
            assert job["artifacts"]["when"] == "always", name

    def test_gpu_jobs_have_a_long_timeout(self, pipeline: _Pipeline) -> None:
        gpu_jobs = []
        for name, job in pipeline.jobs.items():
            if "$NAS_GPU_PARTITION" in job["variables"]["SCHEDULER_PARAMETERS"]:
                gpu_jobs.append(name)
                assert "--gres $NAS_GPU_GRES" in job["variables"]["SCHEDULER_PARAMETERS"], name
                assert job.get("timeout") == "24h", name
        assert {"NAS Ground Truth", "NAS Train Fronts", "NAS Rescore", "NAS Long Training"} <= set(
            gpu_jobs
        )

    def test_variables_are_declared(self, pipeline: _Pipeline) -> None:
        """Every NAS_* variable a job uses is declared, forwarded or set by the scripts."""
        used = set(re.findall(r"\$\{?(NAS_[A-Z0-9_]+)", pipeline.text))
        declared = set(pipeline.parent["variables"]) | set(pipeline.raw["variables"])
        for job in pipeline.templates.values():
            if isinstance(job, dict):
                declared |= set(job.get("variables", {}))
        assigned = set(re.findall(r"^\s*(?:export )?(NAS_[A-Z0-9_]+)=", pipeline.text, re.M))
        assert used - declared - assigned == set()
        # no knob of the parent pipeline is left without a user
        used |= set(re.findall(r"\$\{?(NAS_[A-Z0-9_]+)", FIDELITY_PIPELINE.read_text()))
        knobs = {name for name in pipeline.parent["variables"] if name.startswith("NAS_")}
        assert knobs - used == set()

    def test_commands_and_their_options(self, pipeline: _Pipeline) -> None:
        """The command lines carry the options the final-evaluation setup relies on."""
        env = "\n".join(str(line) for line in pipeline.raw[".nas_env"]["script"])
        oracle = re.search(r'NAS_ORACLE="([^"]*)"', env)
        assert oracle is not None
        for option in ("--fpga-part $NAS_FPGA_PART", "--require-target-met", "--target-fps"):
            assert option in oracle.group(1)
        assert "--board" not in oracle.group(1)  # only added when NAS_BOARD is set
        assert 'NAS_DATA="--data-root $OTUS_NAS_DATASET_DIR/$NAS_TASK"' in env
        assert 'export FINN_NAS_DATA_CACHE="$PATH_WORKDIR/' in env
        sample = pipeline.script_text("NAS Sample")
        assert "finn nas sample $NAS_COMMON $NAS_ORACLE $NAS_QOR --cost-model analytical" in sample
        search = pipeline.script_text(ARM_JOB_PREFIX + "graded_synflow")
        assert "finn nas search $NAS_COMMON $NAS_ORACLE $NAS_QOR $NAS_DATA $NAS_SPACE" in search
        assert "--cost-model" not in search.split("finn nas search")[1]  # comes from the arm
        assert '"$NAS_RUN/search_$NAS_ARM"' in search
        for name, command in (
            ("NAS Snapshot", "$NAS_CMD_SNAPSHOT"),
            ("NAS Train Fronts", "$NAS_CMD_TRAIN_FRONTS"),
            ("NAS Rescore", "$NAS_CMD_RESCORE"),
        ):
            assert command in pipeline.script_text(name), name
        # the snapshot only exists with model sets, re-scoring and the study only on request
        assert pipeline.jobs["NAS Snapshot"]["rules"] == [
            {"if": "$NAS_QOR_SETS || $NAS_RESCORE_SETS"}
        ]
        assert pipeline.jobs["NAS Rescore"]["rules"][0]["if"] == "$NAS_RESCORE_SETS"
        assert pipeline.jobs["NAS Long Training"]["rules"][0]["if"] == "$NAS_LONG_TRAIN_EPOCHS"

    def test_parent_pipeline_triggers_the_child(self, pipeline: _Pipeline) -> None:
        bridge = pipeline.parent["NAS (Manual)"]
        assert bridge["trigger"]["include"] == "ci/.gitlab-nas.yml"
        assert bridge["trigger"]["forward"]["pipeline_variables"] is True
        variables = pipeline.parent["variables"]
        arms = json.loads(ARMS_FILE.read_text())
        assert set(variables["NAS_ARMS"]["value"].split()) <= set(arms)
        assert variables["NAS_FPGA_PART"]["value"] == "xczu28dr-ffvg1517-2-e"
        assert variables["NAS_CLK_PERIOD_NS"]["value"] == "5"
        for name in ("NAS_QOR_SETS", "NAS_RESCORE_SETS", "NAS_LONG_TRAIN_EPOCHS", "NAS_BOARD"):
            assert variables[name]["value"] == "", name

    def test_fidelity_pipeline(self, pipeline: _Pipeline) -> None:
        """The fidelity child pipeline is triggered by its own variable, in place of the rest."""
        bridge = pipeline.parent["NAS Fidelity (Manual)"]
        assert bridge["trigger"]["include"] == "ci/.gitlab-nas-fidelity.yml"
        assert bridge["trigger"]["forward"]["pipeline_variables"] is True
        assert pipeline.parent["variables"]["NAS_FIDELITY"]["value"] == ""
        child = _load_yaml(FIDELITY_PIPELINE)
        job = child["NAS Fidelity"]
        assert job["stage"] in child["stages"]
        assert job["extends"] in _load_yaml(SETUP_INCLUDE)
        script = "\n".join(part for part in job["script"] if isinstance(part, str))
        assert "finn nas fidelity" in script and "--rescored" in script
        # a NAS experiment or fidelity pipeline runs neither the test suite nor the benchmarks
        for name, job in pipeline.parent.items():
            if not isinstance(job, dict) or "rules" not in job or name.startswith("NAS"):
                continue
            conditions = " ".join(str(rule.get("if", "")) for rule in job["rules"])
            if "$NAS_CFG" in conditions:
                assert "$NAS_FIDELITY" in conditions, name
