"""Run FINN+."""

# ruff: noqa: PIE790, ARG001
from __future__ import annotations

import click
import inspect
import json
import mashumaro.exceptions
import os
import rich
import shlex
import shutil
import subprocess
import sys
import yaml
from pathlib import Path
from rich.console import Console
from rich.prompt import Confirm, IntPrompt, Prompt
from typing import TYPE_CHECKING, Any, cast

import finn.util.settings
import finn.xsi
from finn.interface import DEBUG, IS_POSIX
from finn.interface.interface_utils import (
    NullablePath,
    error,
    resolve_module_path,
    set_synthesis_tools_paths,
    status,
    warning,
)
from finn.interface.manage_deps import DependencyUpdater
from finn.interface.manage_tests import resolve_tests_dir, run_test
from finn.interface.settings import FINN_ROOT, FINNSettings
from finn.util.exception import FINNUserError
from finn.util.multiprocessing import configure_start_method

if TYPE_CHECKING:
    from collections.abc import Callable


def edit_file(p: Path) -> None:
    """Try to open the given file in the editor of choice. If none is found exit."""
    editor = None
    if "EDITOR" in os.environ:
        editor = os.environ["EDITOR"]
    else:
        rich.print("[italic grey46]You have no $EDITOR defined. Trying fallbacks.[/italic grey46]")
        for candidate in ["nano", "vim", "nvim", "emacs"]:
            if shutil.which(candidate) is not None:
                editor = candidate
                break
    if editor is None:
        rich.print("No editor found. Please edit the file manually: " + str(p))
        sys.exit(1)
    subprocess.run(shlex.split(f"{editor} {p}"))


def output(f: Callable) -> Callable[..., Any]:
    """Add a click parameter named --output (-o) that defaults to
    None if the param is empty, and a path otherwise."""
    return click.option("--output", "-o", "output", default="", type=NullablePath())(f)


def finn_deps(f: Callable) -> Callable[..., Any]:
    """Add a click parameter named --dependency-path (-d) (finn_deps) that defaults to
    None if the param is empty, and a path otherwise."""
    return click.option("--dependency-path", "-d", "finn_deps", default="", type=NullablePath())(f)


def finn_deps_definitions(f: Callable) -> Callable[..., Any]:
    """Add a click parameter named --dependency-definitions (-D) (finn_deps_definitions) that defaults to
    None if the param is empty, and a path otherwise."""  # noqa
    return click.option(
        "--dependency-definitions", "-D", "finn_deps_definitions", default="", type=NullablePath()
    )(f)


def finn_build_dir(f: Callable) -> Callable[..., Any]:
    """Add a click parameter named --build-path (-b) (finn_build_dir) that defaults to
    None if the param is empty, and a path otherwise."""
    return click.option(
        "--build-path",
        "-b",
        "finn_build_dir",
        help="Specify a build temp path of your choice",
        default="",
        type=NullablePath(),
    )(f)


def flow_config(f: Callable) -> Callable[..., Any]:
    """Add a click parameter named config (type pathlib.Path)."""
    return click.argument(
        "flow_config",
        type=click.Path(
            exists=True, file_okay=True, dir_okay=False, resolve_path=True, path_type=Path
        ),
    )(f)


def model(f: Callable) -> Callable[..., Any]:
    """Add a click parameter named model (type pathlib.Path)."""
    return click.argument(
        "model",
        required=False,
        type=click.Path(
            exists=True, file_okay=True, dir_okay=False, resolve_path=True, path_type=Path
        ),
    )(f)


def verify_input(f: Callable) -> Callable[..., Any]:
    """Add a click parameter named verify_input (type NullablePath)."""
    return click.option(
        "--verify-input",
        default="",
        help="Path to .npy  file that will be used as the input for verification.",
        type=NullablePath(),
    )(f)


def verify_output(f: Callable) -> Callable[..., Any]:
    """Add a click parameter named verify_output (type NullablePath)."""
    return click.option(
        "--verify-output",
        default="",
        help="Path to .npy  file that will be used as the expected output for verification.",
        type=NullablePath(),
    )(f)


def num_default_workers(f: Callable) -> Callable[..., Any]:
    """Add a click parameter called --num-workers (-n) (num_default_workers). Defaults to -1."""
    return click.option(
        "--num-default-workers",
        "-n",
        "num_default_workers",
        help="Number of parallel workers for FINN to use. When -1, automatically use 75% of cores",
        default="",
        show_default=True,
    )(f)


def skip_dep_update(f: Callable) -> Callable[..., Any]:
    """Add a click parameter called --skip-dep-update (-s). Defaults to False."""
    return click.option(
        "--skip-dep-update",
        "-s",
        is_flag=True,
        help="Skip the dependency update for this run. To skip it by default, set "
        "AUTOMATIC_DEPENDENCY_UPDATES to false in the settings file or the environment.",
    )(f)


def accept_defaults(f: Callable) -> Callable[..., Any]:
    """Add a click parameter called --accept-defaults. Defaults to False."""
    return click.option(
        "--accept-defaults",
        is_flag=True,
        help="If set, skip the setup wizard in case that no settings files were found.",
    )(f)


def tests_path(f: Callable) -> Callable[..., Any]:
    """Add a click parameter called --tests-path (tests_path) that defaults to None if the
    param is empty, and a path otherwise."""
    return click.option(
        "--tests-path",
        "tests_path",
        help=(
            "Directory of the FINN+ test suite, i.e. the tests/ directory of a repository "
            "checkout (the suite is not part of the pip package). Defaults to ./tests of the "
            "current directory."
        ),
        default="",
        type=NullablePath(),
    )(f)


def batch(f: Callable) -> Callable[..., Any]:
    """Add a click parameter called --batch. Defaults to False."""
    return click.option(
        "--batch",
        is_flag=True,
        help="Use FINN+ in batch mode (non-interactive). Disables live consoles."
        " This forces --accept defaults"
        " and disables the wizards!",
    )(f)


def run_flow_wizard() -> None:
    """Interactively create a flow config with the user and save it."""
    try:
        from finn.builder.build_dataflow_config import (
            DataflowBuildConfig,
            LogLevel,
            ShellFlowType,
            default_build_dataflow_steps,
        )
    except ImportError:
        error(
            "Please run the setup before configuring a flow. "
            "Run 'finn deps update' to install all necessary dependencies."
        )
        sys.exit(1)

    dfbc = DataflowBuildConfig()
    console = Console()
    console.clear()
    console.print("[bold green]Welcome to FINN+s configuration wizard.[/bold green]\n")
    console.print("[bold]Core[/bold]")
    console.rule()
    modelpath = Prompt.ask(
        "What is the path to your ONNX model?\n"
        "[italic grey46](You can leave this blank for a more compiler style "
        "interface or if you want to avoid hardcoding the model for a certain "
        "configruation. In this case you'd pass the model "
        "when calling FINN+: 'finn build cfg.yaml model.onnx')[/italic grey46] "
        "\nModel"
    )
    if modelpath != "":
        dfbc.model_path = Path(modelpath)
    console.print()
    output_path = Prompt.ask(
        "Where do you want to store the results of the flow, relative to the configuration file?",
        default="build_output",
    )
    dfbc.output_dir = output_path
    if dfbc.output_dir == "":
        console.print("[red]Please specify a valid path for the output directory[/red]")
        sys.exit(1)
    console.print()
    flow = IntPrompt.ask(
        "How much of the flow do you want to execute?\n"
        "1) Run until nodes are folded and first estimates are available\n"
        "2) Run until a stitched IP of synthesized cores is available\n"
        "3) Run until a full accelerator bitstream is available. (This will take "
        "a significant amount of time)",
        default=3,
        choices=["1", "2", "3"],
    )
    final_step_lookup = {
        1: "step_generate_estimate_reports",
        2: "step_measure_rtlsim_performance",
        3: "step_deployment_package",
    }
    dfbc.steps = default_build_dataflow_steps[
        : default_build_dataflow_steps.index(final_step_lookup[flow]) + 1
    ]
    console.print()
    loglevel = Prompt.ask(
        "What log level do you want to see during execution? (every log level "
        "includes all previous levels, for example DEBUG includes INFO)? ",
        default="WARNING",
        choices=["ERROR", "WARNING", "INFO", "DEBUG"],
    )
    dfbc.console_log_level = LogLevel(loglevel)
    console.print()
    dfbc.verbose = Confirm.ask("Do you want verbose output?", default=False)
    console.print()
    console.print("[bold]FPGA Settings[/bold]")
    console.rule()
    select_board = Confirm.ask(
        "Do you want to specify a board, or the FPGA part directly? (yes=board)"
    )
    if select_board:
        dfbc.board = Prompt.ask("Board")
    else:
        dfbc.fpga_part = Prompt.ask("FPGA Part")
    console.print()
    shell = Prompt.ask(
        "Which shell type would you like to use? (can be left empty, "
        "if no bitstream will be generated)",
        choices=["alveo", "zynq"] + ([""] if flow != 3 else []),
    )
    if shell == "alveo":
        dfbc.shell_flow_type = ShellFlowType.VITIS_ALVEO
    elif shell == "zynq":
        dfbc.shell_flow_type = ShellFlowType.VIVADO_ZYNQ
    console.print()

    clk_ns_str = Prompt.ask(
        "What clock frequency should Vivado target? (specify in ns or MHz: e.g. 7.0ns or 125mhz)"
    )
    if "ns" in clk_ns_str:
        dfbc.synth_clk_period_ns = float(clk_ns_str.replace("ns", ""))
    elif "mhz" in clk_ns_str:
        dfbc.synth_clk_period_ns = 1000.0 / float(clk_ns_str.replace("mhz", ""))
    else:
        console.print(
            "[red]Unknown unit. Please specify according to the instructions above![/red]"
        )
        sys.exit(1)
    console.print("\n[bold]Accelerator Settings[/bold]")
    console.rule()
    fps = IntPrompt.ask(
        "What target FPS should the accelerator achieve? (Leave at 0 to omit)", default=0
    )
    if fps != 0:
        dfbc.target_fps = fps
    console.print()
    dfbc.mvau_wwidth_max = IntPrompt.ask(
        "What mvau_wwidth_max value should the accelerator have?", default=dfbc.mvau_wwidth_max
    )
    console.print()
    console.print()
    console.rule()
    path = Path(
        Prompt.ask("Where do you want to save this flow configuration?", default="cfg.yaml")
    )
    with path.open("w+") as f:
        f.write(cast("str", dfbc.to_yaml()))
    console.print(
        "[green]You flow configuration has been saved. There are many more options to be set, "
        "this was just the minimal setup. Feel free to adjust the config further.[/green]"
    )


def run_setup_wizard(settings: FINNSettings) -> None:
    """Interactively ask the user to confirm / change / reject the default settings if no
    settings file was found. Saves the edited settings.
    IMPORTANT: This method does not check whether the file exists, or if the passed settings
    contain the default values. It simply runs the wizard without questions.
    """
    console = Console()
    console.clear()
    console.print(
        "[bold green]Welcome to FINN+.\nIt seems that you don't have a "
        "settings.yaml file yet (or you started this wizard manually). If this "
        "is on purpose, restart FINN+ with --accept-defaults to skip the "
        "wizard and use the predefined "
        "default values. Otherwise follow the next instructions.[/bold green]\n"
    )
    console.print(
        "[italic grey46]FINN+ reads its settings from the first of these files that exists: "
        f"$FINN_SETTINGS, settings.yaml in the FINN+ root ({FINN_ROOT}), or "
        "~/.finn/settings.yaml. A settings file is optional, and ~/.finn/ is only the "
        "default for installed packages. In a development checkout you can keep the "
        "settings.yaml in the repository root instead.[/italic grey46]\n"
    )
    do_setup = Confirm.ask("Continue?")
    if not do_setup:
        return
    console.clear()
    console.print(
        "[bold]FINN_BUILD_DIR[/bold] stores the location of the path at "
        "which FINN puts temporary files "
        "generated during the build. If a relative path is given, the "
        "path is searched for from the provided "
        "model path.\n"
    )
    settings.finn_build_dir = Prompt.ask("FINN_BUILD_DIR", default="FINN_TMP")
    console.clear()
    console.print(
        "[bold]FINN_DEPS[/bold] points to the location of the FINN dependency "
        "directory. If relative, this path is "
        "searched for from the root of the used FINN repository / installation.\n"
    )
    settings.finn_deps = Prompt.ask("FINN_DEPS", default="finn_deps")
    console.clear()
    console.print(
        "[bold]FINN_DEPS_DEFINITIONS[/bold] points to the YAML file "
        "containing the dependency definitions. These are "
        "normally placed as external_dependencies.yaml in the FINN+ root.\n"
    )
    settings.finn_deps_definitions = Prompt.ask(
        "FINN_DEPS_DEFINITIONS", default="external_dependencies.yaml"
    )
    console.clear()
    console.print(
        "[bold]NUM_DEFAULT_WORKERS[/bold] specifies the number of "
        "workers to use in multithreaded contexts. By default "
        "if not set, this is set to 75% of your available CPU cores.\n"
        "Set this to -1 to leave this to automatic detection for each new run.\n"
        f"(Automatic detection would have set this to {settings.num_default_workers}).\n"
    )
    settings.num_default_workers = IntPrompt.ask("NUM_DEFAULT_WORKERS", default=-1)
    console.clear()
    console.print(
        "[bold]AUTOMATIC_DEPENDENCY_UPDATES[/bold] specifies whether FINN+ "
        "will try to update the dependencies every time "
        "it is run. For fast iteration it is recommended to be turned off, but on otherwise.\n"
    )
    settings.automatic_dependency_updates = Confirm.ask(
        "AUTOMATIC_DEPENDENCY_UPDATES?", default=settings.automatic_dependency_updates
    )
    console.clear()
    console.print(
        "[bold]DEPS_GIT_TIMEOUT[/bold] specifies how many seconds the "
        "update waits until a Git dependency is fetched.\n"
    )
    settings.deps_git_timeout = IntPrompt.ask("DEPS_GIT_TIMEOUT", default=settings.deps_git_timeout)
    console.clear()
    console.print(
        "[italic]Some other settings were automatically inferred from your setup. "
        "They are listed below. These are generated when starting FINN and dependent on "
        "the current running installation and will thus not be saved into your (global) settings."
    )
    console.print(f"[bold]FINN_CUSTOM_HLS[/bold]: {settings.finn_custom_hls}")
    console.print(f"[bold]FINN_RTLLIB[/bold]: {settings.finn_rtllib}")
    console.print(
        "\n\n[bold green]Please check your edited settings and confirm them "
        "(Relative paths will be displayed as the absolute paths they would be "
        "extended to when starting FINN+ from here).[/bold green]"
    )
    console.print(f"[bold]FINN_BUILD_DIR[/bold]: {settings.finn_build_dir}")
    console.print(f"[bold]FINN_DEPS[/bold]: {settings.finn_deps}")
    console.print(f"[bold]FINN_DEPS_DEFINITIONS[/bold]: {settings.finn_deps_definitions}")
    console.print(f"[bold]NUM_DEFAULT_WORKERS[/bold]: {settings.num_default_workers}")
    console.print(
        f"[bold]AUTOMATIC_DEPENDENCY_UPDATES[/bold]: {settings.automatic_dependency_updates}"
    )
    console.print(f"[bold]DEPS_GIT_TIMEOUT[/bold]: {settings.deps_git_timeout}")
    console.print()
    do_save = Confirm.ask("Do you want to save these settings ")
    if not do_save:
        console.print(
            "[bold orange3]The settings were not saved. Either restart the wizard,"
            " or pass --accept-defaults to FINN.[/bold orange3]"
        )
        return
    where = Path(
        Prompt.ask(
            "Where do you want to save these settings? (FINN+ finds them at $FINN_SETTINGS, "
            "in the FINN+ root or in ~/.finn/)",
            default=str(settings.get_path()),
        )
    )
    settings.save(True, where)
    console.print(
        "[bold green]Settings written. Please restart FINN+ for the changes "
        "to take effect.[/bold green]"
    )
    console.rule()


# Marks that we already replaced the process image to fix up LD_LIBRARY_PATH, so
# a search path that still comes back incomplete cannot send us into an exec loop.
_LD_REEXEC_MARKER = "_FINN_LD_LIBRARY_PATH_REEXEC"


def xilinx_ld_library_paths() -> list[str]:
    """Collect the library directories needed to load the Xilinx simulation libraries.

    Returns an empty list if the Xilinx environment has not been sourced.
    """
    vivado_path = os.environ.get("XILINX_VIVADO")
    if vivado_path is None:
        return []
    paths = ["/lib/x86_64-linux-gnu/", f"{vivado_path}/lib/lnx64.o"]
    # XILINX_HLS resolves to the right fpo_v7_1-containing directory on both
    # pre-2024.2 (separate Vitis_HLS/VERSION tree) and 2024.2+ (merged into
    # Vitis/VERSION) installs, unlike XILINX_VITIS which only does so post-2024.2
    hls_path = os.environ.get("XILINX_HLS")
    if hls_path is not None:
        paths.append(f"{hls_path}/lnx64/tools/fpo_v7_1")
    return paths


def prepend_ld_library_paths(paths: list[str]) -> bool:
    """Prepend the missing entries of paths to LD_LIBRARY_PATH. True if it changed."""
    current = os.environ.get("LD_LIBRARY_PATH", "")
    current_paths = current.split(os.pathsep) if current else []
    missing = [p for p in paths if p not in current_paths]
    if not missing:
        return False
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(missing + current_paths)
    return True


def ensure_ld_library_path() -> None:
    """Put the Xilinx library paths into LD_LIBRARY_PATH, restarting FINN+ if necessary.

    ld.so reads LD_LIBRARY_PATH once, while the process starts, so assigning to
    os.environ only ever affects subprocesses (xelab, xvlog, pytest, ...). The
    finn_xsi pybind11 extension however dlopens the XSI simulator kernel inside
    *this* process, and the kernel's transitive dependencies (libxv_wavedata.so
    and friends) are resolved against the search path the loader captured at
    startup. An RPATH on xsi.so does not fix that: it is consulted for the direct
    dlopen only, not for the dependencies of the library that dlopen brings in.
    So the process image has to be replaced by one that starts out with the
    corrected environment.
    """
    paths = xilinx_ld_library_paths()
    if not paths or not prepend_ld_library_paths(paths):
        return

    if os.environ.get(_LD_REEXEC_MARKER) == "1":
        # Something outside of our control keeps resetting the search path.
        # Carry on rather than restarting forever - subprocesses still work.
        warning(
            "LD_LIBRARY_PATH is still missing the Xilinx library paths after "
            "restarting FINN+. In-process RTL simulation via finn_xsi may fail."
        )
        return

    # Only argv[0] pointing at a script can be handed back to the interpreter,
    # which rules out "python -c ..." style invocations.
    if not Path(sys.argv[0]).is_file():
        warning(
            f"Cannot restart FINN+ to apply LD_LIBRARY_PATH because {sys.argv[0]} "
            "is not a script. In-process RTL simulation via finn_xsi may fail."
        )
        return

    os.environ[_LD_REEXEC_MARKER] = "1"
    # Anything still sitting in the buffers is discarded by execve, which would
    # swallow the import time output (XSI auto install, ...) whenever stdout is
    # a pipe rather than a terminal.
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(sys.executable, [sys.executable, *sys.argv], os.environ)


def prepare_finn(
    settings: FINNSettings,
    accept_defaults: bool,
    batch: bool = False,
    create_build_dir: bool = True,
) -> None:
    """Prepare FINN to run."""
    if not settings.settingsfile_exists() and not accept_defaults:
        run_setup_wizard(settings)
        sys.exit(0)
    if not settings.finn_deps_definitions.exists():
        error(f"FINN dependency definition file does not exist: {settings.finn_deps_definitions}")
        sys.exit(1)
    status(
        f"{'[SETTINGS FILE]':<32} {settings.get_path()!s:<50} "
        f"{'(not written)' if not settings.settingsfile_exists() else ''}"
    )
    status(f"{'[FINN BUILD DIRECTORY]':<32} {settings.finn_build_dir!s:<50}")
    status(f"{'[DEPENDENCY PATH]':<32} {settings.finn_deps!s:<50}")
    status(f"{'[DEPENDENCY DEFINITIONS PATH]':<32} {settings.finn_deps_definitions!s:<50}")
    status(f"{'[NUM WORKERS]':<32} {settings.num_default_workers!s:<50}")
    finn.util.settings._SETTINGS = settings  # noqa

    # Select the configured multiprocessing start method and pre-start any daemon
    # now, while single-threaded, so a later Pool()/Process() call can't race
    # the bootstrap against some other library's (e.g. filelock's) fork-safety
    # machinery. Then verify (and if needed, build/rebuild) XSI for the currently
    # loaded Vivado version, also now, once, before any parallel work
    # (multiprocessing.Pool / pytest-xdist workers) gets a chance to import
    # finn.xsi transitively.
    configure_start_method()

    try:
        finn.xsi.ensure_available()
    except FINNUserError:
        error(
            "XSI is not available. For details regarding this error, "
            "check previous outputs and logs. "
            "Also make sure that your current Python version matches "
            "the version you installed FINN+ with. "
            "Use 'finn deps update --force' to delete all dependencies and force a re-installation."
        )
        sys.exit(1)

    if "PYTHONPATH" not in os.environ:
        os.environ["PYTHONPATH"] = ""

    # Create FINN_BUILD_DIR if it doesnt exist yet
    if not settings.finn_build_dir.exists() and create_build_dir:
        settings.finn_build_dir.mkdir()

    # Update / Install all dependencies
    try:
        updater = DependencyUpdater(
            dependency_location=settings.finn_deps,
            dependency_definition_file=settings.finn_deps_definitions,
            git_timeout_s=settings.deps_git_timeout,
            non_interactive=batch,
        )
        if settings.automatic_dependency_updates:
            updater.update()
        else:
            outdated = updater.get_outdated_dependencies()
            all_deps = updater.deps.get_all_dependencies()
            warning(f"Skipping dependency updates! (Outdated dependencies: {', '.join(outdated)})")
            if set(outdated) == set(all_deps):
                warning(
                    "It seems that [italic bold]all[/italic bold] dependencies are oudated. "
                    "Consider running `finn deps update` before continuing!",
                    critical=True,
                )
    except FINNUserError as e:
        error(f"FINN ERROR: {e}")
        sys.exit(1)

    # Check synthesis tools
    set_synthesis_tools_paths()

    # Set LD_LIBRARY_PATH for the subprocesses spawned from here (xelab, xvlog,
    # pytest, ...). For this process it has normally already been fixed up by
    # ensure_ld_library_path() in main(), which is what the in-process finn_xsi
    # extension depends on - see there for why setting it here is not enough.
    prepend_ld_library_paths(xilinx_ld_library_paths())

    # Automatically set XILINX_LOCAL_USER_DATA to avoid issues later on
    if "XILINX_LOCAL_USER_DATA" in os.environ and os.environ["XILINX_LOCAL_USER_DATA"] != "no":
        warning(
            "It seems that you have set XILINX_LOCAL_USER_DATA to a value other "
            "than 'no'. In some cases this might cause permission issues with the "
            "XilinxTclStore during synthesis."
        )
    elif "XILINX_LOCAL_USER_DATA" not in os.environ:
        status(
            "Setting XILINX_LOCAL_USER_DATA=no to avoid possible issues. "
            "To overwrite this behaviour, set the variable manually before starting FINN."
        )
        os.environ["XILINX_LOCAL_USER_DATA"] = "no"

    # TODO: these are deprecated and mostly intended as fallback
    # e.g., still used in templates.py
    os.environ["FINN_RTLLIB"] = resolve_module_path("finn-rtllib")
    os.environ["FINN_CUSTOM_HLS"] = resolve_module_path("custom_hls")


@click.group(
    help='Produce hardware designs from ONNX models. To get started use "finn build" '
    "(or run or auto) to start a FINN flow.",
    invoke_without_command=True,
)
@click.option("--version", "-v", is_flag=True)
def main_group(version: bool) -> None:
    """Main click group."""  # noqa
    if version:
        from importlib.metadata import version as package_version

        finn_version = package_version("finn-plus")
        if finn_version == "0.0.0" and (FINN_ROOT / ".git").exists():
            # Development installs without poetry-dynamic-versioning keep the placeholder
            # version of pyproject.toml, so describe the checked-out commit instead
            try:
                described = subprocess.run(
                    ["git", "-C", str(FINN_ROOT), "describe", "--tags", "--always", "--dirty"],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
                finn_version = f"{described} (development installation)"
            except (OSError, subprocess.CalledProcessError):
                pass
        print("FINN+ " + finn_version + "\n")
        sys.exit()
    else:
        ctx = click.get_current_context()
        if ctx.invoked_subcommand is None:
            print(ctx.get_help())
            sys.exit()


def get_function_args() -> dict:
    """Return key-values for the calling functions arguments. Filtered, so that no
    arguments accidentally get returned.
    """
    caller = inspect.stack()[1].frame
    args = inspect.getargvalues(caller).args
    d = {arg: caller.f_locals[arg] for arg in args}
    allowed = [
        "finn_deps",
        "finn_deps_definitions",
        "finn_build_dir",
        "num_default_workers",
        "flow_config",
    ]
    keys = list(d.keys())
    for key in keys:
        if key == "num_default_workers" and d[key] == "":
            del d[key]
        if key not in allowed:
            del d[key]
    return d


def read_model_path(flowconfig: Path) -> Path | None:
    """Try to read the model path from the flow config."""
    if flowconfig.suffix in [".yaml", ".yml"]:
        with flowconfig.open() as f:
            data: dict = yaml.load(f, yaml.Loader)
    elif flowconfig.suffix == ".json":
        data: dict = json.loads(flowconfig.read_text())
    else:
        raise FINNUserError(
            "Pass the flowconfig either as a YAML (.yaml, .yml) or JSON (.json) file!"
        )
    np = data.get("model_path")
    if np is None:
        return None
    p = Path(np)
    if p.is_absolute():
        return p
    return Path.cwd() / p


# The build function is separated from its command so that it can be reused
# without decorators in other commands
def _build(
    output: Path | None,
    accept_defaults: bool,
    finn_deps: Path | None,
    finn_deps_definitions: Path | None,
    finn_build_dir: Path | None,
    verify_input: Path | None,
    verify_output: Path | None,
    num_default_workers: int,
    skip_dep_update: bool,
    start: str,
    stop: str,
    batch: bool,
    flow_config: Path,
    model: Path | None,
) -> None:
    """Click command line option to build a FINN flow from a YAML config and an ONNX model."""
    # Check for the model path in the DFBC in case we dont pass one over CLI
    if model is None:
        mp = read_model_path(flow_config)
        if mp is None:
            error(
                "Please pass the model either via CLI or by setting model_path in your flow config!"
            )
            sys.exit(1)
        else:
            model = mp
    status(f"Starting FINN build with config {flow_config.name} and model {model.name}!")
    if finn_build_dir is not None:
        finn_build_dir = finn_build_dir.expanduser().absolute()
        finn_build_dir.mkdir(parents=True, exist_ok=True)
    if finn_deps is not None:
        finn_deps = finn_deps.expanduser().absolute()
    if finn_deps_definitions is not None:
        finn_deps_definitions = finn_deps_definitions.expanduser().absolute()
    settings = FINNSettings.init(
        auto_set_environment_vars=True,
        automatic_dependency_updates=False if skip_dep_update else None,
        **get_function_args(),
    )
    prepare_finn(settings, accept_defaults or batch, batch)

    # Can import from finn now, since all deps are installed
    # and all environment variables are set correctly
    from finn.builder.build_dataflow import build_dataflow_cfg, get_logfile_path
    from finn.builder.build_dataflow_config import DataflowBuildConfig

    status("Creating dataflow build config...")

    # Create the build config
    dfbc: DataflowBuildConfig
    try:
        if flow_config.suffix not in [".json", ".yaml", ".yml"]:
            error(
                f"Unknown config file type: {flow_config.name}. "
                f"Valid formats are: .json, .yml, .yaml"
            )
            sys.exit(1)
        dfbc = DataflowBuildConfig.construct_from(flow_config)
    except mashumaro.exceptions.ExtraKeysError as e:
        error(
            f"The following keys were found in your config, "
            f"but are not known DataflowBuildConfig options: \n\t{', '.join(e.extra_keys)}"
        )
        sys.exit(1)
    except FileNotFoundError:
        error(f"The flow configuration file could not be found at {flow_config}.")
        sys.exit(1)

    if dfbc is None:
        error("Failed to generate dataflow build config!")
        sys.exit(1)

    # Append the model path
    dfbc.model_path = model

    # Set start and stop steps
    if dfbc.start_step is None and start != "":
        dfbc.start_step = start
    if dfbc.stop_step is None and stop != "":
        dfbc.stop_step = stop

    # Set output directory to where the config lies, not where FINN lies
    if output is not None:
        dfbc.output_dir = str(Path(output).expanduser().absolute())
    if not Path(dfbc.output_dir).is_absolute():
        dfbc.output_dir = str((flow_config.parent / Path(dfbc.output_dir).expanduser()).absolute())
    status(f"Output directory is {dfbc.output_dir}")

    # Set verification steps
    # Override paths to verification input/output if specified
    if verify_input is not None:
        dfbc.verify_input_npy = verify_input

    if verify_output is not None:
        dfbc.verify_expected_output_npy = verify_output

    # Add path of config to sys.path so that custom steps can be found
    sys.path.append(str(flow_config.parent.absolute()))

    # Override paths to verification input/output if specified
    if verify_input is not None:
        dfbc.verify_input_npy = verify_input

    if verify_output is not None:
        dfbc.verify_expected_output_npy = verify_output

    # Override the output directory if specified
    if output is not None:
        dfbc.output_dir = output

    Console().rule(
        f"[bold cyan]Running FINN with config[/bold cyan][bold orange1] "
        f"{flow_config.name}[/bold orange1][bold cyan] on model [/bold cyan]"
        f"[bold orange1]{model.name}[/bold orange1]"  # type: ignore
    )
    # Attempt to work around onnxruntime issue on Slurm-managed clusters:
    # See https://github.com/microsoft/onnxruntime/issues/8313
    # This seems to happen only when assigned CPU cores are not contiguous
    import onnxruntime as ort

    _default_session_options = ort.capi._pybind_state.get_default_session_options()  # type: ignore # noqa

    def get_modified_session_options():  # noqa
        """Return onnxruntime session options with modified thread numbers."""
        _default_session_options.inter_op_num_threads = int(settings.num_default_workers)
        _default_session_options.intra_op_num_threads = int(settings.num_default_workers)
        return _default_session_options

    if "SLURM_JOB_ID" in os.environ:
        status(
            f"SLURM usage detected. Setting onnxruntime inter/intra-op-num-threads to "
            f"{settings.num_default_workers}"
        )
        ort.capi._pybind_state.get_default_session_options = get_modified_session_options  # type: ignore # noqa
    if build_dataflow_cfg(str(model), dfbc) != 0:
        error(f"FINN build failed. See the build log at {get_logfile_path(dfbc)}")
        sys.exit(1)


@click.command(help="Build a hardware design")
@output
@accept_defaults
@finn_deps
@finn_deps_definitions
@finn_build_dir
@flow_config
@model
@verify_input
@verify_output
@num_default_workers
@skip_dep_update
@click.option(
    "--start",
    default="",
    help="If no start_step is given in the dataflow build config, "
    "this starts the flow from the given step.",
)
@click.option(
    "--stop",
    default="",
    help="If no stop_step is given in the dataflow build config, "
    "this stops the flow at the given step.",
)
@batch
def build(
    output: Path | None,
    accept_defaults: bool,
    finn_deps: Path | None,
    finn_deps_definitions: Path | None,
    finn_build_dir: Path | None,
    verify_input: Path | None,
    verify_output: Path | None,
    num_default_workers: int,
    skip_dep_update: bool,
    start: str,
    stop: str,
    batch: bool,
    flow_config: Path,
    model: Path | None,
) -> None:
    """Launch a FINN hardware build."""
    _build(
        output,
        accept_defaults,
        finn_deps,
        finn_deps_definitions,
        finn_build_dir,
        verify_input,
        verify_output,
        num_default_workers,
        skip_dep_update,
        start,
        stop,
        batch,
        flow_config,
        model,
    )


@click.command(help="Run a script in a FINN environment", deprecated=True)
@accept_defaults
@finn_deps
@finn_deps_definitions
@finn_build_dir
@num_default_workers
@skip_dep_update
@batch
@click.argument(
    "script",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, executable=True, path_type=Path),
)
def run(
    accept_defaults: bool,
    finn_deps: Path | None,
    finn_deps_definitions: Path | None,
    finn_build_dir: Path | None,
    skip_dep_update: bool,
    num_default_workers: int,
    script: Path,
    batch: bool,
) -> None:
    """Click command line option to run a script in a FINN+ context.

    Can be used for backwards compability with old FINN build flows.
    """
    script = script.expanduser()
    if finn_build_dir is not None:
        finn_build_dir = finn_build_dir.expanduser().absolute()
        finn_build_dir.mkdir(parents=True, exist_ok=True)
    if finn_deps is not None:
        finn_deps = finn_deps.expanduser().absolute()
    if finn_deps_definitions is not None:
        finn_deps_definitions = finn_deps_definitions.expanduser().absolute()
    settings = FINNSettings.init(
        auto_set_environment_vars=True,
        automatic_dependency_updates=False if skip_dep_update else None,
        flow_config=script,
        **get_function_args(),
    )
    prepare_finn(settings, accept_defaults, batch)
    Console().rule(
        f"[bold cyan]Starting script [/bold cyan][bold orange1]{script.name}[/bold orange1]"
    )
    subprocess.run(
        shlex.split(f"{sys.executable} {script.name}", posix=IS_POSIX), cwd=script.parent
    )


@click.command(help="Best effort to automatically start FINN without further configuration.")
@batch
def auto(batch: bool) -> None:
    """Try to run FINN guessing which files to use for config and model."""
    flow_config: Path | None = None
    model: Path | None = None

    # Search a configuration
    files: list[Path] = list(Path.cwd().iterdir())
    potential_configs = [p for p in files if p.suffix in [".yaml", ".yml", ".json"]]
    if len(potential_configs) == 0:
        error("Could not find a suitable configuration file (YAML or JSON).")
        sys.exit(1)
    for candidate in [
        "cfg.yaml",
        "cfg.yml",
        "cfg.json",
        "config.yaml",
        "config.yml",
        "config.json",
    ]:
        if candidate in [p.name for p in potential_configs]:
            flow_config = cast("Path", Path.cwd() / candidate)
            break
    if flow_config is None:
        flow_config = potential_configs[0]
    status(
        f"Trying to use {flow_config} as a flow configuration file. "
        "If the file is not a FINN+ configuration, the tool will fall back "
        "to the default settings."
    )

    # Search the model
    mp = read_model_path(flow_config)  # type: ignore
    if mp is not None:
        model = mp
    else:
        potential_models: list[Path] = [p for p in files if p.suffix == ".onnx"]
        if len(potential_models) == 0:
            error("No ONNX files found in this directory.")
            sys.exit(1)
        if "model.onnx" in [p.name for p in potential_models]:
            model = Path.cwd() / "model.onnx"
        else:
            model = potential_models[0]
    status(f"Trying to use {model} as a model file\n\n")
    _build(None, False, None, None, None, None, None, -1, False, "", "", batch, flow_config, model)


@click.group(help="Run setup wizards for various tasks.")
def wizard() -> None:
    """Command group for wizards that help setup FINN."""
    pass


@click.command(name="flow")
def flow_wizard() -> None:
    """Run the wizard helping to setup a flow config."""
    run_flow_wizard()


def _settings_wizard_wrapper() -> None:
    """Use both by 'finn wizard settings' and 'finn settings create'."""
    settings = FINNSettings.init(
        auto_set_environment_vars=True,
        **get_function_args(),
        flow_config=Path(),
        finn_build_dir=Path("FINN_TMP"),
    )
    run_setup_wizard(settings)


@click.command(name="settings")
def settings_wizard() -> None:
    """Run the wizard helping to set up the FINN+ settings."""
    _settings_wizard_wrapper()


@click.command(help="Run a given benchmark configuration.")
@click.option("--bench_config", help="Name or path of experiment configuration file", default=None)
@click.option(
    "--sample",
    default=None,
    help="Instead of a configuration file, sample N new microbenchmark configurations for a "
    "DUT (see finn.benchmarking.sampling): DUT:N[:SEED], e.g. mvau:100",
)
@finn_deps
@finn_deps_definitions
@finn_build_dir
@num_default_workers
@batch
def bench(
    bench_config: str | None,
    sample: str | None,
    finn_deps: Path | None,
    finn_deps_definitions: Path | None,
    num_default_workers: int,
    finn_build_dir: Path | None,
    batch: bool,
) -> None:
    """Run a benchmark."""
    if bench_config is None and sample is None:
        raise click.UsageError("Either --bench_config or --sample is required")
    inline_config = None
    if sample is not None:
        parts = sample.split(":")
        if len(parts) not in (2, 3):
            raise click.UsageError("--sample expects DUT:N[:SEED]")
        entry: dict = {"mode": "sample", "dut": parts[0], "num_samples": int(parts[1])}
        if len(parts) == 3:
            entry["seed"] = int(parts[2])
        inline_config = [entry]
        bench_config = bench_config or "sample"
    if finn_build_dir is not None:
        finn_build_dir = finn_build_dir.expanduser().absolute()
        finn_build_dir.mkdir(parents=True, exist_ok=True)
    else:
        finn_build_dir = Path("/tmp/FINN_BENCH_DIR")
    if finn_deps is not None:
        finn_deps = finn_deps.expanduser().absolute()
    if finn_deps_definitions is not None:
        finn_deps_definitions = finn_deps_definitions.expanduser().absolute()
    settings = FINNSettings.init(
        auto_set_environment_vars=True,
        flow_config=finn_build_dir / "dummy.yaml",
        **get_function_args(),
    )
    prepare_finn(settings, True, batch)
    Console().rule("RUNNING BENCHMARK")

    # Late import because we need prepare_finn to setup remaining dependencies first
    from finn.benchmarking.bench import start_bench_run

    exit_code = start_bench_run(str(bench_config), config=inline_config)
    sys.exit(exit_code)


@click.command(
    help=(
        "Run the FINN+ test suite from a repository checkout (see --tests-path). Uses "
        "/tmp/FINN_TEST_BUILD_DIR as the temporary file location. Requires the test tooling: "
        "part of 'poetry install' in a checkout, or pip install finn-plus[test]."
    )
)
@finn_deps
@finn_deps_definitions
@finn_build_dir
@num_default_workers
@skip_dep_update
@tests_path
@click.option(
    "--variant",
    "-v",
    help=(
        "Which test to execute (quick, quicktest_ci, full_ci, doctest, custom)."
        "'custom' ignores all parameters expect for --args ..."
    ),
    default="quick",
    show_default=True,
    type=click.Choice(["quick", "quicktest_ci", "full_ci", "custom", "doctest", "doctest"]),
)
@click.option(
    "--args",
    default="",
    required=False,
    help="Arguments to pass to pytest. Only usable with '--variant custom'. ",
)
@click.option("--num-test-workers", "-t", default="auto", show_default=True)
@batch
def test(
    variant: str,
    args: str,
    finn_deps: Path | None,
    finn_deps_definitions: Path | None,
    num_default_workers: int,
    skip_dep_update: bool,
    tests_path: Path | None,
    num_test_workers: str,
    finn_build_dir: Path | None,
    batch: bool,
) -> None:
    """Run a selected subset of the FINN(+) testsuite."""
    # Fail early, before dependencies are prepared, if the suite or its tooling is missing
    tests_dir = resolve_tests_dir(tests_path)
    if finn_build_dir is None:
        finn_build_dir = Path("/tmp/FINN_TEST_BUILD_DIR")
    finn_build_dir = finn_build_dir.expanduser().absolute()
    if finn_deps is not None:
        finn_deps = finn_deps.expanduser().absolute()
    if finn_deps_definitions is not None:
        finn_deps_definitions = finn_deps_definitions.expanduser().absolute()
    if not finn_build_dir.exists():
        finn_build_dir.mkdir(parents=True, exist_ok=True)
    settings = FINNSettings.init(
        auto_set_environment_vars=True,
        automatic_dependency_updates=False if skip_dep_update else None,
        flow_config=finn_build_dir / "dummy.yaml",
        **get_function_args(),
    )

    prepare_finn(settings, True, batch)

    # Save settings so that the test fixture and any child interpreters can reload
    # them. Non-fork start methods give children a fresh interpreter with no global
    # settings, so they rebuild from the file that FINN_SETTINGS points at. On CI
    # there is usually no pre-existing settings file, so write one into the build
    # directory rather than skipping the export and leaving children without settings.
    if not settings.settingsfile_exists():
        settings_path = finn_build_dir / "settings.yaml"
        settings.save(installation_independent=False, path=settings_path)
    else:
        settings_path = settings.get_path()
    os.environ["FINN_SETTINGS"] = str(settings_path)
    status("Saved settings path in FINN_SETTINGS: " + os.environ["FINN_SETTINGS"])

    status(f"Using {num_test_workers} test workers")
    Console().rule("RUNNING TESTS")
    run_test(variant, num_test_workers, tests_dir, args)


@click.group(help="Dependency management")
def deps() -> None:
    """Click group collecting depenency related commands."""
    pass


@click.command(help="Update or install dependencies to the given path")
@accept_defaults
@finn_deps
@finn_deps_definitions
@batch
@click.option(
    "--force",
    "-f",
    help="Overwrite any existing dependencies and make a clean install.",
    is_flag=True,
)
def update(
    accept_defaults: bool,
    finn_deps: Path | None,
    finn_deps_definitions: Path | None,
    batch: bool,
    force: bool,
) -> None:
    """Update all FINN+ dependencies and then exit."""
    if finn_deps is not None:
        finn_deps = finn_deps.expanduser().absolute()
    if finn_deps_definitions is not None:
        finn_deps_definitions = finn_deps_definitions.expanduser().absolute()
    settings = FINNSettings.init(
        auto_set_environment_vars=True,
        automatic_dependency_updates=True,
        flow_config=Path(),
        **get_function_args(),
    )
    if force:
        # Delete dependencies
        if settings.finn_deps.exists():
            shutil.rmtree(settings.finn_deps)
        # Also delete xsi.so to force a re-build
        xsi_so = finn.xsi._xsi_so_path()  # noqa
        xsi_so.unlink(missing_ok=True)
    prepare_finn(settings, accept_defaults or batch, batch, create_build_dir=False)


@click.command("edit", help="Edit the dependency definition file.")
@finn_deps_definitions
def deps_edit(finn_deps_definitions: Path | None) -> None:
    """Edit the dependency definition file."""
    if finn_deps_definitions is not None:
        finn_deps_definitions = finn_deps_definitions.expanduser().absolute()
    settings = FINNSettings.init(
        auto_set_environment_vars=True,
        flow_config=Path(),
        **get_function_args(),
    )
    edit_file(settings.finn_deps_definitions)


@click.command(name="show", help="Show the dependencies")
@finn_deps_definitions
def deps_show(finn_deps_definitions: Path | None) -> None:
    """Show the dependencies."""
    if finn_deps_definitions is not None:
        finn_deps_definitions = finn_deps_definitions.expanduser().absolute()
    settings = FINNSettings.init(
        auto_set_environment_vars=True,
        flow_config=Path(),
        **get_function_args(),
    )
    if not settings.finn_deps_definitions.exists():
        error(f"FINN dependency definition file does not exist: {settings.finn_deps_definitions}")
        sys.exit(1)
    with settings.finn_deps_definitions.open() as f:
        data = yaml.load(f, yaml.Loader)
        for dep, depdata in data.get("git_deps", {}).items():
            rich.print(
                f"[bold green]{dep:<20}[/bold green] {depdata['url']:<60} ({depdata['commit']:>30})"
            )
        for dep, depdata in data.get("boardfile_deps", {}).items():
            rich.print(
                f"[bold green]{dep:<20}[/bold green] {depdata['url']:<60} ({depdata['commit']:>30})"
            )
        for dep, depdata in data.get("direct_download_deps", {}).items():
            rich.print(f"[bold green]{dep:<20}[/bold green] {depdata['url']:<60}")
        for dep, depdata in data.get("custom_deps", {}).items():
            rich.print(
                f"[bold green]{dep:<20}[/bold green] "
                f"{depdata['installation_function']:<30} {depdata['outdated_function']:<30}"
            )


@click.group(help="Manage FINN settings")
def settings() -> None:
    """Click group for config related commands."""
    pass


@click.command("show", help="List the settings files contents")
def config_show() -> None:
    """List all settings found in the current settings file."""
    settings = FINNSettings.init(None, False, Path(), True)
    rich.print(
        "[italic grey46]Paths are shown already resolved. "
        "The underlying settings might specify a relative path![/italic grey46]"
    )
    if not settings.settingsfile_exists():
        rich.print(
            "[orange3]The settingsfile does not exist. "
            "The shown values are the defaults that would be used."
        )
    else:
        rich.print(f"Settings location: {settings.get_path()}")
    rich.print(settings)


@click.command(name="edit", help="Open the settings in your default editor.")
def config_edit() -> None:
    """Edit the settings in an editor."""
    settings = FINNSettings.init(None, False, Path(), True)
    settings.get_path().absolute().parent.mkdir(parents=True, exist_ok=True)
    edit_file(settings.get_path().absolute())


@click.command("create", help="Create a settings file. Same as 'finn wizard settings'.")
def config_create() -> None:
    """Run the configuration wizard."""
    _settings_wizard_wrapper()


@click.command(
    "check", help="Check that FINN starts up as expected and exit. Does not update dependencies."
)
def finn_check() -> None:
    """Start FINN and close it after loading the environment."""
    settings = FINNSettings.init(
        auto_set_environment_vars=False, automatic_dependency_updates=False, flow_config=Path()
    )
    prepare_finn(settings, True, create_build_dir=False)
    Console().print("[bold green]FINN is ready![/bold green]")


def oracle_options(f: Callable) -> Callable[..., Any]:
    """Add the options that configure the NAS oracle (shared by the ``nas`` commands)."""
    decorators = [
        click.option("--fpga-part", default=None, help="FPGA part to estimate for."),
        click.option(
            "--board",
            default=None,
            help="Board to estimate for (alternative to --fpga-part). Also reports the share "
            "of the board's resources if the board is known to FINN+.",
        ),
        click.option(
            "--clk-period-ns",
            type=float,
            default=10.0,
            show_default=True,
            help="Target clock period.",
        ),
        click.option(
            "--target-fps", type=int, default=None, help="Throughput target for the folding."
        ),
        click.option(
            "--folding-config",
            type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
            default=None,
            help="Folding configuration JSON to apply instead of folding towards --target-fps.",
        ),
        click.option(
            "--require-target-met",
            is_flag=True,
            help="Treat a throughput target that the folding cannot reach as not compatible.",
        ),
        click.option(
            "--strict-codegen",
            is_flag=True,
            help="Also generate the HLS/RTL sources (no synthesis) to trigger the checks that "
            "FINN+ only performs at code generation time. Slower.",
        ),
        click.option(
            "--timeout",
            type=float,
            default=None,
            help="Evaluate in a separate worker process and stop it after this many seconds.",
        ),
        click.option(
            "--cache",
            "cache_path",
            type=click.Path(path_type=Path),
            default=None,
            help="SQLite file (or directory) to memoize results in.",
        ),
        click.option(
            "--keep-artifacts",
            type=click.Choice(["never", "on_failure", "always"]),
            default="never",
            show_default=True,
            help="Keep the per-model working directory (intermediate models).",
        ),
        click.option(
            "--streamline",
            type=click.Choice(["plus", "default"]),
            default="plus",
            show_default=True,
            help="Streamlining of the frontend: FINN+'s exhaustive StreamlinePlus or the "
            "builder's default step_streamline.",
        ),
        click.option(
            "--resource-budget",
            default=None,
            help="Explicit resource budget as RESOURCE=VALUE[,...], e.g. LUT=20000,BRAM_18K=50. "
            "Replaces the budget derived from the board (capacity times utilization).",
        ),
        click.option(
            "--qor-model-dir",
            "qor_model_dirs",
            multiple=True,
            help="Empirical QoR model set to estimate every candidate with, as NAME=DIRECTORY "
            "(directory with fitted finn.qor models), or a composite of sets as "
            "NAME=POLICY:SET[,SET...] with POLICY best or best_fast (best cross-validation "
            "score per operator and resource; best_fast leaves out sets that cannot run in a "
            "worker and, by default, tabpfn) and every SET the name of another --qor-model-dir "
            "or MEMBER=DIRECTORY. NAME=POLICY:SETS:EXCLUDED:RESOURCE=SET[+SET...][,...] "
            "restricts single resource types (LUT, DSP, BRAM_18K, URAM) to the named sets or "
            "to 'analytical'. Repeatable; all of them are recorded.",
        ),
        click.option(
            "--cost-model",
            default="analytical",
            show_default=True,
            help="Cost model behind the reported resources and the budget check: analytical "
            "or the NAME of a --qor-model-dir.",
        ),
        click.option(
            "--throughput-sweep",
            default=None,
            help="Additional throughput targets (frames per second, comma separated) to fold "
            "and estimate every candidate for; recorded as extra data.",
        ),
    ]
    for decorator in reversed(decorators):
        f = decorator(f)
    return f


def make_oracle_config(
    fpga_part: str | None,
    board: str | None,
    clk_period_ns: float,
    target_fps: int | None,
    folding_config: Path | None,
    require_target_met: bool,
    strict_codegen: bool,
    timeout: float | None,
    cache_path: Path | None,
    keep_artifacts: str,
    streamline: str,
    resource_budget: str | None,
    qor_model_dirs: tuple[str, ...],
    cost_model: str,
    throughput_sweep: str | None,
    work_dir: Path,
) -> Any:
    """Build an ``OracleConfig`` from the ``oracle_options`` values (late import of finn.nas)."""
    from finn.nas.config import FoldingSpec, OracleConfig

    if fpga_part is None and board is None:
        raise click.UsageError("Specify the target with --fpga-part or --board.")
    if (target_fps is None) == (folding_config is None):
        raise click.UsageError("Specify exactly one of --target-fps and --folding-config.")
    budget: dict[str, float] | None = None
    if resource_budget:
        try:
            budget = {
                key.strip(): float(value)
                for key, value in (item.split("=", 1) for item in resource_budget.split(","))
            }
        except ValueError:
            raise click.UsageError(
                "--resource-budget expects RESOURCE=VALUE[,RESOURCE=VALUE...]"
            ) from None
    from finn.nas.config import parse_model_set_options

    try:
        model_dirs, composites = parse_model_set_options(qor_model_dirs)
    except ValueError as exc:
        raise click.UsageError(f"--qor-model-dir: {exc}") from None
    try:
        sweep = tuple(int(t) for t in throughput_sweep.split(",")) if throughput_sweep else ()
    except ValueError:
        raise click.UsageError("--throughput-sweep expects comma separated integers") from None
    if folding_config is not None:
        folding = FoldingSpec(
            kind="fixed",
            target_fps=None,
            folding_config_file=str(folding_config.expanduser().absolute()),
        )
    else:
        folding = FoldingSpec(target_fps=target_fps, require_target_met=require_target_met)
    return OracleConfig(
        fpga_part=fpga_part,
        board=board,
        synth_clk_period_ns=clk_period_ns,
        folding=folding,
        strict_codegen=strict_codegen,
        isolation="process" if timeout is not None else "inprocess",
        timeout_s=timeout if timeout is not None else 0.0,
        work_dir=str(work_dir),
        keep_artifacts=keep_artifacts,  # type: ignore[arg-type]
        streamline=streamline,  # type: ignore[arg-type]
        resource_budget=budget,
        qor_model_dirs=model_dirs,
        cost_composites=composites,
        cost_model=cost_model,
        throughput_sweep=sweep,
        cache_path=str(cache_path.expanduser().absolute()) if cache_path is not None else None,
    )


@click.group(help="Neural architecture search utilities with FINN+ in the loop.")
def nas() -> None:
    """Click group collecting the NAS related commands."""


@click.command(
    name="eval",
    help="Check whether an exported (Q)ONNX model is FINN-compatible and estimate its resources "
    "and throughput, without any synthesis. Exit code: 0 compatible, 1 not compatible, "
    "3 the evaluation itself failed.",
)
@finn_deps
@finn_deps_definitions
@finn_build_dir
@num_default_workers
@skip_dep_update
@batch
@output
@oracle_options
@click.argument(
    "model",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
)
def nas_eval(
    finn_deps: Path | None,
    finn_deps_definitions: Path | None,
    finn_build_dir: Path | None,
    num_default_workers: int,
    skip_dep_update: bool,
    batch: bool,
    output: Path | None,
    fpga_part: str | None,
    board: str | None,
    clk_period_ns: float,
    target_fps: int | None,
    folding_config: Path | None,
    require_target_met: bool,
    strict_codegen: bool,
    timeout: float | None,
    cache_path: Path | None,
    keep_artifacts: str,
    streamline: str,
    resource_budget: str | None,
    qor_model_dirs: tuple[str, ...],
    cost_model: str,
    throughput_sweep: str | None,
    model: Path,
) -> None:
    """Evaluate a model with the NAS oracle."""
    model = model.expanduser().absolute()
    if finn_build_dir is not None:
        finn_build_dir = finn_build_dir.expanduser().absolute()
        finn_build_dir.mkdir(parents=True, exist_ok=True)
    if finn_deps is not None:
        finn_deps = finn_deps.expanduser().absolute()
    if finn_deps_definitions is not None:
        finn_deps_definitions = finn_deps_definitions.expanduser().absolute()
    config = make_oracle_config(
        fpga_part,
        board,
        clk_period_ns,
        target_fps,
        folding_config,
        require_target_met,
        strict_codegen,
        timeout,
        cache_path,
        keep_artifacts,
        streamline,
        resource_budget,
        qor_model_dirs,
        cost_model,
        throughput_sweep,
        Path(),  # replaced below once the settings are known
    )
    settings = FINNSettings.init(
        auto_set_environment_vars=True,
        automatic_dependency_updates=not skip_dep_update,
        flow_config=model,
        **get_function_args(),
    )
    prepare_finn(settings, True, batch)
    Console().rule(f"[bold cyan]Evaluating [/bold cyan][bold orange1]{model.name}[/bold orange1]")
    config.work_dir = str(settings.finn_build_dir / "nas_oracle")

    # Late import because we need prepare_finn to setup remaining dependencies first
    from finn.nas.cli import evaluate_model

    out_path = output.expanduser().absolute() if output is not None else None
    sys.exit(evaluate_model(model, config, out_path))


@click.command(
    name="sample",
    help="Draw random networks from the NAS search space, evaluate each with the oracle (and "
    "the zero-cost proxies), and write the records and a summary into OUTPUT_DIR. Re-running "
    "with a larger --count extends an earlier run.",
)
@finn_deps
@finn_deps_definitions
@finn_build_dir
@num_default_workers
@skip_dep_update
@batch
@oracle_options
@click.option("--count", type=int, default=100, show_default=True, help="Samples to draw.")
@click.option("--seed", type=int, default=0, show_default=True, help="Random seed.")
@click.option(
    "--space-config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="JSON file with search space settings (finn.nas.space.SpaceConfig); the default "
    "space if omitted.",
)
@click.option(
    "--workers", "-w", type=int, default=4, show_default=True, help="Parallel evaluation processes."
)
@click.option(
    "--proxies/--no-proxies",
    default=True,
    show_default=True,
    help="Also compute the zero-cost proxies (needs --data-root).",
)
@click.option(
    "--data-root",
    type=click.Path(path_type=Path),
    default=None,
    help="CIFAR-10 directory (downloaded on first use) for the proxy minibatch.",
)
@click.option(
    "--proxy-batch", type=int, default=64, show_default=True, help="Minibatch size for proxies."
)
@click.option(
    "--eval-timeout",
    type=float,
    default=300.0,
    show_default=True,
    help="Time limit per candidate inside a worker, in seconds.",
)
@click.option(
    "--eval-grace",
    type=float,
    default=60.0,
    show_default=True,
    help="Seconds after --eval-timeout at which the worker of a candidate that is still "
    "running is killed (a candidate that hangs in native code ignores the limit inside the "
    "worker); the candidate is recorded as a timeout.",
)
@click.option(
    "--checkpoint-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory on a persistent file system that receives consistent copies of the run's "
    "files while it runs; a run that finds a checkpoint there that is ahead of OUTPUT_DIR "
    "resumes from it (e.g. the retry of a job that was killed).",
)
@click.option(
    "--checkpoint-every",
    type=int,
    default=200,
    show_default=True,
    help="Records between two checkpoints (with --checkpoint-dir).",
)
@click.option(
    "--calibration-steps",
    type=int,
    default=20,
    show_default=True,
    help="Forward passes that initialize the activation quantizer scales before export "
    "(on the proxy minibatch, or random inputs without --data-root); 0 disables calibration.",
)
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
def nas_sample(
    finn_deps: Path | None,
    finn_deps_definitions: Path | None,
    finn_build_dir: Path | None,
    num_default_workers: int,
    skip_dep_update: bool,
    batch: bool,
    fpga_part: str | None,
    board: str | None,
    clk_period_ns: float,
    target_fps: int | None,
    folding_config: Path | None,
    require_target_met: bool,
    strict_codegen: bool,
    timeout: float | None,
    cache_path: Path | None,
    keep_artifacts: str,
    streamline: str,
    resource_budget: str | None,
    qor_model_dirs: tuple[str, ...],
    cost_model: str,
    throughput_sweep: str | None,
    count: int,
    seed: int,
    space_config: Path | None,
    workers: int,
    proxies: bool,
    data_root: Path | None,
    proxy_batch: int,
    eval_timeout: float,
    eval_grace: float,
    checkpoint_dir: Path | None,
    checkpoint_every: int,
    calibration_steps: int,
    output_dir: Path,
) -> None:
    """Random-sampling experiment over the NAS search space."""
    output_dir = output_dir.expanduser().absolute()
    if checkpoint_dir is not None:
        checkpoint_dir = checkpoint_dir.expanduser().absolute()
    if proxies and data_root is None:
        raise click.UsageError("--proxies needs --data-root (or pass --no-proxies).")
    if finn_build_dir is not None:
        finn_build_dir = finn_build_dir.expanduser().absolute()
        finn_build_dir.mkdir(parents=True, exist_ok=True)
    if finn_deps is not None:
        finn_deps = finn_deps.expanduser().absolute()
    if finn_deps_definitions is not None:
        finn_deps_definitions = finn_deps_definitions.expanduser().absolute()
    oracle = make_oracle_config(
        fpga_part,
        board,
        clk_period_ns,
        target_fps,
        folding_config,
        require_target_met,
        strict_codegen,
        timeout,
        cache_path,
        keep_artifacts,
        streamline,
        resource_budget,
        qor_model_dirs,
        cost_model,
        throughput_sweep,
        output_dir / "work",
    )
    settings = FINNSettings.init(
        auto_set_environment_vars=True,
        automatic_dependency_updates=not skip_dep_update,
        flow_config=output_dir / "dummy.yaml",
        **get_function_args(),
    )
    prepare_finn(settings, True, batch)
    Console().rule("[bold cyan]Sampling the NAS search space[/bold cyan]")

    # Late imports because we need prepare_finn to setup remaining dependencies first
    from finn.nas.evaluate import EvaluatorConfig
    from finn.nas.experiments.sampling import run_sampling
    from finn.nas.space import SpaceConfig

    space = (
        SpaceConfig.from_dict(json.loads(space_config.read_text()))
        if space_config is not None
        else SpaceConfig()
    )
    batch_tensors = None
    if proxies:
        from finn.nas.data import proxy_batch as draw_proxy_batch
        from finn.nas.tasks import get_task

        dataset = get_task(space.task).load(data_root, device="cpu")
        batch_tensors = draw_proxy_batch(dataset, proxy_batch, seed=seed)
    evaluator = EvaluatorConfig(
        oracle=oracle,
        compute_proxies=proxies,
        timeout_s=eval_timeout,
        grace_s=eval_grace,
        calibration_steps=calibration_steps,
    )
    summary = run_sampling(
        space,
        evaluator,
        count,
        seed,
        output_dir,
        n_workers=workers,
        proxy_batch=batch_tensors,
        progress=status,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=checkpoint_every,
    )
    rich.print(summary)
    sys.exit(0)


@click.command(
    name="search",
    help="Run a multi-objective search (NSGA-II or random) over the NAS search space with the "
    "oracle in the loop and write the Optuna study, the records and a summary into OUTPUT_DIR. "
    "With --quality train:<epochs> every feasible candidate is trained for a few epochs and its "
    "validation accuracy is the quality objective. Re-running with a larger --budget resumes "
    "the study.",
)
@finn_deps
@finn_deps_definitions
@finn_build_dir
@num_default_workers
@skip_dep_update
@batch
@oracle_options
@click.option("--budget", type=int, default=1000, show_default=True, help="Total number of trials.")
@click.option(
    "--population", type=int, default=50, show_default=True, help="Trials per generation."
)
@click.option(
    "--algorithm",
    type=click.Choice(["nsga2", "random"]),
    default="nsga2",
    show_default=True,
    help="Search algorithm.",
)
@click.option(
    "--feasibility",
    type=click.Choice(["constraint", "discard"]),
    default="constraint",
    show_default=True,
    help="How infeasible candidates are fed back: as constraint-violating trials that stay in "
    "the population, or discarded without any feedback.",
)
@click.option(
    "--violation",
    type=click.Choice(["binary", "graded"]),
    default="graded",
    show_default=True,
    help="Constraint violation of an infeasible candidate: 1.0 for all, or graded by how far "
    "it got through the oracle pipeline.",
)
@click.option(
    "--proxy", default="nwot", show_default=True, help="Zero-cost proxy used as objective."
)
@click.option(
    "--quality",
    default=None,
    help="Quality signal behind the quality (or proxy) objective: proxy:<measure>, params or "
    "train:<epochs> (short training of the feasible candidates on --train-device, needs "
    "--data-root). Default: proxy:<--proxy>.",
)
@click.option(
    "--objectives",
    default="proxy,LUT,BRAM,cycles",
    show_default=True,
    help="Comma separated objectives from quality (alias proxy), LUT, BRAM, URAM, DSP, cycles.",
)
@click.option("--mutation-prob", type=float, default=0.3, show_default=True)
@click.option("--crossover-prob", type=float, default=0.9, show_default=True)
@click.option("--seed", type=int, default=0, show_default=True, help="Random seed.")
@click.option(
    "--space-config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="JSON file with search space settings (finn.nas.space.SpaceConfig); the default "
    "space if omitted.",
)
@click.option(
    "--workers", "-w", type=int, default=4, show_default=True, help="Parallel evaluation processes."
)
@click.option(
    "--proxies/--no-proxies",
    default=None,
    help="Also compute the zero-cost proxies (needs --data-root; required for a proxy quality "
    "signal). Default: on, except with a train:<epochs> quality signal.",
)
@click.option(
    "--data-root",
    type=click.Path(path_type=Path),
    default=None,
    help="Dataset directory of the space's task (CIFAR-10 is downloaded on first use) for the "
    "proxy minibatch and the in-loop training.",
)
@click.option(
    "--train-device",
    default=None,
    help="Torch device of the in-loop training of a train:<epochs> quality signal "
    "(default: cuda if available, else cpu).",
)
@click.option(
    "--proxy-batch", type=int, default=64, show_default=True, help="Minibatch size for proxies."
)
@click.option(
    "--eval-timeout",
    type=float,
    default=300.0,
    show_default=True,
    help="Time limit per candidate inside a worker, in seconds.",
)
@click.option(
    "--eval-grace",
    type=float,
    default=60.0,
    show_default=True,
    help="Seconds after --eval-timeout at which the worker of a candidate that is still "
    "running is killed (a candidate that hangs in native code ignores the limit inside the "
    "worker); the candidate is recorded as a timeout.",
)
@click.option(
    "--checkpoint-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory on a persistent file system that receives consistent copies of the run's "
    "files while it runs; a run that finds a checkpoint there that is ahead of OUTPUT_DIR "
    "resumes from it (e.g. the retry of a job that was killed).",
)
@click.option(
    "--train-max-seconds",
    type=float,
    default=1800.0,
    show_default=True,
    help="Wall-clock limit of one in-loop training of a train:<epochs> quality signal, in "
    "seconds (0: none). A training that exceeds it is aborted: the candidate stays feasible "
    "with the best accuracy of the epochs it finished.",
)
@click.option(
    "--calibration-steps",
    type=int,
    default=20,
    show_default=True,
    help="Forward passes that initialize the activation quantizer scales before export "
    "(on the proxy minibatch, or random inputs without --data-root); 0 disables calibration.",
)
@click.option(
    "--seeded",
    is_flag=True,
    help="Start NSGA-II from the seed architectures of the space's task: the first trials of "
    "generation 0 are the seeds instead of random samples.",
)
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
def nas_search(
    finn_deps: Path | None,
    finn_deps_definitions: Path | None,
    finn_build_dir: Path | None,
    num_default_workers: int,
    skip_dep_update: bool,
    batch: bool,
    fpga_part: str | None,
    board: str | None,
    clk_period_ns: float,
    target_fps: int | None,
    folding_config: Path | None,
    require_target_met: bool,
    strict_codegen: bool,
    timeout: float | None,
    cache_path: Path | None,
    keep_artifacts: str,
    streamline: str,
    resource_budget: str | None,
    qor_model_dirs: tuple[str, ...],
    cost_model: str,
    throughput_sweep: str | None,
    budget: int,
    population: int,
    algorithm: str,
    feasibility: str,
    violation: str,
    proxy: str,
    quality: str | None,
    objectives: str,
    mutation_prob: float,
    crossover_prob: float,
    seed: int,
    space_config: Path | None,
    workers: int,
    proxies: bool | None,
    data_root: Path | None,
    train_device: str | None,
    proxy_batch: int,
    eval_timeout: float,
    eval_grace: float,
    checkpoint_dir: Path | None,
    train_max_seconds: float,
    calibration_steps: int,
    seeded: bool,
    output_dir: Path,
) -> None:
    """Multi-objective search experiment over the NAS search space."""
    output_dir = output_dir.expanduser().absolute()
    if checkpoint_dir is not None:
        checkpoint_dir = checkpoint_dir.expanduser().absolute()
    objective_names = [o.strip() for o in objectives.split(",") if o.strip()]
    quality_objective = bool({"quality", "proxy"} & set(objective_names))
    trains = quality_objective and quality is not None and quality.startswith("train:")
    if proxies is None:
        proxies = not trains
    if proxies and data_root is None:
        raise click.UsageError("--proxies needs --data-root (or pass --no-proxies).")
    if trains and data_root is None:
        raise click.UsageError("A train:<epochs> quality signal needs --data-root.")
    if quality_objective and not proxies and (quality is None or quality.startswith("proxy:")):
        raise click.UsageError("A proxy quality objective needs --proxies (and --data-root).")
    if finn_build_dir is not None:
        finn_build_dir = finn_build_dir.expanduser().absolute()
        finn_build_dir.mkdir(parents=True, exist_ok=True)
    if finn_deps is not None:
        finn_deps = finn_deps.expanduser().absolute()
    if finn_deps_definitions is not None:
        finn_deps_definitions = finn_deps_definitions.expanduser().absolute()
    oracle = make_oracle_config(
        fpga_part,
        board,
        clk_period_ns,
        target_fps,
        folding_config,
        require_target_met,
        strict_codegen,
        timeout,
        cache_path,
        keep_artifacts,
        streamline,
        resource_budget,
        qor_model_dirs,
        cost_model,
        throughput_sweep,
        output_dir / "work",
    )
    settings = FINNSettings.init(
        auto_set_environment_vars=True,
        automatic_dependency_updates=not skip_dep_update,
        flow_config=output_dir / "dummy.yaml",
        **get_function_args(),
    )
    prepare_finn(settings, True, batch)
    Console().rule("[bold cyan]Searching the NAS search space[/bold cyan]")

    # Late imports because we need prepare_finn to setup remaining dependencies first
    from finn.nas.evaluate import EvaluatorConfig
    from finn.nas.experiments.search import run_search
    from finn.nas.search import SearchConfig
    from finn.nas.space import SpaceConfig

    try:
        search = SearchConfig(
            algorithm=algorithm,  # type: ignore[arg-type]
            population_size=population,
            budget=budget,
            objectives=objective_names,
            proxy=proxy,
            quality=quality,
            feasibility=feasibility,  # type: ignore[arg-type]
            violation=violation,  # type: ignore[arg-type]
            mutation_prob=mutation_prob,
            crossover_prob=crossover_prob,
            seed=seed,
            seeded=seeded,
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    space = (
        SpaceConfig.from_dict(json.loads(space_config.read_text()))
        if space_config is not None
        else SpaceConfig()
    )
    batch_tensors = None
    dataset = None
    if search.train_epochs > 0:
        import torch

        if train_device is None:
            train_device = "cuda" if torch.cuda.is_available() else "cpu"
        limit = f"at most {train_max_seconds:.0f} s" if train_max_seconds > 0 else "no time limit"
        status(
            f"In-loop training: {search.train_epochs} epochs per candidate on {train_device}, "
            f"{limit}"
        )
    if proxies or search.train_epochs > 0:
        from finn.nas.data import proxy_batch as draw_proxy_batch
        from finn.nas.tasks import get_task

        # Loaded once: onto the training device when candidates are trained (the proxy
        # minibatch is the same on every device and is handed to the workers on the CPU).
        dataset = get_task(space.task).load(
            data_root, device=train_device if search.train_epochs > 0 else "cpu"
        )
        if proxies:
            batch_tensors = draw_proxy_batch(dataset, proxy_batch, seed=seed)
    evaluator = EvaluatorConfig(
        oracle=oracle,
        compute_proxies=proxies,
        timeout_s=eval_timeout,
        grace_s=eval_grace,
        calibration_steps=calibration_steps,
    )
    summary = run_search(
        space,
        evaluator,
        search,
        output_dir,
        n_workers=workers,
        proxy_batch=batch_tensors,
        progress=status,
        train_dataset=dataset if search.train_epochs > 0 else None,
        train_device=train_device if search.train_epochs > 0 else None,
        train_max_seconds=train_max_seconds,
        checkpoint_dir=checkpoint_dir,
        watchdog=True,
    )
    # The front and the per-generation tables are long; the files hold the details.
    rich.print(
        {
            k: v
            for k, v in summary.items()
            if k not in ("pareto_front", "generations", "evaluations", "hypervolume")
        }
    )
    rich.print({"generations": summary["generations"]})
    sys.exit(0)


@click.command(
    name="groundtruth",
    help="Train a selection of the feasible candidates of a sampling run (records in "
    "RECORDS_DIR) with the shared short recipe and correlate every zero-cost proxy with the "
    "validation accuracy. Writes the training records and the correlations into OUTPUT_DIR; "
    "re-running continues an interrupted run.",
)
@finn_deps
@finn_deps_definitions
@finn_build_dir
@num_default_workers
@skip_dep_update
@batch
@click.option("--count", type=int, default=50, show_default=True, help="Candidates to train.")
@click.option(
    "--selection",
    type=click.Choice(["stratified", "first"]),
    default="stratified",
    show_default=True,
    help="Evenly spaced over the size range, or the first feasible records.",
)
@click.option("--epochs", type=int, default=10, show_default=True)
@click.option("--lr", type=float, default=None, help="Peak learning rate (default: recipe).")
@click.option(
    "--batch-size", type=int, default=None, help="Training batch size (default: the task's)."
)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option(
    "--data-root",
    type=click.Path(path_type=Path),
    required=True,
    help="Dataset directory of the task (CIFAR-10 is downloaded on first use).",
)
@click.option(
    "--task",
    default=None,
    help="Task to train on (see finn.nas.tasks). Default: the task of the run in RECORDS_DIR "
    "(its config.json), else cifar10.",
)
@click.option("--device", default=None, help="Torch device (default: cuda if available).")
@click.argument("records_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
def nas_groundtruth(
    finn_deps: Path | None,
    finn_deps_definitions: Path | None,
    finn_build_dir: Path | None,
    num_default_workers: int,
    skip_dep_update: bool,
    batch: bool,
    count: int,
    selection: str,
    epochs: int,
    lr: float | None,
    batch_size: int | None,
    seed: int,
    data_root: Path,
    task: str | None,
    device: str | None,
    records_dir: Path,
    output_dir: Path,
) -> None:
    """Proxy ground-truth experiment: train sampled candidates and correlate."""
    output_dir = output_dir.expanduser().absolute()
    records_dir = records_dir.expanduser().absolute()
    if finn_build_dir is not None:
        finn_build_dir = finn_build_dir.expanduser().absolute()
        finn_build_dir.mkdir(parents=True, exist_ok=True)
    if finn_deps is not None:
        finn_deps = finn_deps.expanduser().absolute()
    if finn_deps_definitions is not None:
        finn_deps_definitions = finn_deps_definitions.expanduser().absolute()
    settings = FINNSettings.init(
        auto_set_environment_vars=True,
        automatic_dependency_updates=not skip_dep_update,
        flow_config=output_dir / "dummy.yaml",
        **get_function_args(),
    )
    prepare_finn(settings, True, batch)
    Console().rule("[bold cyan]Training sampled candidates[/bold cyan]")

    # Late imports because we need prepare_finn to setup remaining dependencies first
    import torch

    from finn.nas.experiments.ground_truth import GroundTruthConfig, run_ground_truth
    from finn.nas.experiments.sampling import RECORDS_FILE
    from finn.nas.tasks import get_task
    from finn.nas.train import TrainConfig

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if task is None:
        run_config = records_dir / "config.json"
        task = "cifar10"
        if run_config.exists():
            task = json.loads(run_config.read_text()).get("space", {}).get("task", task)
    task_def = get_task(task)
    train_cfg = TrainConfig(**{**task_def.train_defaults, "epochs": epochs, "seed": seed})
    if batch_size is not None:
        train_cfg.batch_size = batch_size
    if lr is not None:
        train_cfg.lr = lr
    config = GroundTruthConfig(count=count, selection=selection, seed=seed, train=train_cfg)
    dataset = task_def.load(data_root, device=device)
    records = records_dir / RECORDS_FILE
    if not records.exists():
        records = records_dir / "records.jsonl"
    summary = run_ground_truth(records, output_dir, config, dataset, device, progress=status)
    rich.print(summary)
    sys.exit(0)


@click.command(
    name="export",
    help="Export candidates of a `finn nas sample` or `finn nas search` run (RUN_DIR) as QONNX "
    "models into OUTPUT_DIR for full FINN+ builds: the Pareto front of a search run or the "
    "feasible samples of a sampling run, each rebuilt and calibrated as the evaluator did, with "
    "a `finn bench` config (dut nas_candidate, the oracle's flow through to synthesis) and their "
    "records for `finn nas groundtruth`.",
)
@finn_deps
@finn_deps_definitions
@finn_build_dir
@num_default_workers
@skip_dep_update
@batch
@click.option(
    "--select",
    "selection",
    type=click.Choice(["auto", "front", "feasible"]),
    default="auto",
    show_default=True,
    help="The Pareto front (search runs), the feasible records spread over the size range, or "
    "the front when the run has one and the feasible records otherwise.",
)
@click.option("--limit", type=int, default=0, show_default=True, help="At most this many (0: all).")
@click.option("--seed", type=int, default=0, show_default=True, help="Weight/calibration seed.")
@click.option(
    "--model-path-prefix",
    default=None,
    help="Directory the bench config refers to for the models instead of OUTPUT_DIR (when the "
    "exports are moved to a share before the builds run).",
)
@click.option(
    "--generate-outputs",
    default="estimate_reports,stitched_ip,out_of_context_synth,rtlsim_performance",
    show_default=True,
    help="Comma separated build outputs (DataflowOutputType names) for the bench config. The "
    "default is what `finn nas fidelity` reads: estimates, out-of-context synthesis of the "
    "stitched IP and the simulated throughput, no bitfile.",
)
@click.option(
    "--stratify",
    type=click.Choice(["auto", "first", "params", "LUT"]),
    default="auto",
    show_default=True,
    help="Which candidates --limit keeps: the first, evenly spaced over the parameter count, "
    "or spread over logarithmic bins of the estimated LUTs (auto: the first of a front, "
    "params for feasible samples).",
)
@click.option(
    "--instance-report/--no-instance-report",
    default=True,
    show_default=True,
    help="Also synthesize the stitched IP on its own (stitched_ip_gen_dcp) for per-instance "
    "resources, which the per-operator comparison of `finn nas fidelity` needs.",
)
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
def nas_export(
    finn_deps: Path | None,
    finn_deps_definitions: Path | None,
    finn_build_dir: Path | None,
    num_default_workers: int,
    skip_dep_update: bool,
    batch: bool,
    selection: str,
    limit: int,
    seed: int,
    model_path_prefix: str | None,
    generate_outputs: str,
    stratify: str,
    instance_report: bool,
    run_dir: Path,
    output_dir: Path,
) -> None:
    """Export run candidates as QONNX models plus a bench config."""
    output_dir = output_dir.expanduser().absolute()
    run_dir = run_dir.expanduser().absolute()
    if finn_build_dir is not None:
        finn_build_dir = finn_build_dir.expanduser().absolute()
        finn_build_dir.mkdir(parents=True, exist_ok=True)
    if finn_deps is not None:
        finn_deps = finn_deps.expanduser().absolute()
    if finn_deps_definitions is not None:
        finn_deps_definitions = finn_deps_definitions.expanduser().absolute()
    outputs = [o.strip() for o in generate_outputs.split(",") if o.strip()]
    if not outputs:
        raise click.UsageError("--generate-outputs needs at least one output type.")
    settings = FINNSettings.init(
        auto_set_environment_vars=True,
        automatic_dependency_updates=not skip_dep_update,
        flow_config=output_dir / "dummy.yaml",
        **get_function_args(),
    )
    prepare_finn(settings, True, batch)
    Console().rule("[bold cyan]Exporting NAS candidates[/bold cyan]")

    # Late import because we need prepare_finn to setup remaining dependencies first
    from finn.nas.experiments.export import export_run

    try:
        summary = export_run(
            run_dir,
            output_dir,
            selection=selection,
            limit=limit,
            seed=seed,
            model_path_prefix=model_path_prefix,
            generate_outputs=outputs,
            progress=status,
            stratify=stratify,
            instance_report=instance_report,
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    hidden = ("candidates", "oracle", "search", "cost_models")
    rich.print({k: v for k, v in summary.items() if k not in hidden})
    status(f"{summary['count']} candidates written to {output_dir}")
    sys.exit(0)


@click.command(
    name="report",
    help="Render the figures (PDF and PNG) and markdown tables of the NAS experiments into "
    "OUTPUT_DIR from any subset of a sampling run, search runs and a ground-truth run. The "
    "sampling run is also the baseline of the search figures. Running experiments are rendered "
    "on their partial records; re-run the command to refresh.",
)
@click.option(
    "--sampling",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Directory of a `finn nas sample` run.",
)
@click.option(
    "--search",
    "search",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    multiple=True,
    help="Directory of a `finn nas search` run (repeatable, one per variant).",
)
@click.option(
    "--groundtruth",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Directory of a `finn nas groundtruth` run.",
)
@click.option(
    "--outcome-random",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Ground-truth directory of the random feasible candidates (with --outcome-front).",
)
@click.option(
    "--outcome-front",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Ground-truth directory of a search's Pareto front (with --outcome-random).",
)
@click.option(
    "--fronts",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Output directory of `finn nas train-fronts`: outcome per arm and training stage. "
    "The --search and --sampling runs provide the compute spent per arm.",
)
@click.option(
    "--train-fidelity",
    "fidelity",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    multiple=True,
    help="Training directory (`finn nas groundtruth` output or a train-fronts stage) of the "
    "same candidates; give two or more with different epoch counts for the fidelity study.",
)
@click.option(
    "--normalization",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="normalization.json of `finn nas aggregate`: fixes the bounds of the normalized "
    "hypervolume so that reports of several seeds are comparable (default: fitted on the "
    "given search runs).",
)
@click.option(
    "--reference-lut",
    type=float,
    default=None,
    help="Reference LUT count of the hypervolumes (default: the resource budget recorded in "
    "the run configurations, else the largest candidate).",
)
@click.option(
    "--cost-model",
    default=None,
    help="Cost model whose estimates are used on the resource axes of the hypervolume and "
    "the outcome per arm (default: each record's own).",
)
@click.option(
    "--lut-budgets",
    default=None,
    help="Comma separated LUT budgets of the outcome per arm "
    "(default: 1000,2000,5000,10000,20000,50000).",
)
@click.option(
    "--floor-lut",
    type=float,
    default=None,
    help="Lower end of the LUT axis of the log-scaled outcome hypervolume (default: 100).",
)
@click.option(
    "--rescore",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Output directory of `finn nas rescore`: its estimates are available to --cost-model "
    "in the outcome per arm.",
)
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
def nas_report(
    sampling: Path | None,
    search: tuple[Path, ...],
    groundtruth: Path | None,
    outcome_random: Path | None,
    outcome_front: Path | None,
    fronts: Path | None,
    fidelity: tuple[Path, ...],
    normalization: Path | None,
    reference_lut: float | None,
    cost_model: str | None,
    lut_budgets: str | None,
    floor_lut: float | None,
    rescore: Path | None,
    output_dir: Path,
) -> None:
    """Figures and tables of the NAS experiments."""
    if (outcome_random is None) != (outcome_front is None):
        raise click.UsageError("--outcome-random and --outcome-front go together.")
    if (
        sampling is None
        and not search
        and groundtruth is None
        and outcome_random is None
        and fronts is None
        and not fidelity
    ):
        raise click.UsageError(
            "Give at least one of --sampling, --search, --groundtruth, --outcome-random/-front, "
            "--fronts, --train-fidelity."
        )
    if len(fidelity) == 1:
        raise click.UsageError("--train-fidelity needs two or more training directories.")
    try:
        budgets = [float(b) for b in lut_budgets.split(",") if b.strip()] if lut_budgets else None
    except ValueError as exc:
        raise click.UsageError(f"--lut-budgets: {exc}") from exc
    from rich.markdown import Markdown

    from finn.nas.experiments.report import render_all

    output_dir = output_dir.expanduser().absolute()
    outcome = None
    if outcome_random is not None and outcome_front is not None:
        outcome = (outcome_random.absolute(), outcome_front.absolute())
    written = render_all(
        output_dir,
        sampling=sampling.absolute() if sampling else None,
        search=[d.absolute() for d in search],
        groundtruth=groundtruth.absolute() if groundtruth else None,
        outcome=outcome,
        fronts=fronts.absolute() if fronts else None,
        fidelity=[d.absolute() for d in fidelity],
        normalization=normalization.absolute() if normalization else None,
        reference_lut=reference_lut,
        cost_model=cost_model,
        budgets=budgets,
        floor_lut=floor_lut,
        rescore=rescore.absolute() if rescore else None,
    )
    console = Console()
    console.print(Markdown((output_dir / "summary.md").read_text()))
    status(f"{len(written)} files written to {output_dir}")
    sys.exit(0)


def _name_value_pairs(items: tuple[str, ...], option: str) -> dict[str, str]:
    """Parse repeated ``NAME=VALUE`` option values into a dictionary."""
    pairs: dict[str, str] = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            raise click.UsageError(f"{option} expects NAME=VALUE, got {item!r}")
        pairs[name] = value
    return pairs


@click.command(
    name="restore-checkpoint",
    help="Copy the files of the checkpoint in CHECKPOINT_DIR (written by finn nas sample / "
    "search --checkpoint-dir) into OUTPUT_DIR if the checkpoint holds more records than "
    "OUTPUT_DIR; a run directory that is level with or ahead of the checkpoint is left alone. "
    "For collecting the partial results of a run whose own directory was lost.",
)
@click.argument("checkpoint_dir", type=click.Path(file_okay=False, path_type=Path))
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
def nas_restore_checkpoint(checkpoint_dir: Path, output_dir: Path) -> None:
    """Restore a run directory from a checkpoint."""
    from finn.nas.experiments.checkpoint import read_checkpoint, restore_checkpoint

    checkpoint_dir = checkpoint_dir.expanduser().absolute()
    output_dir = output_dir.expanduser().absolute()
    pointer = read_checkpoint(checkpoint_dir)
    if pointer is None:
        status(f"No usable checkpoint in {checkpoint_dir}")
        sys.exit(0)
    summary = (
        f"{pointer.get('records')} records of a {pointer.get('kind')} run, "
        f"taken {pointer.get('timestamp')}"
    )
    if restore_checkpoint(checkpoint_dir, output_dir) is None:
        status(f"{output_dir} is not behind the checkpoint ({summary}), nothing restored")
    else:
        status(f"Restored {output_dir} from the checkpoint in {checkpoint_dir} ({summary})")
    sys.exit(0)


@click.command(
    name="snapshot-models",
    help="Copy QoR model sets into OUTPUT_DIR/<NAME>/ (model files only) and write "
    "OUTPUT_DIR/snapshot.json with a content hash per set and overall and the provenance of "
    "every model. The model store is overwritten by every fit: jobs that load the snapshot "
    "(--qor-model-dir NAME=OUTPUT_DIR/NAME) stay attributable. Running it again on an "
    "existing snapshot verifies the hashes instead of copying.",
)
@click.option(
    "--set",
    "sets",
    multiple=True,
    required=True,
    help="Model set to copy, as NAME=DIRECTORY. Repeatable.",
)
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
def nas_snapshot_models(sets: tuple[str, ...], output_dir: Path) -> None:
    """Freeze QoR model sets for a group of runs."""
    from finn.nas.snapshot import snapshot_models

    directories = {
        name: str(Path(directory).expanduser().absolute())
        for name, directory in _name_value_pairs(sets, "--set").items()
    }
    output_dir = output_dir.expanduser().absolute()
    try:
        snapshot = snapshot_models(output_dir, directories)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    rich.print(
        {
            "hash": snapshot["hash"],
            "verified_existing": snapshot["verified"],
            "source_changed": snapshot["source_changed"],
            "sets": {
                name: {"hash": entry["hash"], "models": entry["models"]}
                for name, entry in snapshot["sets"].items()
            },
        }
    )
    if snapshot["source_changed"]:
        warning(
            "The source of "
            + ", ".join(snapshot["source_changed"])
            + " holds other models than the existing snapshot, which was kept."
        )
    status(f"Model snapshot {snapshot['hash'][:16]} in {output_dir}")
    sys.exit(0)


@click.command(
    name="rescore",
    help="Estimate the recorded candidates of sampling/search runs (or exports) with further "
    "QoR model sets, offline and in batches over all candidates, from the node features in "
    "the records. Writes into OUTPUT_DIR: rescored_<NAME>.jsonl per set (totals, per-node "
    "values, analytical fallbacks), a comparison of all cost models (rank correlation, "
    "ratios, overlap of the recomputed Pareto fronts), the coverage of the candidates by the "
    "models and the distinct feature rows per operator as CSV. Sets whose dependencies are "
    "missing are skipped.",
)
@click.option(
    "--run",
    "runs",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    multiple=True,
    required=True,
    help="Directory of a `finn nas sample`/`search` run or a `finn nas export`. Repeatable.",
)
@click.option(
    "--set",
    "sets",
    multiple=True,
    help="Model set to evaluate, as NAME=DIRECTORY, or a composite as NAME=POLICY:SET[,SET...] "
    "(see --qor-model-dir of `finn nas sample`). Repeatable.",
)
@click.option(
    "--device",
    default=None,
    help="Device for models that have one (TabPFN), e.g. cuda. Default: the model's choice.",
)
@click.option(
    "--batch-size",
    type=int,
    default=4096,
    show_default=True,
    help="Feature rows per prediction call.",
)
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
def nas_rescore(
    runs: tuple[Path, ...],
    sets: tuple[str, ...],
    device: str | None,
    batch_size: int,
    output_dir: Path,
) -> None:
    """Re-score recorded candidates with other cost models."""
    from rich.markdown import Markdown

    from finn.nas.config import parse_model_set_options
    from finn.nas.experiments.rescore import COMPARISON_FILE, run_rescore

    try:
        directories, composites = parse_model_set_options(sets)
        output_dir = output_dir.expanduser().absolute()
        summary = run_rescore(
            output_dir,
            [run.expanduser().absolute() for run in runs],
            directories,
            composites,
            device=device,
            batch_size=batch_size,
            progress=status,
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    Console().print(Markdown((output_dir / f"{COMPARISON_FILE}.md").read_text()))
    for name, entry in summary["sets"].items():
        if entry["status"] != "ok":
            warning(f"Model set {name} was skipped: {entry['reason']}")
    status(f"Re-scored estimates and reports written to {output_dir}")
    sys.exit(0)


@click.command(
    name="fidelity",
    help="Compare the estimates of every cost model with the synthesized candidates: join the "
    "bench results in RESULTS_DIR (runs_output/run_<id>/reports/, directly or below "
    "build_artifacts/) with the records of the `finn nas export` in EXPORT_DIR and write into "
    "OUTPUT_DIR the error and rank correlation per cost model, resource and operator "
    "category, the false-feasible rate, estimated against simulated throughput and scatter "
    "plots.",
)
@click.option(
    "--rescored",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    multiple=True,
    help="rescored_<NAME>.jsonl of `finn nas rescore` to add as a cost model. Repeatable.",
)
@click.option(
    "--budget",
    default=None,
    help="Resource budget for the false-feasible rate as RESOURCE=VALUE[,...]. Default: the "
    "budget of the exported oracle configuration.",
)
@click.argument("export_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("results_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
def nas_fidelity(
    rescored: tuple[Path, ...],
    budget: str | None,
    export_dir: Path,
    results_dir: Path,
    output_dir: Path,
) -> None:
    """Fidelity of the cost models against synthesized candidates."""
    from rich.markdown import Markdown

    from finn.nas.experiments.fidelity import FIDELITY_FILE, run_fidelity

    limits: dict[str, float] | None = None
    if budget:
        try:
            limits = {
                name: float(value)
                for name, value in _name_value_pairs(tuple(budget.split(",")), "--budget").items()
            }
        except ValueError:
            raise click.UsageError("--budget expects RESOURCE=VALUE[,RESOURCE=VALUE...]") from None
    output_dir = output_dir.expanduser().absolute()
    try:
        run_fidelity(
            export_dir.expanduser().absolute(),
            results_dir.expanduser().absolute(),
            output_dir,
            rescored=[path.expanduser().absolute() for path in rescored],
            budget=limits,
            progress=status,
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    Console().print(Markdown((output_dir / f"{FIDELITY_FILE}.md").read_text()))
    status(f"Fidelity report written to {output_dir}")
    sys.exit(0)


@click.command(
    name="train-fronts",
    help="Train the Pareto fronts of search runs by successive halving and write the results "
    "into OUTPUT_DIR: every member of the union of the fronts of the --run directories (plus "
    "a stratified sample of the feasible candidates of sampling runs as the baseline) for "
    "--epochs-all epochs, the best --top per arm (spread over the estimated-LUT range) for "
    "--epochs-top epochs and optionally the best --final of all for --epochs-final epochs. "
    "Every stage is a fresh training; re-running continues an interrupted run.",
)
@finn_deps
@finn_deps_definitions
@finn_build_dir
@num_default_workers
@skip_dep_update
@batch
@click.option(
    "--run",
    "runs",
    multiple=True,
    required=True,
    help="[NAME=]DIR of a `finn nas search` run (an arm, named after its directory without "
    "the search_ prefix unless NAME is given) or of a `finn nas sample` run (the baseline). "
    "Repeatable; give the arms of one seed.",
)
@click.option(
    "--data-root",
    type=click.Path(path_type=Path),
    default=None,
    help="Dataset directory of the task (required unless --dry-run).",
)
@click.option("--device", default=None, help="Torch device (default: cuda if available).")
@click.option(
    "--epochs-all",
    type=int,
    default=3,
    show_default=True,
    help="Stage 1: epochs of every candidate.",
)
@click.option(
    "--epochs-top",
    type=int,
    default=30,
    show_default=True,
    help="Stage 2: epochs of the best --top candidates per arm (0: stop after stage 1).",
)
@click.option(
    "--top", type=int, default=100, show_default=True, help="Stage 2: candidates per arm."
)
@click.option(
    "--epochs-final",
    type=int,
    default=0,
    show_default=True,
    help="Stage 3: epochs of the best --final candidates of all arms (0: no stage 3).",
)
@click.option("--final", type=int, default=20, show_default=True, help="Stage 3: candidates.")
@click.option(
    "--baseline",
    type=int,
    default=100,
    show_default=True,
    help="Random feasible candidates taken from the sampling run(s), spread over the size "
    "range as `finn nas groundtruth --selection stratified` does.",
)
@click.option(
    "--lut-bins",
    type=int,
    default=10,
    show_default=True,
    help="Log-spaced LUT bins the stage-2 selection of an arm is spread over.",
)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option(
    "--task",
    default=None,
    help="Task to train on (see finn.nas.tasks). Default: the task of the first run "
    "(its config.json), else cifar10.",
)
@click.option("--lr", type=float, default=None, help="Peak learning rate (default: recipe).")
@click.option(
    "--batch-size", type=int, default=None, help="Training batch size (default: the task's)."
)
@click.option(
    "--reuse/--no-reuse",
    default=True,
    show_default=True,
    help="Take the in-loop training of a train:<epochs> arm as the stage-1 result when it ran "
    "at least --epochs-all epochs with the same recipe.",
)
@click.option(
    "--retry-failed",
    is_flag=True,
    help="Train candidates again whose earlier training of a stage ended with an error.",
)
@click.option(
    "--limit",
    type=int,
    default=0,
    show_default=True,
    help="At most this many candidates per arm (0: all); for smoke runs.",
)
@click.option("--dry-run", is_flag=True, help="Only select the candidates and count the trainings.")
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
def nas_train_fronts(
    finn_deps: Path | None,
    finn_deps_definitions: Path | None,
    finn_build_dir: Path | None,
    num_default_workers: int,
    skip_dep_update: bool,
    batch: bool,
    runs: tuple[str, ...],
    data_root: Path | None,
    device: str | None,
    epochs_all: int,
    epochs_top: int,
    top: int,
    epochs_final: int,
    final: int,
    baseline: int,
    lut_bins: int,
    seed: int,
    task: str | None,
    lr: float | None,
    batch_size: int | None,
    reuse: bool,
    retry_failed: bool,
    limit: int,
    dry_run: bool,
    output_dir: Path,
) -> None:
    """Post-search training of the Pareto fronts by successive halving."""
    output_dir = output_dir.expanduser().absolute()
    if data_root is None and not dry_run:
        raise click.UsageError("--data-root is required unless --dry-run is given.")
    if finn_build_dir is not None:
        finn_build_dir = finn_build_dir.expanduser().absolute()
        finn_build_dir.mkdir(parents=True, exist_ok=True)
    if finn_deps is not None:
        finn_deps = finn_deps.expanduser().absolute()
    if finn_deps_definitions is not None:
        finn_deps_definitions = finn_deps_definitions.expanduser().absolute()
    settings = FINNSettings.init(
        auto_set_environment_vars=True,
        automatic_dependency_updates=not skip_dep_update,
        flow_config=output_dir / "dummy.yaml",
        **get_function_args(),
    )
    prepare_finn(settings, True, batch)
    Console().rule("[bold cyan]Training the Pareto fronts[/bold cyan]")

    # Late imports because we need prepare_finn to setup remaining dependencies first
    import torch

    from finn.nas.experiments.front_training import (
        FrontTrainingConfig,
        parse_run,
        run_front_training,
    )
    from finn.nas.tasks import get_task
    from finn.nas.train import TrainConfig

    parsed = [parse_run(spec) for spec in runs]
    for _, directory in parsed:
        if not directory.is_dir():
            raise click.UsageError(f"--run: {directory} is not a directory.")
    parsed = [(name, directory.expanduser().absolute()) for name, directory in parsed]
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if task is None:
        task = "cifar10"
        run_config = parsed[0][1] / "config.json"
        if run_config.exists():
            task = json.loads(run_config.read_text()).get("space", {}).get("task", task)
    task_def = get_task(task)
    default_recipe = TrainConfig(**task_def.train_defaults)
    recipe = TrainConfig(**{**task_def.train_defaults, "seed": seed})
    if batch_size is not None:
        recipe.batch_size = batch_size
    if lr is not None:
        recipe.lr = lr
    config = FrontTrainingConfig(
        epochs_all=epochs_all,
        epochs_top=epochs_top,
        top=top,
        epochs_final=epochs_final,
        final=final,
        baseline=baseline,
        lut_bins=lut_bins,
        seed=seed,
        task=task,
        train=recipe,
        reuse=reuse,
        retry_failed=retry_failed,
        limit=limit,
    )
    dataset = None if dry_run else task_def.load(data_root, device=device)
    try:
        summary = run_front_training(
            parsed,
            output_dir,
            config,
            dataset,
            device,
            progress=status,
            default_recipe=default_recipe,
            dry_run=dry_run,
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    rich.print(summary)
    sys.exit(0)


@click.command(
    name="aggregate",
    help="Cross-seed report of the NAS experiments into OUTPUT_DIR. Every --result is the "
    "result directory of one pipeline (one task and seed) with sampling/, search_<arm>/, "
    "groundtruth/ and the `finn nas train-fronts` output; results are grouped by task and arm "
    "and reported as median and range over the seeds: feasibility per generation, feasible "
    "candidates over the trials, normalized hypervolume, attainment surfaces of the fronts, "
    "the outcome after training, compute cost and proxy correlations.",
)
@click.option(
    "--result",
    "results",
    multiple=True,
    required=True,
    help="NAME=DIR of one pipeline's result directory (repeatable).",
)
@click.option(
    "--reference-lut",
    type=float,
    default=None,
    help="Reference LUT count of the hypervolumes (default: the resource budget recorded in "
    "the run configurations, else the largest candidate).",
)
@click.option(
    "--cost-model",
    default=None,
    help="Cost model whose estimates are used on the resource axes (default: each record's own).",
)
@click.option(
    "--lut-budgets",
    default=None,
    help="Comma separated LUT budgets of the outcome tables "
    "(default: 1000,2000,5000,10000,20000,50000).",
)
@click.option(
    "--floor-lut",
    type=float,
    default=None,
    help="Lower end of the LUT axis of the log-scaled outcome hypervolume (default: 100).",
)
@click.option(
    "--band",
    type=click.Choice(["minmax", "iqr"]),
    default="minmax",
    show_default=True,
    help="Band drawn around the median curves: the range over the seeds or the quartiles.",
)
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
def nas_aggregate(
    results: tuple[str, ...],
    reference_lut: float | None,
    cost_model: str | None,
    lut_budgets: str | None,
    floor_lut: float | None,
    band: str,
    output_dir: Path,
) -> None:
    """Cross-seed aggregate report of the NAS experiments."""
    pairs = []
    for spec in results:
        name, separator, directory = spec.partition("=")
        if not separator or not name or not Path(directory).expanduser().is_dir():
            raise click.UsageError(f"--result needs NAME=DIR with an existing directory: {spec}")
        pairs.append((name, Path(directory).expanduser().absolute()))
    if len({name for name, _ in pairs}) != len(pairs):
        raise click.UsageError("--result names must be unique.")
    try:
        budgets = [float(b) for b in lut_budgets.split(",") if b.strip()] if lut_budgets else None
    except ValueError as exc:
        raise click.UsageError(f"--lut-budgets: {exc}") from exc
    from rich.markdown import Markdown

    from finn.nas.experiments.aggregate import AggregateOptions, render_aggregate

    options = AggregateOptions(reference_lut=reference_lut, cost_model=cost_model, band=band)
    if budgets:
        options.budgets = budgets
    if floor_lut:
        options.floor_lut = floor_lut
    output_dir = output_dir.expanduser().absolute()
    written = render_aggregate(pairs, output_dir, options, progress=status)
    Console().print(Markdown((output_dir / "aggregate_summary.md").read_text()))
    status(f"{len(written)} files written to {output_dir}")
    sys.exit(0)


def main() -> None:
    """Clicks entrypoint function."""
    # May replace the process image, so keep it first to not redo any work.
    ensure_ld_library_path()
    # Select the multiprocessing start method before anything can create workers.
    configure_start_method()
    settings.add_command(config_show)
    settings.add_command(config_edit)
    settings.add_command(config_create)
    deps.add_command(update)
    deps.add_command(deps_edit)
    deps.add_command(deps_show)
    wizard.add_command(flow_wizard)
    wizard.add_command(settings_wizard)
    main_group.add_command(auto)
    main_group.add_command(wizard)
    main_group.add_command(settings)
    main_group.add_command(deps)
    main_group.add_command(build)
    main_group.add_command(bench)
    main_group.add_command(test)
    main_group.add_command(run)
    main_group.add_command(finn_check)
    nas.add_command(nas_eval)
    nas.add_command(nas_sample)
    nas.add_command(nas_search)
    nas.add_command(nas_groundtruth)
    nas.add_command(nas_export)
    nas.add_command(nas_report)
    nas.add_command(nas_restore_checkpoint)
    nas.add_command(nas_snapshot_models)
    nas.add_command(nas_rescore)
    nas.add_command(nas_fidelity)
    nas.add_command(nas_train_fronts)
    nas.add_command(nas_aggregate)
    main_group.add_command(nas)
    try:
        main_group()
    except FINNUserError as e:
        if DEBUG:
            raise
        error(f"{e}\n(Set FINN_DEBUG=1 to show the full stack trace.)")
        sys.exit(1)


if __name__ == "__main__":
    main()
