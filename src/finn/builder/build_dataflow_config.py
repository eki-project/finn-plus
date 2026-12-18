# Copyright (c) 2020 Xilinx, Inc.
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of Xilinx nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Dataflow build configuration module for FINN.

This module provides configuration classes and enums for building dataflow
accelerators using the FINN framework. The main class DataflowBuildConfig
contains all the configuration options needed to control the dataflow build
process, including target hardware, optimization settings, verification options,
and output generation preferences.

The module also defines various enumerations for build options such as:
- LogLevel: Logging verbosity levels
- ShellFlowType: Different shell flows for FPGA integration
- DataflowOutputType: Types of outputs that can be generated
- VerificationStepType: Steps where verification can be performed

This configuration system allows users to customize the entire FINN dataflow
build process through a single, serializable configuration object.
"""

# ruff: noqa: UP045
from __future__ import annotations

import logging
import mashumaro.config
import mip
import numpy as np
from dataclasses import dataclass, field
from enum import Enum
from mashumaro.mixins.json import DataClassJSONMixin
from mashumaro.mixins.yaml import DataClassYAMLMixin
from pathlib import Path, PosixPath, PurePath
from typing import Any, Literal, Optional, cast

from finn.util.basic import alveo_default_platform, hbm_boards, part_map
from finn.util.exception import FINNConfigurationError


class LogLevel(str, Enum):
    """Log levels printed on the commandline for the build process."""

    NONE = "NONE"
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


def to_logging_level(level: LogLevel) -> int:
    """Return the logging module loglevel for the StrEnum LogLevel value."""
    match level:
        case LogLevel.NONE:
            return 0
        case LogLevel.DEBUG:
            return logging.DEBUG
        case LogLevel.INFO:
            return logging.INFO
        case LogLevel.WARNING:
            return logging.WARNING
        case LogLevel.ERROR:
            return logging.ERROR
        case LogLevel.CRITICAL:
            return logging.CRITICAL
        case _:
            return 0


class AutoFIFOSizingMethod(str, Enum):
    """Select the type of automatic FIFO sizing strategy."""

    LIVE_FIFO = "live_fifo"
    DISTRIBUTED_SIMULATION = "distributed_sim"
    #: SimFIFO's per-FIFO minimisation with the RTL simulators replaced by an abstract
    #: (timed-event-graph) simulation of the operator control paths: no synthesis, no XSI.
    ABSTRACT_SIM = "abstract_sim"
    #: Exact minimum-cost sizing as a mixed-integer linear program on the same model. Always
    #: reports the instance size; solves only small instances (see teg_milp_max_constraints).
    MILP = "milp"
    #: Skip any sizing simulation and keep all inserted FIFOs at their minimal
    #: (default) depth. Useful for designs that are known to work without deeper
    #: FIFOs and avoids having to maintain a fifo_config_file.
    FORCE_MINIMAL_FIFOS = "force_minimal_fifos"


class FIFOCostModel(str, Enum):
    """Cost that the simulation- and model-based FIFO sizing strategies minimise."""

    #: FPGA primitives of fifo.sv (LUTs, flip-flops, RAMB18, URAM288) weighted by the
    #: capacity of the target device (finn.util.fifo_cost)
    PRIMITIVES = "primitives"
    #: Realized storage: the capacity fifo.sv builds for a depth times the stream width
    BITS = "bits"


class LargeFIFOMemStyle(str, Enum):
    """Memory resource for the large (memory-backed) FIFOs of a build."""

    #: Let fifo.sv choose by depth and width: BRAM up to 2028 entries, URAM beyond
    AUTO = "auto"
    BRAM = "block"
    LUTRAM = "distributed"
    URAM = "ultra"


class FifosimCommMode(str, Enum):
    """Communication backend mode for the distributed (MPI-based) FIFO-sizing /
    performance simulation.

    Deliberately independent from (but value-compatible with)
    finn.transformation.fpgadataflow.simulation_build.SimulationCommMode: that module
    transitively imports finn.xsi, which runs Vivado-availability checks at import time
    and can raise if XSI isn't installed. build_dataflow_config must stay importable
    (e.g. for config validation/docs) without that dependency.
    """

    SHM = "shm"
    HYBRID_MPI = "hybrid_mpi"


class ShellFlowType(str, Enum):
    """For builds that produce a bitfile, select the shell flow that will integrate
    the FINN-generated accelerator.
    """

    VIVADO_ZYNQ = "vivado_zynq"
    VITIS_ALVEO = "vitis_alveo"


class DataflowOutputType(str, Enum):
    """Output product types that can be generated by build_dataflow."""

    STITCHED_IP = "stitched_ip"
    ESTIMATE_REPORTS = "estimate_reports"
    OOC_SYNTH = "out_of_context_synth"
    RTLSIM_PERFORMANCE = "rtlsim_performance"
    BITFILE = "bitfile"
    PYNQ_DRIVER = "pynq_driver"
    CPP_DRIVER = "cpp_driver"
    DEPLOYMENT_PACKAGE = "deployment_package"


class VitisOptStrategy(Enum):
    """Values applicable to VitisBuild optimization strategy.

    The value is the ``v++ -O`` level. The two performance strategies also set the
    Vivado implementation directives of the link and the kernels' synthesis options
    (`vitis_linking_configuration.implementation_directives` and
    `kernel_synth_options`): PERFORMANCE runs the ``Explore`` directives with
    physical optimisation on and synthesises the kernels with retiming;
    PERFORMANCE_BEST runs ``ExtraTimingOpt`` placement, ``AggressiveExplore``
    physical optimisation and routing, and post-route physical optimisation.
    """

    DEFAULT = "0"
    POWER = "1"
    PERFORMANCE = "2"
    PERFORMANCE_BEST = "3"
    SIZE = "s"
    BUILD_SPEED = "quick"


class FpgaMemoryType(str, Enum):
    """Memory Type used by the FPGA to store input/output data."""

    DEFAULT = "default"
    HOST_MEM = "host_memory"


class VerificationStepType(str, Enum):
    """Steps at which FINN ONNX execution can be launched for verification."""

    #: verify after step_qonnx_to_finn, using Python execution
    QONNX_TO_FINN_PYTHON = "finn_onnx_python"
    #: verify after step_tidy_up, using Python execution
    TIDY_UP_PYTHON = "initial_python"
    #: verify after step_streamline , using Python execution
    STREAMLINED_PYTHON = "streamlined_python"
    #: verify after step_apply_folding_config, using C++ for each HLS node
    FOLDED_HLS_CPPSIM = "folded_hls_cppsim"
    #: verify after step_hw_ipgen
    NODE_BY_NODE_RTLSIM = "node_by_node_rtlsim"
    #: verify after step_create_stitched_ip, using stitched-ip Verilog
    STITCHED_IP_RTLSIM = "stitched_ip_rtlsim"
    #: verify during step_passes_frontend using ONNX Runtime execution
    PASSES_FRONTEND = "passes_frontend"


class MIPSolver(str, Enum):
    """Solver type enum. Used for type hinting,
    since `Literal[mip.CBC]` is currently not allowed.
    """

    CBC = mip.CBC
    GUROBI = mip.GUROBI
    HIGHS = mip.HIGHS


class MFVerbosity(Enum):
    """Verbosity levels for Multi-FPGA."""

    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    EXTRA_HIGH = 4


class PartitioningStrategy(str, Enum):
    """Multi-FPGA Partitioning strategy for the solver to use."""

    # Strategy to partition based on the estimated resource
    # utilization of the layers
    RESOURCE_UTILIZATION = "resource_utilization"

    # Partition based on the number of layers per device
    # Much simpler but usable in case no estimates
    # are available
    LAYER_COUNT = "layer_count"


class MFCommunicationKernel(str, Enum):
    """Communication kernels for Multi-FPGA usage."""

    AURORA = "aurora"


class MFTopology(str, Enum):
    """Topology for Multi-FPGA use."""

    CHAIN = "chain"
    RETURNCHAIN = "returnchain"
    CIRCLE = "circle"


@dataclass
class PartitioningConfiguration:
    """Configuration dataclass for Multi-FPGA. As soon as such a configuration is
    set in the BuildDataflowConfig, FINN+ automatically switches to Multi-FPGA.
    """

    # Existing partitionings can either be loaded from a file or
    # passed directly. If set to None, partitioning is done and the results are
    # saved in the output dir instead.
    partitioning: dict[str, int] | Path | None = None

    # Custom partition constraints. This can be used to, for example,
    # assign a specific layer to a specific device. Maps node names to device IDs.
    # If `partitioning` is given, this is ignored.
    # Keep in mind that if the custom constraints contradict implicit other
    # model constraints, the model may become infeasible.
    custom_partitioning_constraints: dict[str, int] = field(default_factory=dict)

    # The number of FPGAs to use for Multi-FPGA
    # 0 or -1 or smaller activates an automatic search in an attempt to find a good
    # device count
    num_fpgas: int = 0

    # The number of ports per device - this might change in meaning,
    # depending on the communication kernel used
    # TODO: Should be moved into platforms.py
    ports_per_device: int = 2

    # What strategy to use to partition the dataflow graph
    partition_strategy: PartitioningStrategy = PartitioningStrategy.RESOURCE_UTILIZATION

    # Tells the flow what topology to use. This determines the transformation
    # that creates the network metadata necessary for kernel packing
    topology: MFTopology = MFTopology.CHAIN

    # What kind of kernel is used to communicate in the network
    communication_kernel: MFCommunicationKernel = MFCommunicationKernel.AURORA

    # Arguments to pass along to the communication kernel. This can for example
    # be used to configure specific details, such as a receiver FIFO depth or
    # data encoding, etc.
    # It is up to the kernel preparation transformation to interprete this data.
    communication_kernel_arguments: dict[str, str] = field(default_factory=dict)

    # If set to true, the partitioner considers only cuts in the model where a single concurrent
    # stream is active. This results in a model that can be distributed across multiple devices,
    # regardless of the number of network ports available. If set to False, the partitioner can
    # cut anyhwere - this is more flexible and results in potentially more balanced designs, but
    # requires that multiple data streams can be
    # networked (either multiplexed/routed or over multiple ports).
    single_stream_network: bool = True

    # How much a FPGA can be utilized at max. The solver will fail if it
    # cannot comply with this limitation. Since platforms.py seems to contain
    # the numbers for the total resources without shell, the default value is kept
    # on the lower side on purpose.
    max_utilization: float = 0.80

    # How much resources of a single FPGA should be used ideally. Used in some objective
    # functions.
    ideal_utilization: float = 0.70

    # The list of resource types that the partitioner should consider.
    # Only relevant if RESOURCE_UTILIZATION is chosen as a strategy
    # TODO: Add HBM / DDR
    considered_resources: list[str] = field(
        default_factory=lambda: ["LUT", "FF", "DSP", "BRAM_18K"]
    )

    # Number of seconds before the solver doing the partitioning
    # times out.
    partition_solver_timeout: int = 100

    # The solver to apply to the partitioning model. If left to None,
    # the default `mip` solver is used, with CBC as a fallback.
    partition_solver: Literal[MIPSolver.CBC, MIPSolver.GUROBI, MIPSolver.HIGHS] | None = None

    # Search emphasis. Can be set to default for balanced results, or to OPTIMAL
    # for optimal solutions or to FEASIBLE for quickly finding feasible solutions.
    # Details can be found here: https://docs.python-mip.com/en/latest/classes.html
    partition_solver_emphasis: mip.SearchEmphasis = mip.SearchEmphasis.DEFAULT

    # Determines how many synthesis processes can run in parallel. Keep in mind
    # that very roughly estimated, one synthesis should be able to use up to 100 GB RAM,
    # (sometimes more) depending on the model and version of Vivado. For example on a
    # 512 GB node, you can run roughly 4 Synthesis in parallel.
    # Defaults to 1, in order not to crash local computers with OOM errors
    parallel_synthesis_workers: int = 1

    # Whether the IODMA kernels should be separate or part of the compute kernel SDP.
    # Currently only for Multi-FPGA!
    separate_iodmas: bool = True

    # Since the Multi-FPGA flow contains a large number of extra steps (+ information), it benefits
    # from a verbosity setting that is independent of the general FINN one.
    verbosity: MFVerbosity = MFVerbosity.MEDIUM


#: List of steps that will be run as part of the standard dataflow build, in the
#: specified order. Use the `steps` as part of build config to restrict which
#: steps will be run.
default_build_dataflow_steps = [
    "step_qonnx_to_finn",
    "step_tidy_up",
    "step_streamline",
    "step_convert_to_hw",
    "step_minimize_bit_width_initial",
    "step_create_dataflow_partition",
    "step_specialize_layers",
    "step_target_fps_parallelization",
    "step_apply_folding_config",
    "step_minimize_bit_width",
    "step_transpose_decomposition",
    "step_generate_estimate_reports",
    "step_assign_ddr_weight_offsets",
    "step_generate_hardware",
    "step_create_stitched_ip",
    "step_measure_rtlsim_performance",
    "step_out_of_context_synthesis",
    "step_prepare_synthesis",
    "step_synthesize_bitfile",
    "step_make_driver",
    "step_deployment_package",
]

#: List of steps to run for an estimate-only (no synthesis) dataflow build
estimate_only_dataflow_steps = [
    "step_qonnx_to_finn",
    "step_tidy_up",
    "step_streamline",
    "step_convert_to_hw",
    "step_minimize_bit_width_initial",
    "step_create_dataflow_partition",
    "step_specialize_layers",
    "step_target_fps_parallelization",
    "step_apply_folding_config",
    "step_minimize_bit_width",
    "step_generate_estimate_reports",
]

#: List of steps to run for a dataflow build including HW code generation, but
#: without any synthesis.
hw_codegen_dataflow_steps = [*estimate_only_dataflow_steps, "step_hw_codegen"]


@dataclass
class DataflowBuildConfig(DataClassJSONMixin, DataClassYAMLMixin):
    """Build configuration to be passed to the build_dataflow function. Can be
    serialized into or de-serialized from JSON files for persistence.
    See list of attributes below for more information on the build configuration.
    """

    class Config(mashumaro.config.BaseConfig):
        """Config for (de)serialization of the dataflow builder class."""

        forbid_extra_keys = True

    @classmethod
    def construct_from(cls, from_this: Path | DataflowBuildConfig) -> DataflowBuildConfig:
        """The only deserialization method that should be used.
        - Identifies the source format (if from file)
        - Patches in the config_path variable and corrects paths (if from file or if config_path is set)
        - Makes sure that either target_fps or folding_config_file is defined

        Args:
            from_this: The file to construct the DataflowBuildConfig from, or the initial DFBC object
                to modify.

        Returns:
            The completed config object
        """  # noqa
        dfbc: DataflowBuildConfig = DataflowBuildConfig()

        # Read the config
        if type(from_this) in [Path, PosixPath, PurePath]:
            # Needed because type-checker doesn't recognize the check above this line
            from_this = cast("Path", from_this)

            data = from_this.read_text()
            match from_this.suffix:
                case ".json":
                    dfbc = DataflowBuildConfig.from_json(data)
                case ".yml" | ".yaml":
                    dfbc = DataflowBuildConfig.from_yaml(data)
            dfbc.config_path = from_this.absolute()
        elif type(from_this) is DataflowBuildConfig:
            dfbc = from_this
        else:
            raise FINNConfigurationError(
                f"Cannot construct DataflowBuildConfig from type "
                f"{type(from_this)}. Please pass either a path to a "
                f"YAML/JSON file, or an already existing "
                f"DataflowBuildConfig object."
            )

        # Correct relative paths
        if dfbc.config_path is not None:
            dfbc.correct_paths()

        # Make sure either target_fps or folding_config_file is set (and the file exists if given).
        if dfbc.target_fps is None and dfbc.folding_config_file is None:
            raise FINNConfigurationError(
                "Set either target_fps or folding_config_file in your "
                "flow config, so that FINN can determine the folding "
                "configuration for your accelerator."
            )
        if dfbc.folding_config_file is not None and not dfbc.folding_config_file.exists():
            raise FINNConfigurationError(
                f"No folding config file could be found at {dfbc.folding_config_file}."
            )

        return dfbc

    def correct_paths(self) -> None:
        """Fix paths by (if needed) joining them with the config path, so that
        files can be found relative to the config file, not relative to the python
        execution start point.

        This is called by __post_deserialize when using DataflowBuildConfig.from_yaml/from_json,
        but can also be called explicitly when constructing an object manually.
        """

        def _fix_path(p: Path | None) -> Path | None:
            """Return the fixed path (which should now be relative to the flow config)."""
            if self.config_path is None:
                raise FINNConfigurationError(
                    "Cannot fix paths since "
                    "DataflowBuildConfig.config_path is set to None! "
                    "Either use DataflowBuildConfig.construct_from() or "
                    "manually set config_path and call correct_paths()."
                )
            if p is not None and not p.is_absolute() and str(self.config_path.parent) not in str(p):
                return (self.config_path.parent / p).absolute()
            return p

        self.specialize_layers_config_file = _fix_path(self.specialize_layers_config_file)
        self.folding_config_file = _fix_path(self.folding_config_file)
        self.layouts_config_file = _fix_path(self.layouts_config_file)

    def get_report_directory(self, create: bool = True) -> Path:
        """Return the path that reports should be stored at."""
        d = Path(self.output_dir) / "report"
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    def get_deploy_directory(self, create: bool = True) -> Path:
        """Return the path that deployment files should be stored at."""
        d = Path(self.output_dir) / "deploy"
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    def get_driver_directory(self, create: bool = True) -> Path:
        """Return the path that driver files should be stored at."""
        d = Path(self.output_dir) / "driver"
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    def get_bitfile_directory(self, create: bool = True) -> Path:
        """Return the path that bitfiles should be stored at."""
        d = Path(self.output_dir) / "bitfile"
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    def get_verification_output_directory(self, create: bool = True) -> Path:
        """Return the path that verification outputs should be stored at."""
        d = Path(self.output_dir) / "verification_output"
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    def get_intermediate_models_directory(self, create: bool = True) -> Path:
        """Return the path that intermediate models should be stored at."""
        d = Path(self.output_dir) / "intermediate_models"
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    def get_crash_reports_directory(self, create: bool = True) -> Path:
        """Return the path that crash reports should be stored at."""
        d = Path(self.output_dir) / "crash_reports"
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    #: Path to the config from which this object was created. Can be left on None
    #: for cases in which "finn run" is used, but should otherwise be set to correctly
    #: infer flow-config relative paths (like specialization JSONs, etc.)
    config_path: Path | None = None

    #: Path to the model. This CAN be set by the startup, but must not necessarily.
    model_path: Path | None = None

    #: Directory where the final build outputs will be written into
    output_dir: str | Path = "finn_build_output"

    #: Target clock frequency (in nanoseconds) for Vivado synthesis.
    #: e.g. synth_clk_period_ns=5.0 will target a 200 MHz clock.
    #: If hls_clk_period_ns is not specified it will default to this value.
    synth_clk_period_ns: float = 10.0

    #: Which output(s) to generate from the build flow.  See documentation of
    #: DataflowOutputType for available options.
    generate_outputs: list[DataflowOutputType] = field(
        default_factory=lambda: [
            DataflowOutputType.STITCHED_IP,
            DataflowOutputType.ESTIMATE_REPORTS,
            DataflowOutputType.OOC_SYNTH,
            DataflowOutputType.RTLSIM_PERFORMANCE,
            DataflowOutputType.BITFILE,
            DataflowOutputType.PYNQ_DRIVER,
            DataflowOutputType.CPP_DRIVER,
            DataflowOutputType.DEPLOYMENT_PACKAGE,
        ]
    )

    #: (Optional) Path to configuration JSON file in which user can specify
    #: a preferred implementation style (HLS or RTL) for each node.
    #: The SpecializeLayers transformation picks up these settings and if possible
    #: fulfills the desired implementation style for each layer by converting the
    #: node into its HLS or RTL variant.
    #: Will be applied with :py:mod:`finn.transformation.general.ApplyConfig`
    specialize_layers_config_file: Path | None = None

    #: (Optional) Path to configuration JSON file. May include parallelization,
    #: RAM and implementation style attributes and so on.
    #: If the parallelization attributes (PE, SIMD) are part of the config,
    #: this will override the automatically generated parallelization
    #: attributes inferred from target_fps (if any)
    #: Will be applied with :py:mod:`finn.transformation.general.ApplyConfig`
    folding_config_file: Path | None = None

    #: (Optional) Path to configuration YAML file listing layout assumptions and
    #: conversion (permutation) for global model inputs and outputs.
    layouts_config_file: Path | None = None

    #: (Optional) Path to configuration JSON file in which user can specify
    #: FIFO sizes for each FIFO in the design. This is only needed if
    #: auto_fifo_depths is set to False.
    #: This file is usually generated by a previous run of build_dataflow with
    #: auto_fifo_depths enabled, but can also be manually edited to set custom FIFO sizes.
    fifo_config_file: Path | None = None

    #: (Optional) Target inference performance in frames per second.
    #: Note that target may not be achievable due to specific layer constraints,
    #: or due to resource limitations of the FPGA.
    #: If parallelization attributes are specified as part of folding_config_file
    #: that will override the target_fps setting here.
    target_fps: Optional[int] = None

    #: (Only relevant if target_fps is set) Use two-pass relaxation for folding.
    #: If enabled, parallelization will internally run a second time if the
    #: target cycles from the first pass could not be achieved, instead using the
    #: achievable target to obtain a balanced pipeline. If disabled, this can be
    #: useful for decreasing the latency (even though throughput won't increase).
    folding_two_pass_relaxation: bool = True

    #: (Optional) At which steps the generated intermediate output model
    #: will be verified. See documentation of VerificationStepType for
    #: available options.
    verify_steps: Optional[list[VerificationStepType]] = None

    #: (Only relevant if verify_steps is set)
    #: Name of .npy file that will be used as the input for verification.
    verify_input_npy: str | Path = "input.npy"

    #: (Only relevant if verify_steps is set)
    #: Name of .npy file that will be used as the expected output for verification.
    verify_expected_output_npy: str | Path = "expected_output.npy"

    #: (Only relevant if verify_steps is set)
    #: Save full execution context for each of the verify_steps.
    #: By default, only the top-level graph output is saved.
    #: This option also enables detailed activation tensor statistics logging.
    verify_save_full_context: bool = False

    #: (Only relevant if verify_steps is set or RTLSIM_PERFORMANCE output product is enabled)
    #: Save .vcd waveforms from rtlsim under reports.
    #: By default, waveforms won't be saved.
    verify_save_rtlsim_waveforms: bool = False

    #: (Only relevant if verify_steps is set)
    #: For the simulation-based verification steps (folded_hls_cppsim, node_by_node_rtlsim),
    #: additionally execute the same folded graph with the Python reference implementation of
    #: every layer and write a per-node deviation table
    #: (verification_output/verify_<step>_<input>_nodewise.txt) that pinpoints the first node
    #: whose simulated output deviates from the reference. Uses verification_atol/rtol.
    verify_nodewise_report: bool = False

    #: Set verification tolerance: absolute error per output element.
    verification_atol: float = 1e-3

    #: Set verification tolerance: relative error per output element.
    #: This is added to the absolute tolerance (as computed by numpy.isclose).
    verification_rtol: float = 1e-5

    #: Set verification tolerance: mean absolute error over output elements of each frame.
    verification_mean_atol: float = 1e-3

    #: Set verification tolerance: mean relative error over output elements of each frame.
    verification_mean_rtol: float = 1e-1

    #: Run synthesis to generate a .dcp for the stitched-IP output product.
    #: This can make it easier to treat it as a standalone artifact without requiring
    #: the full list of layer IP build directories. By default, synthesis will not run.
    stitched_ip_gen_dcp: bool = False

    #: (Optional) Insert a signature node to the stitched-IP to read/write information
    #: to the design: e.g. Customer signature, application signature, version
    signature: Optional[list[int]] = None

    #: (Only relevant if target_fps is set) Control the maximum width of the per-PE MVAU stream
    #: while exploring the parallelization attributes to reach target_fps.
    #: Set this to a large value (e.g. 10000) if targeting full unfolding or
    #: very high performance.
    mvau_wwidth_max: int = 36

    #: Whether thresholding layers (which implement quantized
    #: activations in FINN) will be implemented as standalone HW layers,
    #: instead of being part of MatrixVectorActivation layer. This gives larger
    #: flexibility, and makes it possible to have runtime-writable thresholds.
    standalone_thresholds: bool = False

    #: Whether MVAU layers that the folding implements fully unrolled
    #: (SIMD=MW, PE=MH) with constant on-chip weights and standalone thresholds
    #: are switched to the distributed-arithmetic RTL MVAU (MVAU_rtl with
    #: mem_mode=internal_embedded, see finn-rtllib/mvu_da/README.md) after the
    #: folding has been applied: their weight matrix is compiled into a
    #: pipelined, multiplier-free adder graph instead of a MAC array. The folding
    #: itself is never changed by this option, partially folded layers keep their
    #: implementation.
    enable_da_mvau: bool = False

    #: (Optional) Bitwidth threshold for choosing between Requant and Thresholding
    #: for MultiThreshold nodes. When output bitwidth >= this threshold, Requant is
    #: preferred (if thresholds are uniform). When output bitwidth < threshold,
    #: Thresholding is used. Requant is more efficient for high bitwidths.
    #: Default is 9 (use Requant for 9+ bit outputs, Thresholding for 8-bit and below).
    requant_bitwidth_threshold: Optional[int] = 9

    #: Whether optimizations that minimize the bit width of the
    #: weights and accumulator will be applied. Because this optimization relies
    #: on the the values of the weights, it will only be applied if runtime-
    #: writeable weights is not enabled.
    minimize_bit_width: bool = True

    #: Whether to skip converting the first Transpose node
    #: to a Shuffle layer. This is useful for image classification networks where
    #: the first transpose converts NCHW to NHWC layout for data preprocessing.
    #: Enabled by default.
    infer_shuffle_skip_first: bool = True

    #: (Only needed for generating full bitfiles with shell integration)
    #: Target board, e.g. "Pynq-Z1" or "U250".
    board: Optional[str] = None

    #: (Only needed for generating full bitfiles with shell integration)
    #: Target shell flow, see documentation of ShellFlowType for options.
    shell_flow_type: Optional[ShellFlowType] = None

    #: (Only needed when board not specified) Target Xilinx FPGA part, e.g. "xc7z020clg400-1".
    fpga_part: Optional[str] = None

    #: Whether FIFO depths will be set automatically. Involves running stitched
    #: rtlsim and can take a long time.
    #: If set to False, the fifo_config_file can be used to specify sizes
    #: for each FIFO.
    auto_fifo_depths: bool = True

    #: Whether to use functional simulation when available. Takes some time
    #: to synthesize, but results in much faster simulations.
    functional_simulation: bool = True

    #: (Only relevant when auto_fifo_depths is enabled)
    #: Select which method will be used for setting the FIFO sizes.
    #: Note that AutoFIFOSizingMethod.FORCE_MINIMAL_FIFOS does not size the FIFOs at all,
    #: it just inserts them with their minimal (default) depth.
    auto_fifo_strategy: AutoFIFOSizingMethod = AutoFIFOSizingMethod.DISTRIBUTED_SIMULATION

    #: Memory resource for the large FIFOs, i.e. those that fifo.sv would back with block
    #: RAM or URAM (deeper than 257 entries at 5 bit or more). Shallower FIFOs keep the
    #: shift register / LUTRAM the RTL selects for them. AUTO leaves the choice to the RTL,
    #: which takes URAM for every FIFO deeper than 2028 entries; set BRAM on devices whose
    #: URAM is needed for weight memories. Applied to all FIFO sizing strategies, and
    #: recorded in the fifo_sizing.json report / fifo_config_file per FIFO.
    large_fifo_mem_style: LargeFIFOMemStyle = LargeFIFOMemStyle.AUTO

    #: (Only relevant when auto_fifo_strategy is distributed_sim, abstract_sim or milp)
    #: Cost the FIFO sizing minimises and the candidate depths it considers, both derived
    #: from what fifo.sv builds for a depth, width and memory style: PRIMITIVES (default)
    #: or BITS. The live sizing on the board has the same choice in its experiment config
    #: (cost_model), so that all strategies can be compared under one cost.
    fifo_cost_model: FIFOCostModel = FIFOCostModel.PRIMITIVES

    #: Enable saving waveforms from simulation-based FIFO sizing.
    fifosim_save_waveform: bool = False

    #: Enable FIFO debugging: the rtlsim verification steps use the fifo_gauge (behavioral
    #: FIFO model, implies verify_rtlsim_behavioral=True) which then writes per-FIFO
    #: transaction logs into <output_dir>/debug/fifo_logs.
    debug_fifo: bool = False

    #: (Only relevant when auto_fifo_strategy == AutoFIFOSizingMethod.DISTRIBUTED_SIMULATION)
    #: Communication backend mode for the distributed simulation. "shm" uses local shared
    #: memory only (single host). "hybrid_mpi" additionally allows cross-host communication
    #: via MPI, distributing simulation nodes across multiple hosts (see fifosim_mpi_*
    #: options below).
    fifosim_comm_mode: FifosimCommMode = FifosimCommMode.SHM

    #: (Only relevant if fifosim_comm_mode == "hybrid_mpi") Name/path of the MPI launcher
    #: executable used to distribute simulation ranks across hosts.
    fifosim_mpi_launcher: str = "mpirun"

    #: (Only relevant if fifosim_comm_mode == "hybrid_mpi") Whether to pass --oversubscribe
    #: to the MPI launcher. Needed because SLURM allocations may report fewer slots than
    #: the number of simulation ranks FINN wants to launch (one rank per simulated node).
    fifosim_mpi_oversubscribe: bool = True

    #: (Only relevant if fifosim_comm_mode == "hybrid_mpi") Extra CLI arguments appended
    #: verbatim (shell-split) to the MPI launcher command line, for site-specific tuning.
    fifosim_mpi_args: str = ""

    #: (Only relevant if fifosim_comm_mode == "hybrid_mpi") Comma-separated list of hosts
    #: (optionally "host:slots") to distribute simulation nodes across, e.g.
    #: "cn0101:32,cn0103:32". If not set, FINN auto-detects the allocation from
    #: SLURM_JOB_NODELIST/SLURM_NODELIST when running under SLURM (no configuration
    #: needed in that case), falling back to a single "localhost" worker otherwise. Set
    #: this explicitly to override auto-detection, e.g. outside SLURM or to use only a
    #: subset of the allocation.
    fifosim_mpi_hosts: Optional[str] = None

    #: (Only relevant when auto_fifo_strategy == abstract_sim or milp)
    #: Search orders of the per-FIFO minimisation (names of
    #: finn.transformation.fpgadataflow.fifo_depth_search.MinimizationOrder); the cheapest
    #: result (total FIFO bits) is used.
    teg_minimization_orders: list[str] = field(default_factory=lambda: ["NODE_ORDER"])

    #: (Only relevant when auto_fifo_strategy == abstract_sim or milp)
    #: Maximum number of frames per abstract simulation before the interval is estimated
    #: from the mean of the second half (the simulation normally stops earlier, as soon
    #: as the execution is detected to be periodic).
    teg_max_frames: int = 64

    #: (Only relevant when auto_fifo_strategy == abstract_sim or milp)
    #: Target frame interval in cycles; defaults to the bottleneck interval measured with
    #: unbounded FIFOs.
    teg_target_interval: Optional[int] = None

    #: (Only relevant when auto_fifo_strategy == abstract_sim or milp)
    #: Write the timed-event-graph model as JSON into the report directory.
    teg_dump_model: bool = False

    #: (Only relevant when auto_fifo_strategy == abstract_sim or milp)
    #: Simulator backend: "native" (C++ core compiled on first use with the system
    #: compiler, 30-50x faster), "python", or "auto" (native when available). The
    #: environment variable FINN_TEG_SIM_BACKEND applies when this is None.
    teg_sim_backend: Optional[str] = None

    #: (Only relevant when auto_fifo_strategy == milp)
    #: Largest MILP (number of constraint rows) that is actually solved; larger instances
    #: only produce the size report.
    teg_milp_max_constraints: int = 200000

    #: (Only relevant when auto_fifo_strategy == milp) Solver time limit in seconds.
    teg_milp_time_limit: float = 600.0

    #: (Only relevant when auto_fifo_strategy == milp)
    #: MILP solver: "highs" (bundled with SciPy, single-threaded) or "gurobi" (needs the
    #: gurobipy package, extra "gurobi", and a Gurobi license; multi-threaded, writes every
    #: improved solution to fifo_sizing_milp_incumbent.json and a progress heartbeat to
    #: fifo_sizing_milp_progress.json while it runs).
    teg_milp_solver: str = "highs"

    #: (Only relevant when auto_fifo_strategy == milp) Solver threads (0: solver default).
    teg_milp_threads: int = 0

    #: (Only relevant when auto_fifo_strategy == milp)
    #: Relative optimality gap at which the solver stops (None: solver default, 1e-4).
    teg_milp_mip_gap: Optional[float] = None

    #: (Only relevant when auto_fifo_strategy == milp)
    #: Seconds between progress reports (log and heartbeat file) during the solve.
    teg_milp_progress_interval_s: float = 60.0

    #: (Only relevant when auto_fifo_strategy == milp)
    #: Soft memory limit in GB after which Gurobi stops with its best solution (None: none).
    teg_milp_mem_limit_gb: Optional[float] = None

    #: (Only relevant when auto_fifo_strategy == milp and teg_milp_solver == gurobi)
    #: Further Gurobi parameters by name, applied last (e.g. {"Method": -1, "NodefileStart":
    #: 100}); the root LP uses dual simplex by default because the barrier method's
    #: factorisation needs memory far beyond the size of these instances.
    teg_milp_solver_params: dict[str, Any] = field(default_factory=dict)

    #: (Only relevant when auto_fifo_strategy == milp)
    #: Also offer the cost steps below the 33-entry shift-register floor of the simulation
    #: searches as candidates, so that the MILP reports the true minimum.
    teg_milp_fine_candidates: bool = True

    #: (Only relevant when auto_fifo_strategy == milp)
    #: How far the candidate depths of every FIFO reach. "cost" (default): up to the largest
    #: depth that a configuration no more expensive than a known feasible one (the result of
    #: the abstract_sim search) can afford, with per-FIFO lower bounds from the simulator. A
    #: solve to optimality is then optimal over all depths. "occupancy": up to the peak
    #: occupancies of the unbounded run, the smaller instance of earlier versions, which is
    #: optimal only among the configurations below those occupancies (an optimum may move
    #: capacity from a wide FIFO to a narrow one and exceed its occupancy there).
    teg_milp_candidate_box: str = "cost"

    #: (Only relevant when auto_fifo_strategy == milp)
    #: Fall back to abstract_sim instead of failing when the MILP is too large.
    teg_milp_fallback_to_abstract_sim: bool = False

    #: (Optional) Target clock frequency (in nanoseconds) for Vitis HLS synthesis.
    #: e.g. `hls_clk_period_ns=5.0` will target a 200 MHz clock.
    #: If not specified it will default to synth_clk_period_ns
    hls_clk_period_ns: Optional[float] = None

    #: (Optional, only relevant when shell_flow_type = VITIS_ALVEO)
    #: Which Vitis platform will be used, e.g. "xilinx_u250_xdma_201830_2".
    #: If not specified but "board" is specified, will use the FINN
    #: default (if any) for that Alveo board.
    vitis_platform: Optional[str] = None

    #: (Optional, only relevant when shell_flow_type = VITIS_ALVEO)
    #: Path to JSON config file assigning each layer to an SLR.
    #: Only relevant when `shell_flow_type = ShellFlowType.VITIS_ALVEO`
    #: Will be applied with :py:mod:`finn.transformation.general.ApplyConfig`
    vitis_floorplan_file: Optional[str] = None

    #: (Only relevant when shell_flow_type = VITIS_ALVEO)
    #: Select Vitis optimization strategy.
    vitis_opt_strategy: VitisOptStrategy = VitisOptStrategy.DEFAULT

    #: (Only relevant when shell_flow_type = VITIS_ALVEO)
    #: Select FPGA memory type.
    #: Can be used to use host memory for input/output data instead of DDR or HBM memory
    fpga_memory: FpgaMemoryType = FpgaMemoryType.DEFAULT

    #: Max interface width of the IODMAs for vitis builds.
    vitis_iodma_intf_max_width: int = 512

    #: Whether intermediate ONNX files will be saved during the build process.
    #: These can be useful for debugging if the build fails.
    save_intermediate_models: bool = True

    #: When set to true, decorates every step in the build flow with a function
    #: that catches exceptions, snapshots the ONNX model, the config and the build log,
    #: saves them into the crash_reports directory in output_dir, and re-raises the exception for
    #: further error handling. By default this does _not_ save FINN itself; however
    #: any step can still be manually decorated to do so (see finn/utils/exception_snapshot.py).
    enable_exception_snapshots: bool = False

    #: Whether hardware debugging will be enabled (e.g. ILA cores inserted to
    #: debug signals in the generated hardware).
    enable_hw_debug: bool = False

    #: Whether the accelerator will be simulated and synthesized with an
    #: instrumentation wrapper attached to accurately measure performance.
    enable_instrumentation: bool = False

    #: If enable_instrumentation is True, one can disable the DMA with this flag
    instrumentation_no_dma: Optional[bool] = False

    #: (Only relevant if enable_instrumentation is True) Size of the averaging window
    #: (number of frames) used by the instrumentation wrapper for throughput measurement.
    instrumentation_avg_n: int = 64

    #: (Only relevant if enable_instrumentation is True) Add the steady-state registers to the
    #: instrumentation wrapper: minimum/maximum of latency and interval over the averaging
    #: window, cycles since the last completed frame and the age of the oldest frame in flight.
    #: They are required by the steady-state detection of live FIFO sizing (the PYNQ driver
    #: falls back to a fixed observation time without them) and cost about 1500 LUTs and
    #: 700 FFs. Enabled automatically for builds with auto_fifo_strategy == live_fifo.
    instrumentation_steady_state: bool = False

    #: Whether pdb postmortem debugging will be launched when the build fails.
    enable_build_pdb_debug: bool = False

    #: When True, additional information (level = DEBUG) will be written to the log file.
    #: Otherwise, this additional information will be suppressed (level = INFO).
    verbose: bool = False

    #: Log level to be used on the command line for finn-plus internal logging.
    #: This is different from the log level used for build_dataflow.log,
    #: which is controlled using the verbose flag.
    console_log_level: LogLevel = LogLevel.ERROR

    #: (Optional) Only run the steps in the list. If not set, run default steps.
    #: See `default_build_dataflow_steps` for the default list of steps.
    #: When specified:
    #: Each item can either be a string, or a function (does not apply to json
    #: serialized configs) and does the following:
    #: - strings are resolved to functions from the default list
    #: - functions are called with (model, DataflowBuildConfig) as args
    steps: Optional[list[Any]] = None

    #: (Optional) Start build from this step, loading the intermediate model generated
    #: from the previous step (save_intermediate_models must be enabled).
    start_step: Optional[str] = None

    #: (Optional) Stop build at this step.
    stop_step: Optional[str] = None

    #: Control which Quant nodes of the QONNX format get converted to FINN's MultiThreshold nodes.
    #: This only affects Quant nodes in the activation path. Quant nodes, which define a
    #: bit width larger than `max_multithreshold_bit_width` are not converted to
    #: MultiThreshold nodes and a warning is raised instead.
    max_multithreshold_bit_width: int = 8

    #: Use behavioral simulation for rtlsim verification steps.
    #: When True, passes -define FINN_SIMULATION to xelab, enabling faster
    #: behavioral models for DSP-heavy modules (MVU, LayerNorm, Elementwise)
    #: and fifo_gauge (with debug capabilities) instead of the synthesizable fifo.sv.
    #: Does not affect FIFO sizing which always uses behavioral simulation.
    verify_rtlsim_behavioral: bool = False

    #: Inject custom steps after named steps. Dict mapping step names to a list of steps
    #: (callables or importable step names, see `steps`) to run after that step.
    #: Example: inject_steps_after={"step_tidy_up": [my_custom_verification]}
    inject_steps_after: dict[str, list[Any]] = field(default_factory=dict)

    #: Inject custom steps before named steps. Dict mapping step names to a list of steps
    #: (callables or importable step names, see `steps`) to run before that step.
    #: Example: inject_steps_before={"step_convert_to_hw": [my_custom_analysis]}
    inject_steps_before: dict[str, list[Any]] = field(default_factory=dict)

    #: Configuration that provides parameters for Multi-FPGA partitioning.
    #: If set to something other than None, we assume the Multi-FPGA case
    partitioning_configuration: Optional[PartitioningConfiguration] = None

    #: Register the kernel reset this many times in front of every dataflow node (a
    #: `reset_pipe` cell per node in the stitched design, replicated at synthesis), behind
    #: one kernel-level stage that synthesis replicates per 16 loads. Without it a single
    #: register drives every node's synchronous reset across the device; on mobilenetv1
    #: (U55C, 100 MHz) that net was the worst path of the design (2.6 ns of
    #: slack, against 3.7 ns and more for everything else), and a single hop to a node
    #: 400 tiles away routed in 9 ns. The per-node registers are free to sit anywhere
    #: between the tree and the node, so the placer strings them out along the way.
    #: Applies to the Vitis and Zynq hardware kernels; the stitched IP used for rtlsim
    #: keeps the direct reset so a delayed release cannot drop the first samples a
    #: testbench drives. 0 disables it; the kernel otherwise leaves reset this many plus
    #: one cycles after its port.
    reset_pipeline_stages: int = 2

    #: Put Vivado's auto-pipelined AXI-stream register slice in front of every dataflow
    #: node input another node drives (FIFOs excepted: their input ready is a register
    #: already). A node's ready is usually combinational in its valid, so each stream
    #: carries a round trip producer -> consumer logic -> producer that crosses the
    #: distance between the two twice. The slice registers the ready, and the placer
    #: inserts as many stages as a stream's length needs (up to 24). Throughput is
    #: unchanged; latency grows by the stages inserted. On mobilenetv1 (U55C, kernel cores
    #: generated for each target) kernel LUTs and registers grew by 8 % and
    #: the link by about 40 minutes, for 3-8 % more clock frequency than a fully
    #: registered slice (see `stream_slices`). Hardware kernels only, like
    #: `reset_pipeline_stages`.
    stream_register_slices: bool = False

    #: If set to True, the FINN compiler tries to create an MLO design based on
    #: loop_body_hierarchy and loop_body_range
    mlo: bool = False

    #: A List of strings that specify the PyTorch metadata hierarchy to
    #: be used for the loop body hierarchy. Each item in the list should
    #: be a string that represents a level in the hierarchy.
    loop_body_hierarchy: Optional[list[list[str]]] = None

    #: A list of a start and an end node to mark the loop body subgraph
    #: For this node range, the PyTorch metadata hierarchy will be simulated
    #: TODO: this argument will be replaced or extended when there is a way
    #: to preserve node metadata from the PyTorch model (e.g. from dynamo exporter)
    loop_body_range: Optional[tuple[Any, Any]] = None

    #: (Only relevant if CPP_DRIVER output product is enabled) Selects C++ driver version.
    #: If set to "latest", newest version will be used.
    #: If set to commit hash, specified version will be used.
    cpp_driver_version: str = "latest"

    #: (Optional) Specify validation dataset to be used for deployment of the PYNQ driver.
    #: Supported: "mnist", "cifar" (CIFAR-10), "cifar100", "imagenet", "radioml", "unswnb15".
    #: Any other value makes the driver skip validation with a warning at runtime.
    validation_dataset: Optional[str] = None

    #: (Only relevant if step_vivado_power_estimation is run)
    #: Whether to simulate the switching activity of the design for Vivado power estimation.
    #: If set to False, use only a fixed set of static toggle rates and static probabilities.
    #: If set to True, use simulated activity to generate an additional power report.
    vivado_power_simulate_activity: bool = True

    #: (Only relevant for step_vivado_power_estimation if vivado_power_simulate_activity is True)
    #: Whether to use "functional" or "timing" simulation for Vivado power estimation.
    vivado_power_simulation_type: Literal["timing", "functional"] = "functional"

    #: If set, appends experiments_config to settings file during driver generation
    experiments_config_path: Optional[str] = None

    #: If set, enable Multi-DNN build flow
    multi_dnn_config_path: Optional[str] = None

    def _resolve_hls_clk_period(self) -> float:
        """Resolve the HLS clock period, falling back to synthesis clock period if not set.

        Returns:
            float: The HLS clock period in nanoseconds. If hls_clk_period_ns is not
                  specified, returns synth_clk_period_ns as the default.
        """
        if self.hls_clk_period_ns is None:
            # use same clk for synth and hls if not explicitly specified
            return self.synth_clk_period_ns
        return self.hls_clk_period_ns

    def _resolve_driver_platform(self) -> Literal["zynq-iodma", "alveo"]:
        """Resolve the driver platform based on the shell flow type.

        Returns:
            str: The driver platform identifier. Returns "zynq-iodma" for Vivado Zynq
                shell flows and "alveo" for Vitis Alveo shell flows.

        Raises:
            FINNConfigurationError: If the shell flow type is not recognized or supported.
        """
        if self.shell_flow_type == ShellFlowType.VIVADO_ZYNQ:
            return "zynq-iodma"
        if self.shell_flow_type == ShellFlowType.VITIS_ALVEO:
            return "alveo"
        raise FINNConfigurationError(
            "Couldn't resolve driver platform for " + str(self.shell_flow_type)
        )

    def _resolve_mem_type(self) -> str:
        """Resolve the memory type used to stream weights from the memories
        available on the target board. When a board exposes more than one memory
        type, HBM takes precedence over DDR."""
        return "HBM" if self.board in hbm_boards else "DDR"

    def _resolve_fpga_part(self) -> str:
        """Resolve the FPGA part identifier.

        If fpga_part is explicitly specified in the configuration, it is returned as-is.
        If not specified, attempts to look up the part from the board name using the
        internal part_map dictionary.

        Returns:
            str: The FPGA part identifier (e.g., "xc7z020clg400-1").

        Raises:
            FINNConfigurationError: If the FPGA part cannot be resolved from the board name or
                      if the board is not found in the part map.
        """
        if self.fpga_part is None:
            # lookup from part map if not specified
            if self.board is None:
                raise FINNConfigurationError(
                    "Either board or fpga_part must be specified in flow config."
                )
            try:
                fpga_part = part_map[self.board]
                return fpga_part
            except KeyError:
                if self.board is None:
                    raise FINNConfigurationError(
                        "Board / FPGA-Part unspecified. Set "
                        "either 'board' or 'fpga_part' to continue."
                    ) from None
                raise FINNConfigurationError(
                    "Couldn't resolve fpga_part for " + self.board
                ) from None
        else:
            # return as-is when explicitly specified
            return self.fpga_part

    def _resolve_cycles_per_frame(self) -> int | None:
        """Calculate the number of clock cycles available per frame based on target FPS.

        Uses the target_fps and synth_clk_period_ns to compute how many clock cycles
        are available for processing each frame to achieve the target frame rate.

        Returns:
            int or None: The number of clock cycles per frame if target_fps is specified,
                        None if target_fps is not set.
        """
        if self.target_fps is None:
            return None
        n_clock_cycles_per_sec = 10**9 / self.synth_clk_period_ns
        n_cycles_per_frame = n_clock_cycles_per_sec / self.target_fps
        return int(n_cycles_per_frame)

    def _resolve_vitis_platform(self) -> str:
        """Resolve the Vitis platform identifier for Alveo board builds.

        If vitis_platform is explicitly specified, it is returned as-is. If not specified
        but a board is given, attempts to look up the default Vitis platform for that
        Alveo board from the internal alveo_default_platform mapping.

        Returns:
            str: The Vitis platform identifier (e.g., "xilinx_u250_xdma_201830_2").

        Raises:
            FINNConfigurationError: If neither vitis_platform nor board is specified, or if the
                      platform cannot be resolved from the given information.
        """
        if self.vitis_platform is not None:
            return self.vitis_platform
        if (self.vitis_platform is None) and (self.board is not None):
            return alveo_default_platform[self.board]
        raise FINNConfigurationError(
            "Could not resolve Vitis platform: need either board or vitis_platform specified"
        )

    def _resolve_verification_steps(self) -> list[VerificationStepType]:
        """Resolve the list of verification steps to be performed during the build.

        Returns:
            List[VerificationStepType]: A list of verification steps to perform.
                                       Returns an empty list if verify_steps is None.
        """
        if self.verify_steps is None:
            return []
        return self.verify_steps

    def _resolve_verification_io_pair(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Load and validate the input/output numpy arrays for verification.

        Loads the verification input and expected output arrays from the files
        specified in verify_input_npy and verify_expected_output_npy. Validates
        that both files exist before loading.

        Returns:
            tuple or None: A tuple containing (input_array, expected_output_array)
                          if verification is enabled, None if verify_steps is None.

        Raises:
            FINNConfigurationError: If either the input or expected output files cannot be found.
        """
        if self.verify_steps is None:
            return None
        if not Path(self.verify_input_npy).is_file():
            raise FINNConfigurationError(
                "verify_input_npy not found: " + str(self.verify_input_npy)
            )
        verify_input_npy = np.load(self.verify_input_npy)
        if not Path(self.verify_expected_output_npy).is_file():
            raise FINNConfigurationError(
                "verify_expected_output_npy not found: " + str(self.verify_expected_output_npy)
            )
        verify_expected_output_npy = np.load(self.verify_expected_output_npy)
        return (
            verify_input_npy,
            verify_expected_output_npy,
        )
