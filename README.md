<img src="https://cs.uni-paderborn.de/fileadmin-eim/informatik/fg/ce/MiscImages/finn-plus_logo.png" width=196/>

# Dataflow Compiler for Fast, Scalable Quantized Neural Network Inference on FPGAs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19100351.svg)](https://doi.org/10.5281/zenodo.19100351)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/finn-plus?period=total&units=ABBREVIATION&left_color=GREY&right_color=GREEN&left_text=Downloads)](https://pepy.tech/projects/finn-plus)
[![PyPI version](https://img.shields.io/pypi/v/finn-plus?logo=pypi&logoColor=white&color=brightgreen)](https://badge.fury.io/py/finn-plus)
[![GitHub license](https://img.shields.io/badge/License-BSD-purple.svg?logo=bsd)](https://raw.githubusercontent.com/eki-project/finn-plus/refs/heads/main/LICENSE.txt)
[![Documentation](https://img.shields.io/badge/Documentation-Wiki-blue?logo=github)](https://github.com/eki-project/finn-plus/wiki)
![GitHub branch status](https://img.shields.io/github/checks-status/eki-project/finn-plus/main?label=CI&logo=gitlab&logoColor=white)
[![Go to Python website](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Feki-project%2Ffinn-plus%2Frefs%2Fheads%2Fmain%2Fpyproject.toml&query=tool.poetry.dependencies.python&label=python&logo=python&logoColor=white)](https://python.org)
![GitHub Issues or Pull Requests](https://img.shields.io/github/issues-pr/eki-project/finn-plus?label=Pull%20Requests&color=green&logo=githubactions&logoColor=white)
![GitLab CI](https://img.shields.io/badge/GitLab%20CI-FC6D26?logo=gitlab&logoColor=fff)
![Linux](https://img.shields.io/badge/Linux-FCC624?logo=linux&logoColor=black)
[![Go to QONNX website](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Feki-project%2Ffinn-plus%2Frefs%2Fheads%2Fmain%2Fpyproject.toml&query=tool.poetry.dependencies.qonnx&label=QONNX&logo=onnx&logoColor=white&color=orange)](https://github.com/fastmachinelearning/qonnx)
[![Go to Brevitas website](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Feki-project%2Ffinn-plus%2Frefs%2Fheads%2Fmain%2Fpyproject.toml&query=tool.poetry.dependencies.brevitas&logo=pytorch&logoColor=white&label=Brevitas&color=%23bd0000)](https://github.com/Xilinx/brevitas)

**FINN+** is a fork of **FINN**, an experimental framework from the Integrated Communications and AI Lab of AMD Research & Advanced Development to explore deep neural network inference on FPGAs.
It specifically targets quantized neural networks, with emphasis on generating dataflow-style architectures customized for each network.
The resulting FPGA accelerators are highly efficient and can yield high throughput and low latency.
The framework is fully open-source in order to give a higher degree of flexibility, and is intended to enable neural network research spanning several layers of the software/hardware abstraction stack.

## Quick Links

- **[Getting Started](#getting-started)** - Start using FINN+ in minutes
- **[Wiki Documentation](https://github.com/eki-project/finn-plus/wiki)** - Complete documentation and guides
- **[Feature Tracker](https://github.com/orgs/eki-project/projects/1)** - Current development status
- **[Contributing](#contributing)** - Learn how to contribute to FINN+
- **[Citing FINN+](#citing-finn)** - How to cite FINN+ in your research
- **[Changelog](CHANGELOG.md)** - Recent additions and changes

## What's New in FINN+

FINN+ incorporates all upstream FINN development while adding significant enhancements across multiple areas:

### Core Improvements

- **Transformer/Attention Support** - Native support for modern transformer architectures
- **Enhanced Streamlining** - Improved optimization pipeline for better performance
- **Smart FIFO Sizing** - Automatic folding and FIFO-sizing with better algorithms
- **QoR Estimation** - Empirical quality-of-result estimation for design space exploration

### Backend Extensions

- **Hardware Profiling** - Instrumentation for accurate performance measurement in simulation and hardware
- **Alveo Support** - Enhanced build flow for Xilinx Alveo cards
- **Multi-FPGA** - Support for distributed inference across multiple FPGAs
- **Optimized Drivers** - High-performance C++ drivers for better host-accelerator communication

### Developer Experience

- **Better Diagnostics** - Improved logging and error handling throughout the framework
- **Type Safety** - Comprehensive type hinting and checking for better code quality
- **YAML Configuration** - Alternative YAML-based build configuration system
- **Simplified Setup** - Containerless installation and setup process

**Track Development**: Check our [Feature Tracker](https://github.com/orgs/eki-project/projects/1) for real-time status updates on all features. We merge improvements early to accelerate development and enable cutting-edge research.

## Getting Started

This is a quick overview of how to get started, for additional information please refer to our [**Wiki**](https://github.com/eki-project/finn-plus/wiki)!

### Prerequisites

Before installing FINN+, ensure you have:

- **Python**: Version 3.11-3.14
- **Xilinx Tools**: Vivado, Vitis, and Vitis HLS (2022.2 or 2024.2)
- **System Dependencies**: See our [dependency installation script](installDependencies.sh) for required packages

### Installing via pip

After preparing the dependencies mentioned above, simply run the following to start a build flow:

```
# Make sure to create a fresh virtual environment for FINN+
pip install finn-plus                     # Install FINN+ and its Python dependencies via pip
finn deps update                          # Ensure FINN+ pulled all further dependencies (this might update packages in your venv!)
finn build build_config.yaml model.onnx   # Run a FINN+ build defined in a YAML file
```

For more detailed instructions, like installation for development use, please refer to our [**Wiki**](https://github.com/eki-project/finn-plus/wiki)!

### Command-line interface

All functionality is available through the `finn` command (`finn <command> --help` lists all options):

```
finn build cfg.yaml [model.onnx]      # Run a build flow defined in a YAML (or JSON) configuration
finn build cfg.yaml --start <step> --stop <step>   # Run only part of the flow, e.g. to resume a build
finn wizard flow                      # Interactively create a minimal build configuration
finn settings show | edit | create    # Inspect or change the FINN+ settings
finn deps update | show | edit        # Install/update, list or edit the external dependencies
finn check                            # Check that the FINN+ environment starts up correctly
finn test                             # Run the test suite of a repository checkout
```

- The build configuration holds the fields of `DataflowBuildConfig` (see `src/finn/builder/build_dataflow_config.py`); unknown keys are rejected.
  The model can be omitted on the command line if the configuration sets `model_path`.
  The output directory (`output_dir`, default `finn_build_output`) and the folding, specialize-layers and layouts configuration files are resolved relative to the configuration file.
- `--start`/`--stop` only take effect if the configuration does not set `start_step`/`stop_step`.
  Resuming loads the intermediate model of the preceding step from `<output_dir>/intermediate_models`.
- `finn build` exits with a non-zero code if the build fails. The build log is written to `<output_dir>/build_dataflow.log`.
- The settings (temporary build directory, dependency location, number of workers, automatic dependency updates) are read from `$FINN_SETTINGS`, from `settings.yaml` in the FINN+ installation root, or from `~/.finn/settings.yaml`, in this order.
  A settings file is optional, and `~/.finn/` is only the default for installed packages; in a development checkout, `settings.yaml` can live in the repository root.
  If no settings file exists, the first start runs a setup wizard; pass `--accept-defaults` (or `--batch` for non-interactive use) to use the defaults instead.
  Command-line options such as `--build-path` and environment variables such as `FINN_BUILD_DIR` or `AUTOMATIC_DEPENDENCY_UPDATES` override the settings file.
- The Xilinx tools are found through the environment, so source the `settings64.sh` of Vivado/Vitis before running `finn`.

> [!NOTE]
> Please note, that `finn deps update` (and most other commands) will automatically download and update dependencies required for FINN to work (mostly the same as the original FINN repository).
> This is done to provide a better user experience and to not require the user to manage a dozen dependencies on their own.
> If you want to know which dependencies will be installed before continuing, check out `external_dependencies.yaml`.

## Contributing

Contributions are very welcome! Whether you are fixing a bug, adding a new feature, improving documentation, or sharing a model — every contribution helps.

To get started:

1. **Fork** the repository and create a feature branch from `main`.
2. **Check** the [Feature Tracker](https://github.com/orgs/eki-project/projects/1) to see what is planned or already in progress.
3. **Open an issue** to discuss larger changes before investing significant effort.
4. **Submit a pull request** with a clear description of your changes.

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines on code style, testing, and the review process.

## Citing FINN+

If you find FINN+ useful in your research, please cite the [Zenodo record](https://doi.org/10.5281/zenodo.19100351) using the following BibTeX entry:

```bibtex
@software{finn-plus,
  author       = {Jentzsch, Felix and Berganski, Christoph and Jungemann, Linus and Wintermann, Bjarne},
  title        = {{FINN+}},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.19100351},
  url          = {https://github.com/eki-project/finn-plus}
}
```

If you use a specific feature, please additionally cite the corresponding publication:

**Multi-DNN:** Jentzsch, Klassen et al., "Compiling Multi-DNN Dataflow Accelerators: Dynamic Weight Reconfiguration in FINN" (FPT '26 Poster)

```bibtex
Publication pending
```

**Simulation-based FIFO-sizing:** Jungemann, Wintermann et al., "Rapid Dataflow Buffer Sizing for DNNs via Parallel RTL Control-Path Simulation for FINN" (H2RC Workshop at SC '26)

```bibtex
@inproceedings{simfifo,
  author    = {Jungemann, Linus and Wintermann, Bjarne and Riebler, Heinrich and Jentzsch, Felix and Berganski, Christoph and Plessl, Christian},
  title     = {{ Rapid Dataflow Buffer Sizing for DNNs via Parallel RTL Control-Path Simulation for FINN }},
  booktitle = { SC26-W: Workshops of the International Conference for High Performance Computing, Networking, Storage and Analysis },
  year      = {2026},
  pages     = {3369-3380},
  doi       = {10.1109/SCW72768.2026.00371},
  publisher = {IEEE Computer Society},
}
```

**LiveFIFO:** Jentzsch et al., ["LiveFIFO: FPGA-in-the-Loop Buffer Sizing for Dataflow Accelerators"](https://doi.org/10.1007/978-3-032-29365-7_3) (ARC '26)

```bibtex
@inproceedings{livefifo,
  author    = {Jentzsch, Felix and Preu{\ss}er, Thomas B. and Stasytis, Lukas and Umuro{\u{g}}lu, Yaman and Petri-Koenig, Jakoba and Berganski, Christoph and Platzner, Marco},
  title     = {{LiveFIFO}: {FPGA}-in-the-Loop Buffer Sizing for Dataflow Accelerators},
  booktitle = {Applied Reconfigurable Computing. Architectures, Tools, and Applications (ARC)},
  year      = {2027},
  pages     = {34--50},
  doi       = {10.1007/978-3-032-29365-7_3}
}
```

**Empirical QoR Estimation:** Jentzsch et al., ["Empirical QoR Estimation Flow for Fast Design Space Exploration of DNN Dataflow Accelerators"](https://doi.org/10.1109/ICFPT67023.2025.00044) (FPT '25 Poster)

```bibtex
@inproceedings{finn-qor,
  author    = {Jentzsch, Felix and Platzner, Marco},
  title     = {Empirical {QoR} Estimation Flow for Fast Design Space Exploration of {DNN} Dataflow Accelerators},
  booktitle = {International Conference on Field Programmable Technology (ICFPT)},
  year      = {2025},
  pages     = {231-232},
  doi       = {10.1109/ICFPT67023.2025.00044}
}
```

**High-performance driver:** Jungemann et al., ["FINN-HPC: Closing the Gap for Energy-Efficient Neural Network Inference on FPGAs in HPC"](https://doi.org/10.1145/3728179.3728189) (HEART '25)

```bibtex
@inproceedings{finn-hpc,
  author    = {Jungemann, Linus and Wintermann, Bjarne and Riebler, Heinrich and Plessl, Christian},
  title     = {{FINN-HPC}: Closing the Gap for Energy-Efficient Neural Network Inference on {FPGAs} in {HPC}},
  booktitle = {Proceedings of the 15th International Symposium on Highly Efficient Accelerators and Reconfigurable Technologies (HEART)},
  year      = {2025},
  pages     = {103--116},
  doi       = {10.1145/3728179.3728189}
}
```

**Multi-FPGA:** Pape, Wintermann et al., ["AuroraFlow, an Easy-to-Use, Low-Latency FPGA Communication Solution Demonstrated on Multi-FPGA Neural Network Inference"](https://doi.org/10.1145/3728179.3728190) (HEART '25)

```bibtex
@inproceedings{auroraflow,
  author    = {Pape, Gerrit and Wintermann, Bjarne and Jungemann, Linus and Lass, Michael and Meyer, Marius and Riebler, Heinrich and Plessl, Christian},
  title     = {{AuroraFlow}, an Easy-to-Use, Low-Latency {FPGA} Communication Solution Demonstrated on Multi-{FPGA} Neural Network Inference},
  booktitle = {Proceedings of the 15th International Symposium on Highly Efficient Accelerators and Reconfigurable Technologies (HEART)},
  year      = {2025},
  pages     = {35--48},
  doi       = {10.1145/3728179.3728190}
}
```

**Transformer support:** Berganski et al., ["FINN-T: Compiling Custom Dataflow Accelerators for Quantized Transformers"](https://doi.org/10.1109/ICFPT64416.2024.11113391) (FPT '24)

```bibtex
@inproceedings{finn-t,
  author    = {Berganski, Christoph and Jentzsch, Felix and Platzner, Marco and Kuhmichel, Max and Giefers, Heiner},
  title     = {{FINN-T}: Compiling Custom Dataflow Accelerators for Quantized Transformers},
  booktitle = {International Conference on Field Programmable Technology (ICFPT)},
  year      = {2024},
  pages     = {1--10},
  doi       = {10.1109/ICFPT64416.2024.11113391}
}
```

## About Us

FINN+ is maintained by researchers from the [Computer Engineering Group](https://en.cs.uni-paderborn.de/ceg) (CEG) and [Paderborn Center for Parallel Computing](https://pc2.uni-paderborn.de/) (PC²) at Paderborn University, Germany as part of the [eki research project](https://www.eki-project.tech/).

<p align="left">
<a href="https://en.cs.uni-paderborn.de/ceg"><img align="top" src="https://cs.uni-paderborn.de/fileadmin-eim/informatik/fg/ce/MiscImages/UPB_Logo_ENG_coloured_RGB.jpg" alt="logo" style="margin-right: 20px" width="250"/></a>
<a href="https://pc2.uni-paderborn.de/"><img align="top" src="https://cs.uni-paderborn.de/fileadmin-eim/informatik/fg/ce/MiscImages/PC2_logo.png" alt="logo" style="margin-right: 20px" width="250"/></a>
</p>

<p align="left">
<a href="https://www.eki-project.tech/"><img align="top" src="https://cs.uni-paderborn.de/fileadmin-eim/informatik/fg/ce/MiscImages/eki-RGB-EN-s.png" alt="logo" style="margin-right: 20px" width="250"/></a>
<a href="https://www.bmuv.de/"><img align="top" src="https://cs.uni-paderborn.de/fileadmin-eim/informatik/fg/ce/MiscImages/BMUV_Fz_2021_Office_Farbe_en.png" alt="logo" style="margin-right: 20px" width="250"/></a>
</p>
