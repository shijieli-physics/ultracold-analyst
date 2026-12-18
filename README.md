# UltraCold Analyst

**Shijie Li** · Public preview 0.1.0a1

How can two clouds have identical arrival-time and position histograms but different pair correlations?

UltraCold Analyst reads single-atom events, measures second-order correlations and fits spatial and time-of-flight distributions. The desktop app also models crossed optical dipole traps and estimates correlation contrast for thermal helium-4. All four tools run offline.

This preview includes synthetic examples only. A license has not yet been selected for this public repository.

![G2Processor showing a peak in the first time bin of a synthetic dataset](docs/desktop.png)

## Try the experiment

The example starts with 200 shots of 500 events each. Every shot contains 50 pairs whose arrival times differ by Gaussian jitter with a standard deviation of 5 µs. For the control, one partner in each pair moves forward by 100 shots, wrapping at the end. The event coordinates never change.

| Sample | First time bin, 0–10 µs | Shot jackknife standard error |
| --- | ---: | ---: |
| Partners in the same shot | 1.1927 | 0.0065 |
| Partners in different shots | 0.9992 | 0.0052 |

The example tests whether the estimator recovers an imposed timing correlation. The peak has a classical origin. It carries no evidence of quantum bunching.

## Install from this source tree

Use Python 3.11 or later and a C++ compiler. On macOS, install the Xcode Command Line Tools. On Windows, use the MSVC C++ Build Tools. On Linux, install a C++ compiler and Python development headers. Use a fresh environment for this preview.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install ".[gui]"
python -m ultracold_analyst
```

In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. The 3D views require a working OpenGL context.

1. Open **Try example → Paired arrival times**. Choose a parent folder. The app creates a new example directory and runs G2Processor.
2. Select **Try example → Shuffled control**. Compare the first point with the previous result.
3. In **XYProcessor**, choose **Load and Plot** to inspect the selected sample. Repeat for the other sample. Both give the same histograms.

For a terminal-only installation, run the following in an activated environment. The demo compares the histograms element by element. Omit `--output` to use temporary storage.

```sh
python -m pip install .
python -m ultracold_analyst.demo --output example-shots
```

## Use your own data

Store one shot per file. The default format is an N × 3 array of arrival time in seconds and Cartesian x and y in metres. Use a numeric NumPy `.npy` array or comma-separated `.txt` rows without a header. Choose a folder with at least two shots for G2Processor. XYProcessor can also read a single file.

| Tool | What you can obtain |
| --- | --- |
| G2Processor | Same-shot pair counts, mixed-shot normalization, Gaussian fits, CSV export |
| XYProcessor | Density maps, time-of-flight and spatial profiles, helium-4 thermometry, NPZ export |
| ODSimulator | Two-beam optical potential, trap centre, local frequencies and 3D sections |
| FFCalculator | Model estimates of correlation contrast, thermal sizes and phase-space density |

The model defaults illustrate the controls. Set the flight time, gravity, drop height, beam parameters and detection efficiency for your experiment. Exported JSON sidecars record local paths, filenames and hashes. Review those records before sharing them.

See [analysis conventions](docs/analysis.md), [contributors](AUTHORS.md) and [development notes](CONTRIBUTING.md).

## Project history

The first pair-counting scripts date to July 2022. By December 2022, the research code included Cython kernels and multiprocessing for correlation analyses up to fifth order. The desktop application took the name UltraCold Analyst in November 2023. This edition focuses on second-order analysis of already reconstructed events. Historical higher-order scripts, detector reconstruction, acquisition software and experimental files are outside this release.
