# Development

Use Python 3.11 or later and a C++ toolchain in a fresh environment. Build from the repository root.

```sh
python -m pip install -e ".[gui]"
python -m unittest discover -s tests -t .
python -m ultracold_analyst.demo
```

Reinstall after editing the Cython source. The GUI test uses Qt's offscreen platform. Test interactive 3D views separately on a system with OpenGL.

For a numerical change, describe the affected observable, units and selection rules. Add a deterministic test that compares a small calculation with an independent reference where possible. Include controls for empty bins and boundary values. Separate changes to model assumptions from changes to plotting.

Use synthetic data for examples and bug reports. Do not attach laboratory data, calibration files, unredacted export sidecars or third-party binaries. Describe any borrowed code and include the relevant permission or license information.
