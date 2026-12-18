"""Build the offline pair counter from source."""
import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup

setup(ext_modules=cythonize(
    [Extension("ultracold_analyst.g2core1", ["src/ultracold_analyst/g2core1.pyx"],
               language="c++", include_dirs=[np.get_include()])],
    build_dir="build/cython", compiler_directives={"language_level": 3},
))
