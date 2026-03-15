from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext_modules = [
    Pybind11Extension(
        "hmcls._core",
        ["src/hmcls/_core.cpp"],
        define_macros=[("VERSION_INFO", '"0.1.0"')],
        cxx_std=17,
    ),
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    package_dir={"": "src"},
    packages=["hmcls"],
)
