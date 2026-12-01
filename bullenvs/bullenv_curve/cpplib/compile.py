"""
python compile.py build_ext --inplace
を実行してコンパイルする
"""


from setuptools import setup, Extension
from pybind11.setup_helpers import Pybind11Extension, build_ext

ext_modules = [
    Pybind11Extension("slopup",
                      ["slopup.cpp"],
                      ),
]
setup(
    name="slopup",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)

ext_modules = [
    Pybind11Extension("cip",
                      ["cip.cpp"],
                      ),
]
setup(
    name="cip",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)

ext_modules = [
    Pybind11Extension("step_forward",
                      ["step_forward.cpp"],
                      ),
]
setup(
    name="step_forward",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)

ext_modules = [
    Pybind11Extension("cip_fix",
                      ["cip_fix.cpp"],
                      ),
]
setup(
    name="cip_fix",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)