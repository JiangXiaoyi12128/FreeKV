from setuptools import setup, find_packages
from setuptools.command.build_ext import build_ext
from setuptools.extension import Extension
import os
import subprocess
import torch


class CMakeExtension(Extension):
    def __init__(self, name, sourcedir=""):
        Extension.__init__(self, name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)


class CMakeBuild(build_ext):
    def run(self):
        for ext in self.extensions:
            self.build_extension(ext)

    def build_extension(self, ext):
        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
        cmake_args = [
            f"-DCMAKE_PREFIX_PATH={torch.utils.cmake_prefix_path}",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
            "-DBUILD_SHARED_LIBS=ON",
            "-DCMAKE_VERBOSE_MAKEFILE=ON",
            f"-DFREEKV_USE_RAFT_CMAKE={os.environ.get('FREEKV_USE_RAFT_CMAKE', 'OFF')}",
            "-GNinja",
        ]
        if os.environ.get("CMAKE_CUDA_ARCHITECTURES"):
            cmake_args.append(
                f"-DCMAKE_CUDA_ARCHITECTURES={os.environ['CMAKE_CUDA_ARCHITECTURES']}"
            )

        build_temp = os.path.join(self.build_temp, ext.name)
        os.makedirs(build_temp, exist_ok=True)

        subprocess.check_call(["cmake", ext.sourcedir] + cmake_args, cwd=build_temp)
        build_args = ["cmake", "--build", ".", "--target", ext.name]
        if os.environ.get("MAX_JOBS"):
            build_args.extend(["--parallel", os.environ["MAX_JOBS"]])
        subprocess.check_call(
            build_args, cwd=build_temp
        )


setup(
    name="freekv",
    packages=find_packages(),
    ext_modules=[CMakeExtension("freekv_cpp", "freekv_cpp")],
    cmdclass={"build_ext": CMakeBuild},
    zip_safe=False,
)
