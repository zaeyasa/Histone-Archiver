"""
Histone Archiver - GPU-Accelerated Compression Engine
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the README
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8") if (this_directory / "README.md").exists() else ""

setup(
    name="histone-archiver",
    version="0.1.0",
    author="Histone Contributors",
    author_email="contact@histone-archiver.dev",
    description="GPU-Accelerated Compression Engine - Compression is in its genes!",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/histone-archiver",
    project_urls={
        "Bug Tracker": "https://github.com/yourusername/histone-archiver/issues",
        "Documentation": "https://github.com/yourusername/histone-archiver#readme",
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: System :: Archiving :: Compression",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "click>=8.0.0",
        "tqdm>=4.64.0",
    ],
    extras_require={
        "cuda": [
            "cupy-cuda12x>=12.0.0",
            "numba>=0.57.0",
        ],
        "dev": [
            "pytest>=7.0.0",
            "pytest-benchmark>=4.0.0",
            "black>=23.0.0",
            "pylint>=2.17.0",
            "mypy>=1.0.0",
        ],
        "all": [
            "cupy-cuda12x>=12.0.0",
            "numba>=0.57.0",
            "pytest>=7.0.0",
            "pytest-benchmark>=4.0.0",
            "black>=23.0.0",
            "pylint>=2.17.0",
            "mypy>=1.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "histone=cli.main:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
