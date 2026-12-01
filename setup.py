from setuptools import setup, find_packages
from pathlib import Path

# Read the README for the long description
this_directory = Path(__file__).parent
long_description = ""
if (this_directory / "README.md").exists():
    long_description = (this_directory / "README.md").read_text(encoding="utf-8")

setup(
    name="rem-cl",
    version="1.0.0",
    author="Rajajayaruban T",
    author_email="rajajayarubant@gmail.com",
    description="Riemannian Equilibrium Manifolds for Continual Learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/rajajayarubantt/rem-cl",
    project_urls={
        "Bug Tracker": "https://github.com/rajajayarubantt/rem-cl/issues",
        "Paper": "https://arxiv.org/abs/XXXX.XXXXX",
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    # Keep 'src' as the package name so existing 'from src.model import ...' works
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "numpy>=1.24.0",
        "matplotlib>=3.7.0",
        "tqdm>=4.65.0",
    ],
    extras_require={
        "hf": [
            "huggingface_hub>=0.20.0",
            "gradio>=4.0.0",
        ],
        "dev": [
            "pytest>=7.0.0",
            "black",
            "flake8",
        ],
    },
)