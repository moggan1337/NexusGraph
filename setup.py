"""
NexusGraph - Graph Neural Network Framework
Setup Script
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="nexusgraph",
    version="1.0.0",
    author="moggan1337",
    author_email="",
    description="A comprehensive Graph Neural Network framework for node classification, link prediction, and graph representation learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/moggan1337/NexusGraph",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Mathematics",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.21.0",
        "scipy>=1.7.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.950",
        ],
        "examples": [
            "matplotlib>=3.5.0",
            "networkx>=2.6.0",
        ],
    },
    keywords=[
        "graph neural network",
        "gnn",
        "deep learning",
        "graph representation learning",
        "knowledge graph",
        "link prediction",
        "node classification",
    ],
    project_urls={
        "Bug Reports": "https://github.com/moggan1337/NexusGraph/issues",
        "Source": "https://github.com/moggan1337/NexusGraph",
        "Documentation": "https://github.com/moggan1337/NexusGraph#readme",
    },
)
