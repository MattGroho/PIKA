"""
Setup script for PIKA - Pokemon Image Classification & Pokedex App
"""
from setuptools import setup, find_packages
from pathlib import Path

# Read the README file
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

setup(
    name="pika-pokedex",
    version="2.0.0",
    author="Matthew Grohotolski",
    description="A Pokemon Pokedex app with image classification using deep learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/MattGroho/PIKA",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Multimedia :: Graphics :: Capture :: Digital Camera",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.8",
    install_requires=[
        "tensorflow>=2.10.0,<2.16.0",
        "numpy>=1.21.0,<1.25.0",
        "pandas>=1.3.0",
        "opencv-python>=4.5.0",
        "Pillow>=9.0.0",
        "scikit-image>=0.19.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "scikit-learn>=1.0.0",
        "kivy>=2.1.0",
        "kivymd>=1.1.1",
        "selenium>=4.0.0",
        "requests>=2.27.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
        ],
        "advanced": [
            "playwright>=1.30.0",
            "imagehash>=4.3.0",
            "albumentations>=1.3.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "pika-train=main:main",
            "pika-scrape=GoogleScraper:main",
        ],
    },
)

