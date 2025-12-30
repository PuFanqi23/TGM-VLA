# Copyright (c) 2022-2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].

"""
Setup of tgm_vla package
Author: Fanqi Pu
"""
from setuptools import setup, find_packages

requirements = [
    "numpy==1.26.4",
    "scipy",
    "einops",
    "pyrender",
    "transformers==4.49.0",
    "omegaconf",
    "natsort",
    "cffi",
    "pandas",
    # "tensorflow",
    "pyquaternion",
    "matplotlib",
    "bitsandbytes==0.38.1",
    "triton",
    "transforms3d",
    "clip @ git+https://github.com/openai/CLIP.git",
    "wandb",
    "iopath",
    "opencv-python-headless==4.11.0.86",
    "hydra-core==1.3.2",
    "pip",
    "yacs",
    "ftfy",
    "open3d"
]

__version__ = "0.0.1"
setup(
    name="tgm_vla",
    version=__version__,
    description="TGM-VLA",
    long_description="TGM-VLA: Task-Guided Mixup for Sample-Efficient and Robust Robotic Manipulation",
    author="Fanqi Pu",
    author_email="pfq23@mails.tsinghua.edu.cn",
    url="",
    keywords="robotics,computer vision",
    classifiers=[
        "Programming Language :: Python",
        "Programming Language :: Python :: 3.10",
        "Natural Language :: English",
        "Topic :: Scientific/Engineering",
    ],
    packages=['tgm_vla'],
    install_requires=requirements,
    extras_require={
        "xformers": [
            "xformers==0.0.22.post7",
        ]
    },
)
