# Copyright (c) 2022-2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].

"""
Setup of tgm_vla package
Author: Fanqi Pu
"""
from setuptools import setup, find_packages

requirements = [
    "numpy",
    "scipy",
    "einops",
    "pyrender",
    "transformers",
    "omegaconf",
    "natsort",
    "cffi",
    "pandas",
    "tensorflow",
    "pyquaternion",
    "matplotlib",
    "bitsandbytes",
    "triton",
    "transforms3d",
    "clip",
    "wandb",
    "iopath",
    "hydra-core==1.3.2",
    "pip",
    "yacs",
    "ftfy"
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
        "Programming Language :: Python :: 3.8",
        "Natural Language :: English",
        "Topic :: Scientific/Engineering",
    ],
    packages=['tgm_vla'],
    install_requires=requirements,
    extras_require={
        "xformers": [
            "xformers",
        ]
    },
)
