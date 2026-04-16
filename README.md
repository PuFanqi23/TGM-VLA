<p align="center">
    <h1 align="center">
        TGM-VLA: Task-Guided Mixup for 
        <br>
        Sampling-Efficient and Robust Robotic Manipulation
    </h1>
</p>

<!-- <p align="center">
  Fanqi Pu, 
  Lei Jiang<sup>†</sup>, 
  Wenming Yang<sup>†</sup>
  <br>
  <sup>†</sup>Equal Advising
</p> -->

<p align="center">
  <strong>Download:</strong> 
  <a href="https://huggingface.co/datasets/FanqiPu/TGM-VLA-Replay-Buffer/tree/main">📊 Replay Buffer</a> |
  <a href="https://huggingface.co/FanqiPu/TGM-VLA/tree/main">📦 Checkpoints</a> |
  <a href="https://huggingface.co/FanqiPu/TGM-VLA/tree/main/videos">🎥 Videos</a>
</p>


TGM-VLA is a Vision-Language-Action framework that enhances robotic manipulation through three synergistic innovations: (1) a temporally-balanced sampling strategy that eliminates keyframe redundancy, reducing storage by 80% while accelerating training 5×; (2) an inverse-color point cloud projection branch that resolves perceptual ambiguity for dark objects, boosting success rates by over 20% on relevant tasks; and (3) a task-guided point cloud mixup method that enhances robustness to unseen distractors and multi-modal goals. Our unified approach achieves new state-of-the-art performance on RLBench and Colosseum benchmarks.

<p align="center">
  <img src="./pictures/network.png" width="100%">
</p>
<!-- ![](./pictures/network.png) -->

## Table of Contents

- [Environment Setup](#environment-setup)
- [Training](#training)
- [Evaluation](#evaluation)
- [Common Questions](#common-questions)
- [Acknowledgement](#acknowledgement)

## Environment Setup

### Install

- Tested (Recommended) Versions: Python 3.10. We used CUDA 12.1.
- **Step 1:**
  We recommend using [conda](https://docs.conda.io/en/latest/miniconda.html) and creating a virtual environment.

```
conda create -n tgm_vla python=3.10
conda activate tgm_vla
```

- **Step 2:** Install PyTorch and PyTorch3D. Make sure the PyTorch version is compatible with the CUDA version. One recommended version compatible with CUDA 12.1 and PyTorch3D can be installed with the following command. For example, we utilize torch==2.1.0+cu121 and torchvison==0.16.0+cu121.

```
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
pip install fvcore iopath -i https://pypi.org/simple
pip install pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt210/download.html
```

- **Step 3:** Install CoppeliaSim. PyRep requires version **4.1** of CoppeliaSim. Download and unzip CoppeliaSim:
- [Ubuntu 16.04](https://downloads.coppeliarobotics.com/V4_1_0/CoppeliaSim_Player_V4_1_0_Ubuntu16_04.tar.xz)
- [Ubuntu 18.04](https://downloads.coppeliarobotics.com/V4_1_0/CoppeliaSim_Player_V4_1_0_Ubuntu18_04.tar.xz)
- [Ubuntu 20.04](https://downloads.coppeliarobotics.com/V4_1_0/CoppeliaSim_Player_V4_1_0_Ubuntu20_04.tar.xz)

Once you have downloaded CoppeliaSim, add the following to your *~/.bashrc* file. (__NOTE__: the 'EDIT ME' in the first line)

```
export COPPELIASIM_ROOT=<EDIT ME>/PATH/TO/COPPELIASIM/INSTALL/DIR
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$COPPELIASIM_ROOT
export QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
export DISPLAY=:1.0
```

Remember to source your .bashrc (`source ~/.bashrc`) or  .zshrc (`source ~/.zshrc`) after this.

(**NOTE**: when you are using a headless device, it seems that the last line is unnecessary, and sometimes even cause problems.)

- **Step 4:** Clone this repository and install tgm_vla and other submodules.

```bash
git clone https://github.com/PuFanqi23/TGM-VLA.git
cd TGM-VLA
```

**Important:** The repository uses Git LFS for scene files (`.ttt`, `.ttm`). A regular `git clone` only downloads small pointer files (~130 bytes) instead of the actual binary scenes. To fix this, install Git LFS and pull the real files:

```bash
# Install Git LFS locally (no root required)
wget --no-check-certificate https://github.com/git-lfs/git-lfs/releases/download/v3.5.1/git-lfs-linux-amd64-v3.5.1.tar.gz
tar -xf git-lfs-linux-amd64-v3.5.1.tar.gz
cd git-lfs-3.5.1/
PREFIX=$HOME ./install.sh

cd ..
echo 'export PATH="$HOME/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc

git lfs install
git lfs pull
```

After pulling, verify the files are real binaries by running:

```bash
ls -lh tgm_vla/libs/PyRep/robot_ttms/arms/*.ttm
```

Then, install the library and submodules.

To locally install the repository, you can either `pip install -e '.[xformers]'` to install the library with [xformers](https://github.com/facebookresearch/xformers) or `pip install -e .` to install without it. We recommend using the former as improves speed. However, sometimes the installation might fail due to the xformers dependency. In that case, you can install the library without xformers. The performance difference between the two is minimal but speed could be slower without xformers.

```
pip install -e '.[xformers]' 
```

Note that for bug-free implementation, we still suggest installing without `xformers` as below.

```
pip install -e .
```

Install, required libraries for PyRep, RLBench, Colosseum, YARR, PerAct Colab, and Point Renderer.

```
pip install -e tgm_vla/libs/RLBench
pip install -e tgm_vla/libs/robot-colosseum 
pip install -e tgm_vla/libs/YARR 
pip install -e tgm_vla/libs/peract_colab
pip install --no-build-isolation -e tgm_vla/libs/PyRep
pip install --no-build-isolation -e tgm_vla/libs/point-renderer 
```

- **Step 5:** Download pretrained weights and dataset.

Please download pretrained weights for loading SAM2 Network using the following command.

```
cd tgm_vla/network/sam2_train/checkpoints
bash download_ckpts.sh
```

- For experiments on RLBench, we use pre-generated dataset provided by [PerAct](https://github.com/peract/peract#download). Please follow the [rlbench.md](data/rlbench.md) to download the dataset and place them under `TGM-VLA/data/rlbench/xxx` where `xxx` is either `train`, `test`, or `val`.
- For experiments on Colosseum, we use pre-generated dataset provided by [Colosseum challenge](https://huggingface.co/datasets/colosseum/colosseum-challenge/tree/main). Please follow the [colosseum.md](data/colosseum.md) to download the dataset and place them under `TGM-VLA/data/colosseum/xxx` where `xxx` is either `train` or  `test`.
- Same as PerAct, our dataloader is also based on [YARR](https://github.com/stepjam/YARR). YARR creates a replay buffer on the fly which can increase the startup time. We provide an option to directly load the replay buffer from the disk. We recommend the pre-generated replay buffer as it reduces the startup time. We have optimized sampling strategy and released a 5x smaller  [replay buffer](https://huggingface.co/datasets/FanqiPu/TGM-VLA-Replay-Buffer/tree/main). After downloading, uncompress the replay buffer(s) (`tar -xf <task_name>.tar.xz`) and place it under `TGM_VLA/tgm_vla/replay_buffer/` as below.

```
replay_buffer
├── colosseum_train_aug
├── colosseum_train_key
├── rlbench_train_aug
└── rlbench_train_key
```

- Note that is useful only if you want to train TGM-VLA from scratch and not needed if you want to evaluate the pre-trained model.

## Training

### Training TGM-VLA on RLBench

To train TGM-VLA on all RLBench tasks, use the following command:

```
bash train_rlbench.sh
```

In this example, we use 2 A6000 GPUs on 1 node. Change the `nproc_per_node` and `nnodes` flags depending on available compute. Note that `bs` in configs denotes batch size per GPU, and `lr` will be adjusted by total batch size by default following previous works. Be careful when using different number of GPUs.

### Training TGM-VLA on Colosseum

To train TGM-VLA on all Colosseum tasks, use the following command:

```
bash train_colosseum.sh
```

### More details about `train_rlbench/colosseum.sh`

- wandb in offline mode is used by default, if you want to attach your wandb api key, please change the first line of training command and use the following command:

```
WANDB_API_KEY="<your_wandb_api_key>" \
torchrun --nproc_per_node="2" --nnodes="1" \
  tools/train_rlbench.py \
  --exp_cfg_path configs/exp_rlbench_cfg.yaml \
  --mvt_cfg_path configs/mvt_cfg.yaml
```

- if you want to turn wandb off, you can either change `wandb` in `configs/exp_cfg.yaml` to `False`, or config it as:

```
WANDB_MODE="offline" \
torchrun --nproc_per_node="2" --nnodes="1" \
  tools/train_rlbench.py \
  --exp_cfg_path configs/exp_rlbench_cfg.yaml \
  --mvt_cfg_path configs/mvt_cfg.yaml
```

- the parameters in for `experiment` and `rvt` can be overwritten by two ways:

  - specifying the path of a yaml file
  - manually overwriting using a `opts` string of format `<param1> <val1> <param2> <val2> ..`

## Evaluation

### Evaluate TGM-VLA on RLBench

Download the [pretrained TGM-VLA model](https://huggingface.co/FanqiPu/TGM-VLA/tree/main). Place the model (`model_rlbench.pth` trained for 12 epochs with batch size 24 using 2 A6000 GPUs) and the config files under the folder `TGM_VLA/tgm_vla/runs/tgmvla_test/`. The model checkpoint excludes optimizer state to save disk space. Run evaluation using (from folder `TGM_VLA/tgm_vla`):

```
bash test_rlbench.sh
```

Note that the training process involves significant randomness, primarily due to how data is sampled in each batch (retraining may get different results as well). Additionally, randomness is introduced during evaluation by the sampling-based motion planner used in RLBench. As a result, the evaluation results of the pretrained TGM-VLA may not be perfectly aligned with those reported in the paper, but they remain nearly identical.

### Evaluate TGM-VLA on Colosseum

Download the [pretrained TGM-VLA model](https://huggingface.co/FanqiPu/TGM-VLA/tree/main). Place the model (`model_colosseum.pth` trained for 12 epochs with batch size 24 using 2 A6000 GPUs) and the config files under the folder `TGM_VLA/tgm_vla/runs/tgmvla_test/`. The model checkpoint excludes optimizer state to save disk space. Run evaluation using (from folder `TGM_VLA/tgm_vla`):

```
bash test_colosseum.sh <VARIATION_NUM>
```

`<VARIATION_NUM>`: Integer from 0 to 14, corresponding to different environment variations in Colosseum. For example, if you want to evaluate variation 0, run the command:

```
bash test_colosseum.sh 0
```

## Common Questions

We are running our code mainly on a headless server. Here are some solutions to the issues we met.

- If you get error like `cannot find file libcoppeliaSim.so.1`, this might because that library specifically looks for `libcoppeliaSim.so.1`, but the actual shared library file is named `libcoppeliaSim.so`. Try running:

```
ln -sf /path/CoppeliaSim/libcoppeliaSim.so /path/CoppeliaSim/libcoppeliaSim.so.1
```

- If you get error saying no display found when running evaluation, make sure you have added the `headless` flag, then try to install `xvfb`, and run the eval command as something like:

```
xvfb-run -a -s "-screen 0 1400x900x24" \
  python eval.py \
  ...
```

Below are some common questions when running RVT's repository. Since our repository is built upon it, those problems might also be valuable.

- If you face issues installing `xformers` and PyTorch3D, information in this issue might be useful https://github.com/NVlabs/RVT/issues/45.
- If you get qt plugin error like `qt.qpa.plugin: Could not load the Qt platform plugin "xcb" <somepath>/cv2/qt/plugins" even though it was found`, try uninstalling opencv-python and installing opencv-python-headless

```
pip uninstall opencv-python
pip install opencv-python-headless
```

- If you are having issues running evaluation on a headless server, please refer to https://github.com/NVlabs/RVT/issues/2#issuecomment-1620704943.
- If you want to generate visualization videos, please refer to https://github.com/NVlabs/RVT/issues/5.

If these still cannot solve your issue, please try search on RVT's [issues](https://github.com/NVlabs/RVT/issues). If the problem still persists after that, please feel free to raise an issue to this repository.

## Acknowledgement

We sincerely thank the authors of the following repositories for sharing their code.

- [PerAct](https://github.com/peract/peract)
- [PerAct Colab](https://github.com/peract/peract_colab/tree/master)
- [PyRep](https://github.com/stepjam/PyRep)
- [RLBench](https://github.com/stepjam/RLBench/tree/master)
- [Colosseum](https://robot-colosseum.github.io/)
- [YARR](https://github.com/stepjam/YARR)
- [RVT](https://github.com/NVlabs/RVT)
- [SAM2ACT](https://github.com/sam2act/sam2act)
- [BridgeVLA](https://github.com/BridgeVLA/BridgeVLA)
