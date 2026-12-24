## Installation

### Requirements
- Linux with Python 3.10.19
- PyTorch 2.7.0+cu128 and [torchvision](https://github.com/pytorch/vision/) 0.22.0+cu128 that matches the PyTorch installation.
  Install them together at [pytorch.org](https://pytorch.org) to make sure of this. Note, please check
  PyTorch version matches that is required by Detectron2.
- Detectron2 0.6: use the bundled, modified Detectron2 at `./detectron2`.
- OpenCV 4.12.0.88 (`opencv-python-headless`) is optional but needed by demo and visualization
- `pip install -r requirements.txt`

### CUDA kernel for MSDeformAttn
After preparing the required environment, run the following command to compile CUDA kernel for MSDeformAttn:

`CUDA_HOME` must be defined and points to the directory of the installed CUDA 12.8 toolkit.

```bash
cd ovusis/modeling/S3B/ops
sh make.sh
```

#### Building on another system
To build on a system that does not have a GPU device but provide the drivers:
```bash
TORCH_CUDA_ARCH_LIST='12.0' FORCE_CUDA=1 python setup.py build install
```

### Example conda environment setup
```bash
conda create --name ovs python=3.10.19 -y
conda activate ovs
python -m pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128 torchaudio==2.7.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install opencv-python-headless==4.12.0.88

# under your working directory
git clone https://github.com/Linzy0227/OV-USIS.git OVUSIS-Master
python -m pip install --no-build-isolation -e ./OVUSIS-Master/detectron2
pip install git+https://github.com/cocodataset/panopticapi.git@7bb4655548f98f3fedc07bf37e9040a992b054b0
pip install cityscapesScripts==2.2.4
cd OVUSIS-Master
pip install -r requirements.txt
pip install open_clip_torch==3.2.0
cd ovusis/modeling/S3B/ops
sh make.sh
cd ../../../..
```

