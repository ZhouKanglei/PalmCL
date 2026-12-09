# Third-party code

`handdagt/` contains the parts of [HandDAGT](https://github.com/cwc1260/HandDAGT) (Cheng et al., ECCV 2024) used by the
benchmark: the network (`network_handdagt.py`, `pointutil.py`, `convNeXT/`, `model/hourglass.py`), the depth crop and
augmentation utilities (`dataloader/loader.py`), and the PointNet++ CUDA operators (`pointNet/pointnet2_ops_lib`, from
[Pointnet2_PyTorch](https://github.com/erikwijmans/Pointnet2_PyTorch), released under the Unlicense). HandDAGT is
released under the MIT license, see `handdagt/LICENSE`. The loader keeps only the classes used here, and the default
CUDA architecture list in `pointnet2_ops_lib/setup.py` covers recent GPUs.

`../baselines/` holds the continual learning baselines and the `ContinualModel` / `Buffer` utilities. They are adapted
from [mammoth](https://github.com/aimagelab/mammoth) (MIT license), whose copyright headers are kept in the files.
