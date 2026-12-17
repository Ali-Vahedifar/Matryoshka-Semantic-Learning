"""MSL training with standard convolutions (--std-conv).

    python -m experiments.ablation.train --std-conv --tasks imgc --epochs 200
"""

import os
import runpy
import sys

import torch.nn as nn

STD = "--std-conv" in sys.argv
if STD:
    sys.argv.remove("--std-conv")


class StdConvResidual(nn.Module):
    """Inverted residual with the depthwise-separable pair replaced by a standard 3x3 convolution"""

    def __init__(self, cin, cout, stride=1, expand=4):
        super().__init__()
        hid = cin * expand
        self.use_res = stride == 1 and cin == cout
        self.net = nn.Sequential(
            nn.Conv2d(cin, hid, 1, bias=False), nn.BatchNorm2d(hid), nn.ReLU6(inplace=True),
            nn.Conv2d(hid, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = self.net(x)
        return x + out if self.use_res else out


def use_std_conv():
    import MSL.encoders
    MSL.encoders.InvertedResidual = StdConvResidual


if __name__ == "__main__":
    if STD:
        use_std_conv()
        a = sys.argv
        out = a[a.index("--out") + 1] if "--out" in a else "./runs/msl"
        tag = a[a.index("--tag") + 1]
        os.makedirs(os.path.join(out, tag), exist_ok=True)
        open(os.path.join(out, tag, "std_conv"), "w").write("standard convolutions in the image encoder\n")
    runpy.run_module("MSL.train_msl", run_name="__main__", alter_sys=True)
