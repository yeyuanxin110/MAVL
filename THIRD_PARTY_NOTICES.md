# Third-party notices

## DINOv3

MAVL uses the official DINOv3-B/16 architecture through PyTorch Hub. DINOv3 is developed by Meta Platforms, Inc. and affiliates and is distributed under the separate DINOv3 License Agreement.

- Source: https://github.com/facebookresearch/dinov3
- License: [`licenses/DINOv3_LICENSE.md`](licenses/DINOv3_LICENSE.md)

The MAVL checkpoint contains parameters derived from the DINOv3 visual backbone. Use and redistribution of the checkpoint are subject to the DINOv3 License in addition to any terms that apply to the original code in this repository.

No DINOv3 source file is copied into this repository. PyTorch Hub retrieves the official source from Meta, or users may provide their own local DINOv3 checkout with `--dinov3-repo`.
