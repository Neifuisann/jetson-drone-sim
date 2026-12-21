"""Nano-feasible neural visual relocalization, local feature extraction, and global VPR package.

Designed for Jetson Nano 4 GB (Tegra X1 / Maxwell sm_53 / TensorRT 8.2.1 FP16 / Python 3.6.9):
  - `xfeat_trt.py`: XFeat (Potje et al., CVPR 2024; 0.66M params, 64-dim descriptors) TensorRT 8.2.1
    clean BN-folded + Conv8x8-unfold ONNX opset 11/13 exporter & Python 3.6.9 pure-NumPy runtime
    with zero-extra-CNN-cost Multi-Scale GeM global VPR descriptor.
  - `vpr_models.py`: Lightweight global VPR architectures (XFeat-Unified GeM-192, XFeat-VLAD-512,
    MobileNetV3-Small-GeM/ConvAP, ShuffleNetV2-x0.5-GeM) + exact FLOPs/MACs/RAM profiler &
    honest analytical Maxwell sm_53 roofline latency model.
  - `reloc_bench.py`: Offline visual relocalization, place recognition, and feature-matching
    benchmark on real D430 stereo IR hall flight bags & real belly fisheye floor videos.
"""
