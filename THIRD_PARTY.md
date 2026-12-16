# Third-party model weights

DINOv2 was developed by Meta / Facebook Research. The original project is
https://github.com/facebookresearch/dinov2 and is distributed under Apache 2.0.
The license is included in `licenses/DINOv2-LICENSE`.

The bundled ONNX exports were published by Xenova and are included unchanged:

| Local file | Source and revision | SHA-256 |
|---|---|---|
| `dino_small.onnx` | [Xenova/dinov2-small](https://huggingface.co/Xenova/dinov2-small/tree/c2bb04a51fab207c420665f1946016107bffc701), `onnx/model.onnx` | `83141175ec78b4ff9a2bb58a4c7c264ba0054d1c2e122e5a8114b79a8d4179ea` |
| `dino_base_u8.onnx` | [Xenova/dinov2-base](https://huggingface.co/Xenova/dinov2-base/tree/d623d125a29e343851bcedff293fdc8b6bda292b), `onnx/model_uint8.onnx` | `14cb8a8ec2fb4f1e238dfd3871cfb84848b235c8cc6e785c269f6a1789b40d1a` |

Both local checksums match the upstream LFS metadata. Dataset references and
the sources used for training are documented in `EXPERIMENTO_LPP.md`.
This notice does not relicense the project's other files or datasets.
