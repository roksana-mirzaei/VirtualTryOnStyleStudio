# Collaborators

- [Gbenga Ailesanmi](https://github.com/gbengailesanmi)
- [ParadoxVII](https://github.com/ParadoxVII)
- [Soujanya Joshi](https://github.com/SoujanyaJoshi24)
- [Roksana Mirzaei](https://github.com/roksana-mirzaei)
# Virtual Try-On Style Studio

This repository contains a virtual try-on project developed as part of a group learning. The code and models provided are intended strictly for educational and experimental use only. **This project is not intended for commercial applications or production environments.**

## Background

Virtual try-on technology is computer vision and deep learning to digitally fit clothing onto images of people. The goal of this project is to explore and experiment with state-of-the-art techniques for human parsing, pose estimation, and image synthesis to enable realistic garment transfer. By combining DensePose, semantic segmentation, and generative models such as Stable Diffusion, this pipeline can map garments onto a target person while preserving body structure and appearance. The project serves as a hands-on platform for understanding and advancing virtual try-on research.

This is an ML-driven data pipeline for virtual try-on.

![Sample Virtual Try-On](latent_diffiusion_model.png)

## Main Pre‑Requisite Libraries

- **Detectron2**: Facebook AI’s detection framework. Backbone for DensePose, providing detection and instance segmentation used in the pose/body‑part pipeline.
- **DensePose**: Dense human pose estimation on top of Detectron2. Maps person pixels to a 3D surface to segment body parts (torso, arms, legs, hands), so we know what to preserve vs. where to place garments.
- **Diffusers (from Hugging Face)**: Stable Diffusion tooling for generation. Uses the stable-diffusion-inpainting model from “booksforcharlie”, including VAE (AutoencoderKL), UNet, and a DDIM‑style scheduler for garment transfer and blending.
- **Transformers (from Hugging Face)**: Model zoo utilities. Provides CLIP image processing/encoding and convenient pre‑trained model loading and feature extraction.
- **Self‑Correction Human Parsing (SCHP)**: Semantic human segmentation (ATR/LIP schemes) to separate clothes, face, hair, accessories, etc., producing precise masks for the try‑on edits.
- **PyTorch**
- **FastAPI**

## Documentation

Project documentation: [https://roksana-mirzaei.github.io/2026/01/23/VirtualTryOn.html](https://roksana-mirzaei.github.io/2026/01/23/VirtualTryOn.html)

## How to Run This Project

* You need an NVIDIA GPU (see requirements in the repo).
* Build and deploy the Docker image, or deploy on Hugging Face Spaces with an NVIDIA machine.

## License

This project is licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/). The full legal text is in the [LICENSE](LICENSE) file.

In plain English:

- **Free for learning, research and personal use.** You can use, copy and change this project for non-commercial purposes.
- **No commercial use.** You may not use this project, or anything built from it, for commercial purposes.
- **Give credit.** If you share this project or a modified version, credit the original authors, link to the licence, and say what you changed.
- **Share alike.** If you share a modified version, you must release it under the same CC BY-NC-SA 4.0 licence.
- **Contributions are welcome.** See [Contributing](#contributing) below.

This summary is for convenience only. The [LICENSE](LICENSE) file is the legally binding text.

### Scope of this licence

The CC BY-NC-SA 4.0 licence applies only to the original work created by the project contributors, including their original source code and documentation, and their changes to adapted code.

It does not replace, modify or override the original licences of third-party software, adapted code, pretrained models, model weights, datasets or other externally sourced materials included in or used by this project.

Third-party materials remain the property of their respective copyright holders and are governed by their original licences and terms. Code adapted from CatVTON was originally licensed under CC BY-NC-SA 4.0, and it stays under that licence with credit to its original authors. Please read the [Third-party licences](#third-party-licences) and [Acknowledgements / Credits](#acknowledgements--credits) sections before using or redistributing this project.

### Third-party licences

For a full list of every third-party component, with authors, sources, licences and verified revisions, see [licenses/THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md).

These folders and files contain code from other projects and keep their original licences and copyright notices:

| Folder | Original project | Licence |
|---|---|---|
| `detectron2/` | [Detectron2](https://github.com/facebookresearch/detectron2) | Apache 2.0, see [detectron2/LICENSE](detectron2/LICENSE) |
| `densepose/` | [DensePose](https://github.com/facebookresearch/detectron2/tree/main/projects/DensePose) (part of Detectron2) | Apache 2.0, see [densepose/LICENSE](densepose/LICENSE) |
| `tryon/Self_Correction_Human_Parsing/` | [Self-Correction Human Parsing](https://github.com/GoGoDuck912/Self-Correction-Human-Parsing) | MIT, see [tryon/Self_Correction_Human_Parsing/LICENSE](tryon/Self_Correction_Human_Parsing/LICENSE) |
| `tryon/Self_Correction_Human_Parsing/utils/transforms.py` | [HRNet](https://github.com/leoxiaobin/deep-high-resolution-net.pytorch) by Microsoft | MIT, notice kept in the file header |
| `tryon/pipeline.py`, `tryon/attn_processor.py`, `tryon/utils.py`, `tryon/mask.py`, `tryon/DensePose/__init__.py`, `tryon/Self_Correction_Human_Parsing/__init__.py`, `utils.py` | Adapted from [CatVTON](https://arxiv.org/abs/2407.15886); parts come from [Diffusers](https://github.com/huggingface/diffusers) | CC BY-NC-SA 4.0 (Diffusers parts: Apache 2.0), notice at the top of each file |

**Model weights are not included in this repository.** They are downloaded separately and keep their own licences. See [Model weights](#model-weights).

## Acknowledgements / Credits

This project builds on the work of the following projects. We thank their authors.

- **[CatVTON](https://arxiv.org/abs/2407.15886)** by Zheng Chong et al. ([Hugging Face Space](https://huggingface.co/spaces/zhengchong/CatVTON)). The try-on pipeline (`tryon/pipeline.py`), the attention processors and adapter helpers (`tryon/attn_processor.py`, `tryon/utils.py`), the mask generator (`tryon/mask.py`), the DensePose and SCHP wrappers (`tryon/DensePose/`, `tryon/Self_Correction_Human_Parsing/__init__.py`) and the image helpers in `utils.py` are adapted from CatVTON, with modifications (renamed classes and functions, restructured code, a FastAPI service and evaluation metrics). The pretrained try-on attention weights are also CatVTON's (see [Model weights](#model-weights)). CatVTON is licensed under CC BY-NC-SA 4.0.
- **[Hugging Face Diffusers](https://github.com/huggingface/diffusers)** (Apache 2.0). Used for the VAE, UNet, DDIM scheduler and safety checker. Parts of the pipeline and attention code follow Diffusers' implementations.
- **[Stable Diffusion inpainting](https://huggingface.co/booksforcharlie/stable-diffusion-inpainting)**. The base inpainting model. The model weights are under the [CreativeML OpenRAIL-M licence](https://huggingface.co/spaces/CompVis/stable-diffusion-license). They are downloaded from Hugging Face at runtime and are **not** included in this repository. The VAE [stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse) (MIT) is downloaded the same way.
- **[Detectron2](https://github.com/facebookresearch/detectron2) and [DensePose](https://github.com/facebookresearch/detectron2/tree/main/projects/DensePose)** by Meta AI Research (Apache 2.0). Bundled in `detectron2/` and `densepose/`.
- **[Self-Correction Human Parsing (SCHP)](https://github.com/GoGoDuck912/Self-Correction-Human-Parsing)** by Peike Li et al. (MIT). The network code is bundled in `tryon/Self_Correction_Human_Parsing/`. `utils/transforms.py` in that folder comes from Microsoft's [HRNet](https://github.com/leoxiaobin/deep-high-resolution-net.pytorch) (MIT).
- **Other libraries:** [PyTorch](https://pytorch.org/), [Hugging Face Transformers](https://github.com/huggingface/transformers), [Accelerate](https://github.com/huggingface/accelerate), [FastAPI](https://fastapi.tiangolo.com/), [OpenCV](https://opencv.org/) and [scikit-image](https://scikit-image.org/) (used for the SSIM/PSNR metrics in `evaluation/`).

### Model weights

None of these files are in this repository. Each one keeps its own licence, which can be different from the licence of the code that loads it. The local checkpoints were checked by SHA-256 hash against the upstream files. See [licenses/THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md#2-pretrained-model-weights-not-included-in-this-repository) for exact revisions.

| Weights | Used for | Source | Licence |
|---|---|---|---|
| `checkpoints/attn/tryon.safetensors` | Try-on attention weights | CatVTON's `mix-48k-1024/attention/model.safetensors` from [zhengchong/CatVTON](https://huggingface.co/zhengchong/CatVTON) (identical file, renamed) | CC BY-NC-SA 4.0 |
| `booksforcharlie/stable-diffusion-inpainting` | Base inpainting UNet and scheduler | [Hugging Face](https://huggingface.co/booksforcharlie/stable-diffusion-inpainting), downloaded at runtime | [CreativeML OpenRAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license) |
| `stabilityai/sd-vae-ft-mse` | VAE | [Hugging Face](https://huggingface.co/stabilityai/sd-vae-ft-mse), downloaded at runtime | MIT |
| `checkpoints/densepose/model_final_162be9.pkl` | DensePose R_50_FPN_s1x | [DensePose model zoo](https://github.com/facebookresearch/detectron2/blob/main/projects/DensePose/doc/DENSEPOSE_IUV.md#ModelZoo) | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) (the DensePose *code* is Apache 2.0) |
| `checkpoints/human_parsing/exp-schp-*-{atr,lip}.pth` | SCHP human parsing (ATR and LIP) | [SCHP trained models](https://github.com/GoGoDuck912/Self-Correction-Human-Parsing) | No separate licence stated for the weights; the SCHP repository is MIT |

All four files in `checkpoints/` are identical to the copies in CatVTON's model repository [zhengchong/CatVTON](https://huggingface.co/zhengchong/CatVTON).

**Note on CreativeML OpenRAIL-M:** this is not a non-commercial licence like CC BY-NC-SA. It has its own use-based restrictions, and anyone who redistributes the weights must pass those restrictions on. Read the [full licence](https://huggingface.co/spaces/CompVis/stable-diffusion-license) before using the Stable Diffusion weights.

### References

If you use this project in research, please cite the original works it is built on:

- Zheng Chong et al. *CatVTON: Concatenation Is All You Need for Virtual Try-On with Diffusion Models.* 2024. [arXiv:2407.15886](https://arxiv.org/abs/2407.15886)
- Robin Rombach et al. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022. [arXiv:2112.10752](https://arxiv.org/abs/2112.10752)
- Jiaming Song et al. *Denoising Diffusion Implicit Models.* ICLR 2021. [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)
- Rıza Alp Güler et al. *DensePose: Dense Human Pose Estimation In The Wild.* CVPR 2018. [arXiv:1802.00434](https://arxiv.org/abs/1802.00434)
- Yuxin Wu et al. *Detectron2.* 2019. [github.com/facebookresearch/detectron2](https://github.com/facebookresearch/detectron2)
- Peike Li et al. *Self-Correction for Human Parsing.* IEEE TPAMI 2020. [arXiv:1910.09777](https://arxiv.org/abs/1910.09777)
- Ke Sun et al. *Deep High-Resolution Representation Learning for Human Pose Estimation.* CVPR 2019. [arXiv:1902.09212](https://arxiv.org/abs/1902.09212)

## Contributing

Pull requests are welcome. By contributing to this project, you agree that your contributions are licensed under the [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) licence.
