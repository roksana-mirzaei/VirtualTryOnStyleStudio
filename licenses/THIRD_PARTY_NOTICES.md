# Third-Party Notices

This project uses software, code and pretrained model weights created by other people. This file lists each one with its authors, source, licence, and how it is used here.

The CC BY-NC-SA 4.0 licence in the root [LICENSE](../LICENSE) file does **not** replace any of the licences below. Each third-party item stays under its own licence and remains the property of its copyright holders.

The licences and revisions below were checked on 28 November 2026. Upstream projects can change their terms, so check the original source before you redistribute anything.

This is a technical record of licences, not legal advice.

## 1. Code included in this repository

| Project | Authors / copyright holders | Source | Licence | How it is used | Where |
|---|---|---|---|---|---|
| CatVTON | Zheng Chong et al. | [Paper](https://arxiv.org/abs/2407.15886), [code (Hugging Face Space)](https://huggingface.co/spaces/zhengchong/CatVTON) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | **Adapted** (copied and modified) | `tryon/pipeline.py`, `tryon/attn_processor.py`, `tryon/utils.py`, `tryon/mask.py`, `tryon/DensePose/__init__.py`, `tryon/Self_Correction_Human_Parsing/__init__.py`, `utils.py` |
| Hugging Face Diffusers | The HuggingFace Team | [github.com/huggingface/diffusers](https://github.com/huggingface/diffusers) | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | **Adapted** (via CatVTON): `AttnProcessor2_0` and image pre/post-processing helpers. Also installed as a dependency. | `tryon/attn_processor.py`, `utils.py` |
| Detectron2 | Facebook, Inc. and its affiliates (Meta AI Research) | [github.com/facebookresearch/detectron2](https://github.com/facebookresearch/detectron2) | [Apache 2.0](../detectron2/LICENSE) | **Copied** (vendored, unmodified apart from what upstream ships) | `detectron2/` |
| DensePose | Facebook, Inc. and its affiliates (Meta AI Research) | [detectron2/projects/DensePose](https://github.com/facebookresearch/detectron2/tree/main/projects/DensePose) | [Apache 2.0](../densepose/LICENSE) | **Copied** (vendored; same files as CatVTON's copy) | `densepose/` |
| Self-Correction Human Parsing (SCHP) | Copyright (c) 2020 Peike Li | [github.com/GoGoDuck912/Self-Correction-Human-Parsing](https://github.com/GoGoDuck912/Self-Correction-Human-Parsing) | [MIT](../tryon/Self_Correction_Human_Parsing/LICENSE) | **Copied** (network code, via CatVTON) | `tryon/Self_Correction_Human_Parsing/networks/` |
| HRNet (pose estimation) | Copyright (c) Microsoft, written by Bin Xiao | [github.com/leoxiaobin/deep-high-resolution-net.pytorch](https://github.com/leoxiaobin/deep-high-resolution-net.pytorch) | [MIT](https://github.com/leoxiaobin/deep-high-resolution-net.pytorch/blob/master/LICENSE) (notice kept in the file header) | **Copied** (via SCHP and CatVTON) | `tryon/Self_Correction_Human_Parsing/utils/transforms.py` |

Notes:

- **CatVTON.** The original GitHub repository (`github.com/Zheng-Chong/CatVTON`) is no longer available. The adapted files were compared with the authors' Hugging Face Space at revision `24a6952918a8c6168b89ae32ad61e7e447e3987b`, which is labelled `cc-by-nc-sa-4.0`. CatVTON's source files carry no copyright header of their own. Each adapted file in this repository now has a header that names the original, its licence and the changes made.
- **ShareAlike.** Because the adapted CatVTON code is under CC BY-NC-SA 4.0, our changes to it must be released under the same licence. The original CatVTON material is still the work of its authors.
- **Diffusers.** The Apache 2.0 notice for Diffusers-derived code was missing from CatVTON's copies. It has been restored in the file headers.

## 2. Pretrained model weights (not included in this repository)

None of these files are committed to this repository. `checkpoints/` is listed in `.gitignore`. Hugging Face models are downloaded at runtime.

The local files were checked by SHA-256 hash. All four files in `checkpoints/` are identical to the copies in CatVTON's model repository [zhengchong/CatVTON](https://huggingface.co/zhengchong/CatVTON) at revision `2969fcf85fe62f2036605716f0b56f0b81d01d79`. That repository is labelled `cc-by-nc-sa-4.0`. The DensePose and SCHP files in it were originally published by their own authors, under the terms listed here.

| Weights | Original authors | Where it comes from | Revision / check | Licence |
|---|---|---|---|---|
| `checkpoints/attn/tryon.safetensors` (try-on attention weights) | Zheng Chong et al. (CatVTON) | [zhengchong/CatVTON](https://huggingface.co/zhengchong/CatVTON), file `mix-48k-1024/attention/model.safetensors` | Same SHA-256 (`a1fc093f…`) at revision `2969fcf` | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| `booksforcharlie/stable-diffusion-inpainting` (UNet, scheduler, safety checker) | Runway and Stability AI (Stable Diffusion inpainting); this is a mirror | [huggingface.co/booksforcharlie/stable-diffusion-inpainting](https://huggingface.co/booksforcharlie/stable-diffusion-inpainting) | Revision `d260cf3646fe94c6d5d70820b77512f836d7cce2` (latest, not pinned in code) | [CreativeML OpenRAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license) |
| `stabilityai/sd-vae-ft-mse` (VAE) | Stability AI | [huggingface.co/stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse) | Revision `31f26fdeee1355a5c34592e401dd41e45d25a493` (latest, not pinned in code) | MIT |
| `checkpoints/densepose/model_final_162be9.pkl` (DensePose R_50_FPN_s1x, model ID 165712039) | Meta AI Research | [DensePose model zoo](https://github.com/facebookresearch/detectron2/blob/main/projects/DensePose/doc/DENSEPOSE_IUV.md#ModelZoo) | Same SHA-256 (`b8a73820…`) as Meta's official download | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) (models only; the code is Apache 2.0) |
| `checkpoints/human_parsing/exp-schp-201908261155-lip.pth`, `exp-schp-201908301523-atr.pth` | Peike Li et al. (SCHP) | [SCHP trained models](https://github.com/GoGoDuck912/Self-Correction-Human-Parsing#simple-out-of-box-extractor) | Same SHA-256 as CatVTON's copies | No separate licence is stated for the weights. The SCHP repository is MIT. |

Important points:

- **CreativeML OpenRAIL-M is not a non-commercial licence.** It allows commercial use but sets its own **use-based restrictions**, listed in Attachment A of the licence. Anyone who redistributes the weights must pass the same restrictions on and give users a copy of the licence. It is a different licence from CC BY-NC-SA and should not be treated as equivalent.
- **DensePose weights use CC BY-SA 3.0**, which differs from the Apache 2.0 licence of the DensePose code. It requires attribution and ShareAlike for the weights themselves.
- **Training data.** These models were trained by their authors on public datasets, each with its own terms (for example LIP and ATR for SCHP, and DensePose-COCO for DensePose). See each original paper for the datasets used. This project does not include or redistribute any datasets.
- **Hugging Face revisions are not pinned** in `drun.py` and `tryon/pipeline.py`, so a future upstream change could change what is downloaded. Pin `revision=` in `from_pretrained(...)` if you need reproducible, verified downloads.

## 3. Python dependencies (installed by pip, not included in this repository)

These packages are listed in [requirements.txt](../requirements.txt) and installed separately. Their licences, as declared on PyPI for the pinned version, are listed for reference. Transitive dependencies (packages these depend on) are not listed. Run `pip-licenses` in the Docker image for a complete list.

| Package | Version | Licence |
|---|---|---|
| [torch](https://github.com/pytorch/pytorch) | 2.1.2 | BSD-3-Clause |
| [torchvision](https://github.com/pytorch/vision) | 0.16.2 | BSD |
| [accelerate](https://github.com/huggingface/accelerate) | 0.31.0 | Apache 2.0 |
| [diffusers](https://github.com/huggingface/diffusers) | 0.29.2 | Apache 2.0 |
| [transformers](https://github.com/huggingface/transformers) | 4.27.3 | Apache 2.0 |
| [matplotlib](https://matplotlib.org/) | 3.9.1 | Matplotlib License (PSF-based) |
| [numpy](https://github.com/numpy/numpy) | 1.26.4 | BSD |
| [opencv-python](https://github.com/opencv/opencv-python) | 4.10.0.84 | Apache 2.0 |
| [pillow](https://github.com/python-pillow/Pillow) | 10.3.0 | HPND |
| [PyYAML](https://pyyaml.org/) | 6.0.1 | MIT |
| [scipy](https://github.com/scipy/scipy) | 1.13.1 | BSD |
| [setuptools](https://github.com/pypa/setuptools) | 51.0.0 | MIT |
| [scikit-image](https://github.com/scikit-image/scikit-image) | 0.24.0 | BSD |
| [tqdm](https://github.com/tqdm/tqdm) | 4.66.4 | MPL-2.0 AND MIT |
| [fvcore](https://github.com/facebookresearch/fvcore) | 0.1.5.post20221221 | Apache 2.0 |
| [cloudpickle](https://github.com/cloudpipe/cloudpickle) | 3.0.0 | BSD-3-Clause |
| [omegaconf](https://github.com/omry/omegaconf) | 2.3.0 | BSD |
| [pycocotools](https://github.com/ppwwyyxx/cocoapi) | 2.0.8 | FreeBSD (BSD-2-Clause) |
| [av (PyAV)](https://github.com/PyAV-Org/PyAV) | 12.3.0 | BSD |
| [uvicorn](https://github.com/encode/uvicorn) | unpinned | BSD-3-Clause |
| [fastapi](https://github.com/fastapi/fastapi) | unpinned | MIT |
| [python-multipart](https://github.com/Kludex/python-multipart) | unpinned | Apache 2.0 |

The Docker image also uses the base image `pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime`, which includes NVIDIA CUDA and cuDNN under NVIDIA's own licence terms.

## 4. Other materials

- `latent_diffiusion_model.png`, the diagram shown in the README, is original work by the project contributors and is covered by the root CC BY-NC-SA 4.0 licence.
