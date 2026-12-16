<h1 align="center">GRV-SAM3: Spatially Grounded Recall and Verification<br>for Referring Video Object Segmentation</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Paper-coming%20soon-lightgrey">
  <a href="https://drive.google.com/file/d/1Ch9REyQFS-fmgcBqxfG-Wm-GvI19TQdL/view"><img src="https://img.shields.io/badge/Weights-Google%20Drive-green"></a>
  <img src="https://img.shields.io/badge/Backbone-Qwen3--VL--4B-blue">
  <img src="https://img.shields.io/badge/Segmenter-SAM3-blue">
</p>

GRV-SAM3 segments the object a sentence refers to in a video. It keeps SAM3 frozen and adds two
LoRA adapters on a single Qwen3-VL-4B-Instruct backbone:

- **Ground** reads the expression and a few frames, names the category of the referent, and predicts
  a response map trained with mask supervision.
- **Recall** prompts SAM3 with that category so that every instance of it enters the candidate pool.
  Strong regions of the response map that no candidate covers are added as point prompts.
- **Verify** scores each candidate track with a Yes/No question over four frames and keeps the
  top-scoring candidates; the number of targets comes from a counting prompt.

## News

- **2026.12** Code and weights released.

## Release status

- [x] Inference and evaluation code for ReVOS, MeViS, Ref-YouTube-VOS, Ref-DAVIS17 and ReasonVOS
- [x] Training code for both adapters, including the object-level category labelling of ReVOS
- [x] Model weights
- [ ] Paper link

## Model zoo

| Model | Backbone | Segmenter | Weights | Download |
|---|---|---|---|---|
| GRV-SAM3 | [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | [SAM3](https://huggingface.co/facebook/sam3) | `grv_sam3.safetensors` (345 MB) | [Google Drive](https://drive.google.com/file/d/1Ch9REyQFS-fmgcBqxfG-Wm-GvI19TQdL/view) |

Only the fine-tuned parts are released, in one file: the Ground LoRA with its response decoder and the
Verify LoRA. The backbone and SAM3 come from their official pages.

## Installation

Python 3.11, PyTorch 2.8 with CUDA 12.x. Inference fits on one 32 GB GPU.

```bash
git clone https://github.com/ly-rrrrr/GRV-SAM3.git && cd GRV-SAM3
conda create -n grv python=3.11 -y && conda activate grv
pip install -r requirements.txt
pip install -e third_party/SAM3-DMS
```

Download all weights with one command:

```bash
bash scripts/download_weights.sh
```

SAM3 is a gated model: request access on its [HuggingFace page](https://huggingface.co/facebook/sam3) and
run `hf auth login` once before the script. The script checks the SHA-256 of the GRV-SAM3 file and
unpacks it, so the weights end up in

```
pretrained/
├── Qwen3-VL-4B-Instruct/     # Qwen/Qwen3-VL-4B-Instruct
├── sam3/sam3.pt              # facebook/sam3
├── grv_sam3.safetensors      # GRV-SAM3 weights (Google Drive)
└── GRV-SAM3/
    ├── ground/               # Ground LoRA, response decoder, tokenizer with the <TGT> token
    └── verify/               # Verify LoRA
```

`bash scripts/download_weights.sh qwen|sam3|grv` fetches one part. Weights in other locations can be
passed to the scripts with `BASE=...`, `CKPT=...` and `SAM3_CKPT=...`.

## Data preparation

Download the benchmarks from their official pages and arrange them as below (symbolic links are fine).
[docs/DATA.md](docs/DATA.md) lists the expected files in each folder.

```
data/
├── video_datas/
│   ├── revos/
│   ├── mevis/{train,valid_u,valid}/
│   ├── Ref-Youtube-VOS/{train,valid}/
│   └── davis17/{train,valid,meta_expressions}/
└── ReasonVOS/
```

## Evaluation

```bash
bash test.sh                          # ReVOS, MeViS, Ref-YouTube-VOS, Ref-DAVIS17, ReasonVOS
bash test.sh revos davis17            # selected benchmarks
LIMIT=3 GPU=0 bash test.sh davis17    # quick check on three videos
```

Each benchmark runs through `scripts/evaluate.sh <dataset> [all|ground|run|eval]`, which writes
`outputs/<dataset>_<split>/` with three sub-folders: `ground/` (category words and response maps),
`words/` (category recall followed by Verify) and `final/` (the full method). The official metric is
computed for both. Interrupted runs resume where they stopped.

MeViS defaults to `valid_u`. With `SPLIT=valid` the script writes the masks for the evaluation server.
ReasonVOS is used for zero-shot evaluation only.

## Training

Both adapters are trained on the train splits of MeViS, Ref-YouTube-VOS, Ref-DAVIS17 and ReVOS.
`train.sh` runs the stages in order; intermediate outputs go to `work/` (`GRV_WORK=...` to move it)
and every stage resumes from finished work.

```bash
bash train.sh labels <api-model>       # object-level category words for ReVOS
GPUS=0,1 bash train.sh ground          # Ground: LoRA r16 on all language layers, response decoder on layer 12, 2 epochs
GPUS=0,1 bash train.sh pools           # Ground outputs and SAM3 candidate pools of the training expressions
GPUS=0,1,2,3 bash train.sh verify      # Verify: LoRA r16, Yes/No scoring of the cached candidates
GROUND=work/ground/ckpt/checkpoint-<step> bash train.sh pack   # pretrained/grv_sam3.safetensors, unpacked
```

Notes

- `labels` calls an OpenAI-compatible multimodal API once per annotated ReVOS object. Set
  `OPENAI_BASE_URL` and `OPENAI_API_KEY` (or put them in a file and pass `ENV_FILE=...`).
- Ref-YouTube-VOS uses its annotated categories. The words for MeViS and DAVIS17 and the held-out
  video lists are read from `data/labels/` (see [docs/DATA.md](docs/DATA.md)).
- The released Ground adapter used 2 GPUs with gradient accumulation 4; the Verify adapter used 4 GPUs.
  Other GPU counts keep the effective batch size.
- `configs/verify/train.yaml` records the Verify recipe and `configs/inference.yaml` the inference settings.

## Code structure

```
GRV-SAM3/
├── train.sh, test.sh               # entry points
├── scripts/
│   ├── evaluate.sh                 # inference and evaluation on one benchmark
│   ├── download_weights.sh         # Qwen3-VL-4B, SAM3 and the GRV-SAM3 weights
│   └── train/                      # single training stages (labels, Ground, pools, Verify)
├── configs/                        # inference config, Verify training recipe, prompts
├── grv_sam3/
│   ├── ground/                     # Ground model, data, training, prediction
│   ├── recall/                     # SAM3 concept recall, point prompts from the response map
│   ├── verify/                     # Verify model, cached training data, training
│   ├── pipeline/                   # end-to-end inference (runner.py) and its building blocks (core.py)
│   ├── labels/                     # ReVOS category labelling, Ground training records
│   ├── pools/                      # Ground outputs, candidate pools and Verify cache of the train splits
│   ├── data/                       # dataset access, ground truth, metric functions
│   └── eval/                       # official metric of each benchmark
├── tools/                          # pack / unpack the weight file, ReVOS layout for Verify training
├── tests/                          # CPU tests
└── third_party/SAM3-DMS/           # SAM3 with decoupled memory selection
```

`pip install pytest && python -m pytest` runs the CPU tests (no GPU, data or weights needed).

## Acknowledgements

This code builds on [SAM3](https://github.com/facebookresearch/sam3),
[SAM3-DMS](https://github.com/FudanCVL/SAM3-DMS), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) and
[Sa2VA](https://github.com/magic-research/Sa2VA). The metric code follows the evaluation code released
with ReVOS, MeViS, Ref-YouTube-VOS, Ref-DAVIS17, ReasonVOS and [VideoLISA](https://github.com/showlab/VideoLISA).
`third_party/SAM3-DMS` keeps its original license; the few lines changed there are marked `GRV-SAM3:`.

## Citation

The BibTeX entry will be added with the paper.
