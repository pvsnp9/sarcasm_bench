# Evaluating Open-Source Vision-Language Models for Multimodal Sarcasm Detection

This repository contains the implementation and evaluation code for our paper ["Evaluating Open-Source Vision-Language Models for Multimodal Sarcasm Detection"](https://arxiv.org/abs/2510.11852) published in [ICDMW 2025 Workshop on Multimodal AI (MMAI)](https://icdmw25mmai.github.io/accepted_papers/index.html).

## Overview

This repository provides implementations and evaluation scripts for multiple Vision-Language Models (VLMs) for multimodal sarcasm detection. The supported models include:

- BLIP-2
- InstructBLIP
- LLaVA
- OpenFlamingo
- PaLI-GEMMA
- Qwen-VL
- Gemini
- LLAMA-3
- OpenAI

## Requirements

### Hardware Requirements
- CUDA-compatible GPU
- Sufficient GPU memory (recommended 24GB+)
- Linux operating system

### Software Requirements

1. Create a conda environment:
```bash
conda create -n sarcasm_vlm python=3.9
conda activate sarcasm_vlm
```

2. Install the required packages:
```bash
pip install -r requirements.txt
```

## Dataset Structure

The repository uses multiple datasets organized in the following structure:

```
data/
├── mmsd2.0/           # MMSD 2.0 Dataset
│   ├── dataset_image/
│   ├── text_json_clean/
│   └── text_json_final/
├── muse/              # MUSE Dataset
│   ├── images/
│   ├── test_df.tsv
│   ├── train_df.tsv
│   └── val_df.tsv
└── sarcnet/           # SarcNet Dataset
    ├── SarcNetTest.csv
    ├── SarcNetTrain.csv
    └── SarcNetVal.csv
```

## Running Experiments

### 1. Model-specific Running Scripts

Each model has its own running script in the form of a SLURM job file:

- BLIP-2: `runblip2.slurm`
- Gemini: `rungemini.slurm`
- GEMMA: `rungemma.slurm`
- InstructBLIP: `runinstruct.slurm`
- LLAMA-3: `runllama3.slurm`
- LLaVA: `runllava.slurm`
- OpenFlamingo: `runof.slurm`
- OpenAI: `runopenai.slurm`
- PaLI-GEMMA: `runpaligemma.slurm`
- Qwen-VL: `runqwen.slurm`

To run a specific model, use:
```bash
sbatch run<model>.slurm
```

For example, to run BLIP-2:
```bash
sbatch runblip2.slurm
```

### 2. Evaluation

After running the models, the results will be stored in the `logs/` directory. To compute the evaluation metrics across all experiments:

```bash
python compute_all_exp_score.py
```

This will generate comprehensive metrics including:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

The metrics for each model will be saved in the `logs/` directory with the format `<model_name>_metrics.json`.

## Output Structure

The results and outputs are organized as follows:

```
logs/                  # Contains all evaluation metrics
├── *_metrics.json     # Model-specific metrics
└── logs.txt          # General execution logs

outputs/              # Model outputs and predictions
├── explanation/      # Generated explanations
└── sbasne2/         # Model-specific outputs
```

## Citation

If you use this code or find our work helpful, please cite our paper:

```bibtex
@inproceedings{sarcasm_vlm_2025,
    title={Evaluating Open-Source Vision-Language Models for Multimodal Sarcasm Detection},
    author={},
    booktitle={2025 IEEE International Conference on Data Mining Workshops (ICDMW)},
    year={2025}
}
```

## License

MIT

## Contact

Tsuyog Basnet| sbasne2@gmu.edu 

## Acknowledgments

We thank the authors of the MMSD, MUSE, and SarcNet datasets for making their data available for research.