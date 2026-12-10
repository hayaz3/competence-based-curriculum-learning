# Competence-Based Curriculum Learning for Multilingual Code Generation

**ICS 590 – Deep Learning**  
King Fahd University of Petroleum and Minerals (KFUPM)

## Project Overview

This project investigates whether ordering programming languages according to a pretrained model's existing language competence improves functional correctness in multilingual code generation.

The experiment uses Qwen2.5-Coder-3B-Instruct and considers four programming languages: C, C++, Java, and Python. Six curriculum strategies are compared under a common fine-tuning configuration:

- **C1:** Competence-based descending order.
- **C2:** Competence-based ascending order.
- **C3:** Manually selected language order.
- **C4:** Programming-language-family-based order.
- **C5:** Near-to-Far language order.
- **C6:** Mixed multilingual training.

Model performance is evaluated throughout training using execution-based functional correctness (Pass@1), alongside training and validation loss.

## Repository Structure

| Directory | Description |
|---|---|
| `initial_preprocessing/` | Original CodeNet filtering, deduplication, token-length analysis, and multilingual balancing. |
| `preprocessing/` | Additional dataset filtering, training and validation subset construction, sample preparation, dataset verification, and benchmark partitioning. |
| `hyperparameter_tuning/` | Hyperparameter tuning, completion generation, and execution-based evaluation. |
| `training/` | Main curriculum training experiments, checkpoint-based completion generation, and functional-correctness evaluation. |
| `evaluation/` | Benchmark wrappers, memory-efficient verification implementation, custom C test harness, and C container configuration. |

## Datasets

Two datasets are used in this project:

- **[IBM Project CodeNet](https://github.com/IBM/Project_CodeNet):** Used to construct balanced multilingual training and validation datasets.
- **[Ag-LiveCodeBench-X](https://huggingface.co/datasets/nuprl/Ag-LiveCodeBench-X):** Used to evaluate pretrained and fine-tuned models through execution-based functional correctness.

The datasets are not included in this repository. The preprocessing scripts document the filtering, sampling, and partitioning procedures used to construct the experimental datasets.

## Experimental Pipeline

1. Initial CodeNet preprocessing and multilingual balancing.
2. Additional filtering and construction of training and validation subsets.
3. Benchmark partitioning and pretrained model evaluation.
4. Hyperparameter tuning and configuration selection.
5. Fine-tuning under the six curriculum strategies.
6. Code generation at intermediate and final training checkpoints.
7. Execution-based verification and performance analysis.

## Execution Environments

The experimental pipeline was implemented across three environments:

- **Windows:** Local dataset preprocessing, preparation, and inspection.
- **RunPod:** GPU-based fine-tuning and code generation using an NVIDIA A40 GPU.
- **Ubuntu (WSL2):** Local execution-based verification using Podman containers.

The scripts retain their original environment-specific paths and execution configurations. The repository is organized according to the functional purpose of each script rather than its original execution location. File paths, directory structures, and import references may therefore require adjustment before execution in a different environment.

## Repository Scope

This repository contains the source code used in the experimental pipeline, including preprocessing, hyperparameter tuning, curriculum training, code generation, and functional-correctness evaluation.

Datasets, model weights, trained adapters, generated completions, and experimental output files are not included.
