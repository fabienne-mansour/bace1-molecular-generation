# Comparative Evaluation of Pre-trained Molecular Language Models for De Novo Generation of BACE-1 Inhibitor Candidates

This capstone project investigates the adaptation of three pretrained molecular language models MolGPT, ChemGPT-19M and MolGen-large for de novo molecular generation within the chemical space of BACE-1 inhibitors.

## Project Overview

Generative molecular language models provide a way to explore chemical space by learning molecular representations and generating new structures. However, successful adaptation to a target-specific dataset does not necessarily guarantee that the resulting molecules will be valid, diverse, novel or chemically useful.

This project compares three pretrained Transformer-based molecular language models with different architectures, molecular representations and model scales. Each model was adapted using a curated dataset of experimentally validated BACE-1 inhibitors and evaluated within a common framework covering training behaviour, molecular generation quality and computational feasibility.

The project therefore investigates not only which model produced the strongest generation results, but also how model architecture, molecular representation, tokenizer compatibility, adaptation strategy and computational constraints influenced downstream behaviour.

## Research Question & Objectives

The central question of this project was:

> How effectively can pretrained molecular language models be adapted to generate novel BACE-1 inhibitor-like molecules under limited computational resources?

To investigate this question, the project aimed to:

- adapt three pretrained molecular language models to the same curated BACE-1 dataset;
- compare different Transformer architectures and molecular representations;
- evaluate generation using validity, uniqueness, novelty, drug-likeness and related molecular properties;
- examine whether training and validation performance translated into successful molecular generation;
- assess the practical computational requirements of each adaptation strategy.

## Models & Experimental Design

Three pretrained molecular language models were investigated, representing different combinations of architecture, molecular representation and adaptation strategy.

| Model | Architecture | Representation | Adaptation |
|---|---|---|---|
| **MolGPT** | Decoder-only Transformer (GPT-2) | SMILES | Full fine-tuning |
| **ChemGPT-19M** | Decoder-only Transformer (GPT-Neo) | SELFIES | Full fine-tuning |
| **MolGen-large** | Encoder–decoder Transformer (BART) | SELFIES | LoRA |

All three experiments used the same curated BACE-1 dataset and a common evaluation framework where possible, while allowing model-specific preprocessing, tokenization and adaptation when required. This provided a practical comparison of the models without treating differences in architecture, representation or computational requirements as if they were fully controlled experimental variables.

## Experimental Workflow

The three experiments followed a common workflow where possible, with model-specific changes introduced when required by the architecture, molecular representation or computational constraints.

```mermaid
flowchart LR
    A[Curated BACE-1 Dataset] --> B[Model-specific Preprocessing]
    B --> C[Tokenization]
    C --> D[Model Adaptation]
    D --> E[Molecular Generation]
    E --> F[Chemical Validation]
    F --> G[Molecular Quality Assessment]
    G --> H[Cross-model Comparison] 
