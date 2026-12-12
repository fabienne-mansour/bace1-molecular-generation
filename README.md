# Comparative Evaluation of Pre-trained Molecular Language Models for De Novo Generation of BACE-1 Inhibitor-Like Molecules

This capstone project investigates the adaptation of three pretrained molecular language models: MolGPT, ChemGPT-19M and MolGen-large for de novo molecular generation within the chemical space of BACE-1 inhibitors.

**Tools:** Python, PyTorch, Hugging Face Transformers, RDKit, SELFIES, PEFT, LoRA, pandas, NumPy, Matplotlib, Jupyter Notebook.

## Table of Contents

- [Project Overview](#project-overview)
  - [Why BACE-1?](#why-bace-1)
  - [Dataset](#dataset)
- [Research Question & Objectives](#research-question--objectives)
- [Models & Experimental Design](#models--experimental-design)
- [Experimental Workflow](#experimental-workflow)
- [Experimental Development](#experimental-development)
- [Key Results](#key-results)
- [What the Experiments Revealed](#what-the-experiments-revealed)
- [Key Research Insight](#key-research-insight)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Clinical Perspective](#clinical-perspective)
- [Project Notebook](#project-notebook)
- [Tools & Technologies](#tools--technologies)
- [References](#references)
- [Disclaimer](#disclaimer)
 
## Project Overview

Generative molecular language models provide a way to explore chemical space by learning molecular representations and generating new structures. However, successful adaptation to a target-specific dataset does not necessarily guarantee that the resulting molecules will be valid, diverse, novel or chemically useful.

This project compares three pretrained Transformer-based molecular language models with different architectures, molecular representations and model scales. Each model was adapted using a curated dataset of experimentally validated BACE-1 inhibitors and evaluated within a common framework covering training behaviour, molecular generation quality and computational feasibility.

The project therefore investigates not only which model produced the strongest generation results, but also how model architecture, molecular representation, tokenizer compatibility, adaptation strategy and computational constraints influenced downstream behaviour.

### Why BACE-1?

BACE-1 is a key enzyme involved in the production of amyloid-beta peptides and has been extensively investigated as a therapeutic target in Alzheimer's disease. Its role in amyloid processing made BACE-1 inhibition an attractive strategy for reducing amyloid-beta production.

However, translating this biological rationale into successful therapies has proved difficult. Several BACE-1 inhibitors progressed into clinical development, but programmes were discontinued because of limited efficacy or safety concerns. BACE-1 also has physiological functions beyond amyloid precursor protein processing, while selectivity against related proteases such as BACE2 introduces additional challenges for inhibitor development.

BACE-1 therefore represents a scientifically relevant but therapeutically challenging target, making it an interesting case study for evaluating whether generative molecular language models can explore target-specific chemical space.

### Dataset

The project used the BACE-1 dataset distributed through DeepChem as the starting point for target-specific molecular generation. After preprocessing and activity-based filtering, 691 experimentally validated active BACE-1 inhibitors were retained for the generative modelling experiments.

[View the original BACE-1 dataset](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv)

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

| **Model** | **Architecture** | **Representation** | **Adaptation** |
| --- | --- | --- | --- |
| **[MolGPT](https://huggingface.co/jonghyunlee/MolGPT_pretrained-by-ZINC15)** | Decoder-only Transformer (GPT-2) | SMILES | Full fine-tuning |
| **[ChemGPT-19M](https://huggingface.co/ncfrey/ChemGPT-19M)** | Decoder-only Transformer (GPT-Neo) | SELFIES | Full fine-tuning |
| **[MolGen-large](https://huggingface.co/zjunlp/MolGen-large)** | Encoder–decoder Transformer (BART) | SELFIES | LoRA |

All three experiments used the same curated BACE-1 dataset and a common evaluation framework where possible, while allowing model-specific preprocessing, tokenization and adaptation when required. This provided a practical comparison of the models without treating differences in architecture, representation or computational requirements as if they were fully controlled experimental variables.

## Experimental Workflow

The three experiments followed a common workflow where possible, with model-specific changes introduced when required by the architecture, molecular representation or computational constraints.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'primaryColor': '#ffffff',
  'primaryTextColor': '#000000',
  'primaryBorderColor': '#555555',
  'lineColor': '#555555'
}}}%%

flowchart TD

A["Curated BACE-1 Dataset<br/>(SMILES)"] --> B["Common Data Preparation"]

B --> C1["MolGPT<br/>SMILES"]
B --> C2["ChemGPT-19M<br/>SELFIES"]
B --> C3["MolGen-large<br/>SELFIES"]

C1 --> D1["Full Fine-Tuning"]
C2 --> D2["Full Fine-Tuning"]
C3 --> D3["LoRA Adaptation"]

D1 --> E["Molecular Generation"]
D2 --> E
D3 --> E

E --> F["Common Evaluation Framework"]
F --> G["Cross-Model Comparative Analysis"]
```

### Experimental Development

The experimental strategy evolved as model-specific limitations became apparent. MolGPT required sequence-length filtering, ChemGPT-19M revealed tokenizer incompatibility and degraded post-training generation despite improving validation loss, while the size of MolGen-large made LoRA necessary for practical local adaptation.

These findings influenced the final evaluation strategy and showed that comparing molecular language models required more than training loss alone. Generation behaviour, molecular quality, diversity and computational feasibility also needed to be considered.

## Key Results

The three models produced substantially different outcomes after adaptation to the same BACE-1 dataset. For the cross-model comparison, molecular quality metrics were calculated using unique valid molecules to reduce the influence of repeated structures. For MolGPT, this resulted in a mean QED of 0.47 across 85 unique valid molecules, compared with 0.464 when all 87 valid molecules were included.

| Model | Validity (%) | Uniqueness (%) | Novelty (%) | Mean QED | Lipinski Compliance (%) |
|---|---:|---:|---:|---:|---:|
| MolGPT | 87.0 | 97.7 | 64.71 | 0.47 | 96.47 |
| ChemGPT-19M | N/A | N/A | N/A | N/A | N/A |
| MolGen-large | 100.0 | 7.0 | 100.00 | 0.29 | 100.00 |

ChemGPT-19M generation metrics are reported as unavailable because post-training generation degraded and did not support the same formal molecular evaluation applied to MolGPT and MolGen-large.

Under the investigated conditions, MolGPT provided the strongest overall balance between validity, molecular diversity, novelty and drug-likeness. MolGen-large achieved complete validity and novelty but generated only 7% unique molecules, showing that strong individual metrics did not necessarily correspond to useful overall generation.

<p align="center">
  <img src="./figures/cross_model_comparison_performance.png"
       alt="Cross-model molecular generation performance"
       width="850">
</p>

<p align="center">
  <em>Cross-model comparison of molecular generation performance following target-specific adaptation.</em>
</p> 

## What the Experiments Revealed

The three experiments highlighted different strengths and failure modes during target-specific molecular adaptation.

### MolGPT

MolGPT provided the strongest overall balance under the investigated conditions. Full fine-tuning was computationally manageable, and the model retained high uniqueness while generating molecules consistent with the target-specific chemical space explored in this study.

### ChemGPT-19M

ChemGPT-19M showed improving training and validation loss, but this did not translate into successful free-running molecular generation. Tokenizer incompatibility affecting 31.4% of the BACE-1 dataset also highlighted the importance of checking whether a pretrained molecular representation is fully compatible with the target-specific data before adaptation.

### MolGen-large

LoRA made adaptation of MolGen-large practical within the available computational environment. However, despite 100% validity and novelty, generation showed only 7% uniqueness. Increasing sampling freedom did not recover diversity, showing that high validity alone can hide important limitations in generative behaviour.

## Key Research Insight

> **Successful optimisation does not necessarily translate into successful molecular generation.**

Across the three experiments, training loss, validation loss and molecular validity provided useful information but did not fully describe downstream generation quality. Molecular language models therefore need to be evaluated using complementary measures of validity, uniqueness, novelty, diversity and molecular quality alongside their computational requirements.

## Limitations

Several limitations should be considered when interpreting the results of this study.

### Dataset and Chemical Space

The BACE-1 dataset used for fine-tuning was relatively small compared with the scale of the pretrained molecular language models. This may limit coverage of the target-specific chemical space and increase the risk of over-specialisation during adaptation.

### Model Comparison and Adaptation Strategy

The three models differed in architecture, molecular representation and adaptation strategy. MolGPT and ChemGPT-19M were fully fine-tuned, while MolGen-large required LoRA due to computational constraints. Therefore, the study represents a practical comparison of molecular language model adaptation rather than a fully controlled architecture benchmark.

### Representation and Tokenizer Compatibility

MolGPT used SMILES, whereas ChemGPT-19M and MolGen-large used SELFIES. Because these differences were combined with changes in architecture and pretraining, the independent effect of molecular representation could not be determined. In addition, ChemGPT-19M revealed tokenizer compatibility challenges when adapting pretrained models to target-specific data.

### Computational Metrics and Biological Validation

The evaluation focused on computational measures including validity, uniqueness, novelty, drug-likeness and molecular similarity. These metrics provide useful information about generated structures but do not establish BACE-1 inhibitory activity, binding affinity, safety or therapeutic potential.

The generated molecules should therefore be considered computational hypotheses requiring further computational and experimental validation.

## Future Work

Future work could extend this project beyond target-specific molecular generation toward a more integrated BACE-1 discovery workflow. Larger and more diverse activity datasets could support improved adaptation and target-guided generation, while controlled experiments could further investigate molecular representation, tokenizer compatibility and parameter-efficient fine-tuning.

Generated molecules could then pass through additional computational screening before experimental investigation, allowing candidates to be prioritised using predicted BACE-1 activity, structure-based interactions, pharmacological properties and synthetic accessibility.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'primaryColor': '#ffffff',
  'primaryTextColor': '#000000',
  'primaryBorderColor': '#555555',
  'lineColor': '#555555'
}}}%%

flowchart TD

    A["Expanded BACE-1 Dataset"]
    B["Target-Guided Molecular Generation"]
    C["Validity, Novelty & Diversity"]
    D["BACE-1 Activity Prediction"]
    E["Molecular Docking"]
    F["ADMET & BBB Prediction"]
    G["Synthetic Accessibility"]
    H["Candidate Prioritisation"]
    I["Chemical Synthesis"]
    J["Experimental BACE-1 Validation"]

    A --> B --> C --> D --> E
    E --> F --> G --> H --> I --> J
```
This future pipeline would move the project from generating molecular hypotheses toward progressively evaluating which structures may justify further experimental investigation.

## Clinical Perspective

Rentosertib, formerly ISM001-055, provides a real example of how AI-enabled molecular discovery can progress toward clinical investigation. The oral small-molecule TNIK inhibitor was developed for idiopathic pulmonary fibrosis following AI-supported target identification and generative molecular design.

In 2025, a randomised Phase 2a trial involving 71 patients reported generally manageable safety and tolerability and observed the greatest improvement in forced vital capacity at the highest investigated dose. In July 2026, a Phase III clinical trial of rentosertib was initiated, illustrating the extensive translational pathway separating AI-enabled molecular discovery from testing a potential therapy in patients.

The case provides important context for this project. The molecules generated in this capstone represent an early computational stage of such a pathway. Molecular validity, novelty and drug-likeness can help identify structures for further investigation, but they do not establish biological activity, safety or therapeutic efficacy.

> Generative AI does not replace drug discovery; it changes where drug discovery can begin.

### Related Research

- [Nature Medicine: A generative AI-discovered TNIK inhibitor for idiopathic pulmonary fibrosis](https://www.nature.com/articles/s41591-025-03743-2)
- [Phase III clinical trial initiation for rentosertib](https://insilico.com/news/xmjsn4l091-insilico-initiates-phase-iii-clinical-tr)

## Project Notebook

The complete experimental workflow is available in the Jupyter notebook, including data preparation, model inspection, fine-tuning, diagnostic investigations, molecular generation, chemical evaluation and cross-model comparison.

[View the complete project notebook](./bace1_molecular_generation.ipynb)

## Environment and Reproducibility

The project was developed in Python using PyTorch, Hugging Face Transformers, RDKit and related libraries.

To install the listed dependencies:

```bash
pip install -r requirements.txt
```

The Jupyter notebook contains the complete experimental workflow. The BACE-1 dataset is loaded from the publicly available DeepChem source described above, and pretrained models are downloaded from Hugging Face.

Full reproduction of the fine-tuning experiments requires additional computational resources and compatible dependency versions. Trained model checkpoints are not included in this repository.

The notebook documents the original experimental results and methodological limitations. 

## Tools & Technologies

| Area | Tools |
|---|---|
| Programming | Python, Jupyter Notebook |
| Deep Learning | PyTorch, Hugging Face Transformers |
| Molecular Informatics | RDKit, SELFIES |
| Model Adaptation | PEFT, LoRA |
| Data Analysis | pandas, NumPy |
| Visualisation | Matplotlib |
| Model Sources | Hugging Face Hub |
| Version Control | Git, GitHub |

## References

1. Bagal, V., Aggarwal, R., Vinod, P. K., & Priyakumar, U. D. (2022). [*MolGPT: Molecular Generation Using a Transformer-Decoder Model.*](https://doi.org/10.1021/acs.jcim.1c00600) Journal of Chemical Information and Modeling, 62(9), 2064–2076.

2. Frey, N. C., Soklaski, R., Axelrod, S., Samsi, S., Gómez-Bombarelli, R., Coley, C. W., & Gadepally, V. (2023). [*Neural Scaling of Deep Chemical Models.*](https://doi.org/10.1038/s42256-023-00740-3) Nature Machine Intelligence, 5, 1297–1305.

3. Fang, Y., Zhang, N., Chen, Z., Guo, L., Fan, X., & Chen, H. (2024). [*Domain-Agnostic Molecular Generation with Chemical Feedback.*](https://proceedings.iclr.cc/paper_files/paper/2024/hash/ed7dd1e32cf9b0abf664bf0e891527e5-Abstract-Conference.html) International Conference on Learning Representations (ICLR).

4. Krenn, M., Häse, F., Nigam, A. K., Friederich, P., & Aspuru-Guzik, A. (2020). [*Self-referencing embedded strings (SELFIES): A 100% robust molecular string representation.*](https://doi.org/10.1088/2632-2153/aba947) Machine Learning: Science and Technology, 1(4), 045024.

5. Yoo, S., & Kim, J. (2024). [*Adapt-cMolGPT: A Conditional Generative Pre-Trained Transformer with Adapter-Based Fine-Tuning for Target-Specific Molecular Generation.*](https://doi.org/10.3390/ijms25126641) International Journal of Molecular Sciences, 25(12), 6641.

6. Xu, Z., Ren, F., Wang, P. et al. (2025). [*A generative AI-discovered TNIK inhibitor for idiopathic pulmonary fibrosis: a randomized phase 2a trial.*](https://doi.org/10.1038/s41591-025-03743-2) Nature Medicine, 31, 2602–2610.

7. Coimbra, J. R., Resende, R., Custódio, J. B. A., Salvador, J. A. R., & Santos, A. E. (2024). [*BACE1 Inhibitors for Alzheimer's Disease: Current Challenges and Future Perspectives.*](https://pubmed.ncbi.nlm.nih.gov/38943390/) Journal of Alzheimer's Disease, 101(S1), S53–S78. 

8. Ghosh, A. K. (2024). [*BACE1 inhibitor drugs for the treatment of Alzheimer's disease: Lessons learned, challenges to overcome, and future prospects.*](https://doi.org/10.35772/ghm.2024.01033) Global Health & Medicine, 6(3), 164–168.

### Clinical Update

Insilico Medicine. (2026). [*Insilico Initiates Phase III Clinical Trial for Rentosertib, Its AI-Empowered TNIK Inhibitor for Idiopathic Pulmonary Fibrosis.*](https://insilico.com/news/xmjsn4l091-insilico-initiates-phase-iii-clinical-tr)

## Disclaimer

This project was developed for educational and research purposes as part of an AI and drug discovery portfolio. The generated molecules are computational hypotheses and have not been experimentally validated for BACE-1 activity, safety or therapeutic efficacy.

The results should not be interpreted as medical advice or as evidence that any generated molecule represents a viable drug candidate.

## Copyright

© 2026 Fabienne Mansour. All rights reserved.

This repository is shared publicly for portfolio, educational and research demonstration purposes. No permission is granted to reproduce, redistribute, or create derivative works from the code, notebooks, figures, or written content without prior permission.
