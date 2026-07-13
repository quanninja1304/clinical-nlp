# Development Environment

This project uses Conda for the local development environment.

## Recommended Setup

Create a project-local Conda environment:

```powershell
cd D:\REsearch\vtar\clinical-nlp
conda env create --prefix .\.conda --file environment.yml
```

Activate it:

```powershell
conda activate D:\REsearch\vtar\clinical-nlp\.conda
```

Verify:

```powershell
python --version
python -m pytest --version
```

## Why Python 3.11

The system Python currently detected on this machine is Python 3.14, which is
too new for many ML/NLP packages. Python 3.11 is a safer baseline for the core
validator, scorer, data tooling, and later ML stack.

## Dependency Policy

The initial environment is intentionally light. It supports schema validation,
official score simulation, data checks, and basic text matching. Heavy ML
packages such as PyTorch, Transformers, FAISS, vLLM, or llama.cpp bindings should
be added later when their story needs them, with CUDA compatibility checked
explicitly.
