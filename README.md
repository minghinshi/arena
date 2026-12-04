# ARENA solutions

My solutions for the [Alignment Research Engineer Accelerator (ARENA)](https://www.arena.education/) [course materials](https://learn.arena.education/). ARENA is a technical AI safety programme where students are taught the basics of doing research that ensures the safety of AI agents/models.

ARENA is divided into five chapters. Each chapter consists of many parts. My solutions are located at `[chapter]/exercises/[part]/answers.py`.

Note: I have not participated ARENA in-person.

## Setup

```bash
curl https://raw.githubusercontent.com/minghinshi/arena/refs/heads/main/setup.sh | bash -s -- cu132
```

This will clone the repository into `~/arena/`.

PyTorch for CUDA 13.2 is used by default. To use ROCm 10.1 (my laptop), replace `cu132` with `rocm` in the command.

## Progress

Unlisted parts are **not started**.

| Part                                              | Progress        |
| ------------------------------------------------- | --------------- |
| 1.1: Transformers from scratch                    | Up to section 3 |
| 1.2: Introduction to mechanistic interpretability | Done            |
