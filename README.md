# Hierarchical Context

![A tree showing 8 characters grouped into 4 pairs, 2 groups, then 1 context](docs/cover.png)

A WaveNet-inspired character model that progressively combines adjacent context representations. Custom PyTorch-style layers make the tensor shapes and normalization behavior explicit.

**[Get the browser explorer](docs/index.html)** · **[Read the notebook](WaveNet.ipynb)** · **[See the project collection](https://github.com/Sharanpreetham/SharanPreetham)**

To run the browser explorer, download this repository and open `docs/index.html`. It uses small examples you can change and replay.

## What is implemented

Eight characters become four pairs, then two groups, then one context vector. The implementation uses 24-dimensional embeddings, 128-unit hidden layers, custom `FlattenCons`, BatchNorm and tanh, with 76,579 parameters.

## Run it

Use Python 3.12 in a virtual environment. From this repository's root:

```shell
python -m pip install -r requirements.txt
python prepare_data.py
python -m jupyterlab WaveNet.ipynb
```

The dataset is downloaded only by the explicit setup command. It is not bundled in this repository.

## Evidence and limits

Saved notebook output reports training cross-entropy 1.7667 and validation cross-entropy 1.9927, using an 80/10/10 word split. These are historical notebook values, not a newly reproduced full training run; no test-set score is reported.

This is a hierarchical character model inspired by WaveNet, not the original audio WaveNet. Training uses 200,001 updates. A larger context does not by itself establish better performance without matched experiments.

<details>
<summary>Follow two neighbors into the next stage</summary>

Move from 8 positions to 4, then 2, then 1. Each step widens the portion of the input represented by a group.

</details>

## Learning context

This is a learning implementation in the progression covered by Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) and [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html). The repository demonstrates implementation practice and investigation; it is not presented as a novel architecture. External datasets and dependencies retain their own terms.
