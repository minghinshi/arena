# %% Setup 1
import arena_lib

exercises_dir, section_dir = arena_lib.setup("1.3.3")

# %% Setup 2
import gc
import itertools
import os
import random
import re
from dataclasses import dataclass
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any, Literal, TypeAlias

import circuitsvis as cv
import einops
import pandas as pd
import plotly.express as px
import requests
import torch as t
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from IPython.display import HTML, IFrame, display
from jaxtyping import Float, Int, Real
from rich import print as rprint
from rich.table import Table
from sae_lens import (
    SAE,
    ActivationsStore,
    GatedTrainingSAEConfig,
    LanguageModelSAERunnerConfig,
    LanguageModelSAETrainingRunner,
    LoggingConfig,
    SAETransformerBridge,
    upload_saes_to_huggingface,
)
from sae_lens.loading.pretrained_saes_directory import get_pretrained_saes_directory
from sae_vis import SaeVisConfig, SaeVisData, SaeVisLayoutConfig
from tabulate import tabulate
from torch import Tensor
from tqdm.auto import tqdm
from transformer_lens import ActivationCache
from transformer_lens.hook_points import HookPoint
from transformer_lens.utilities.components_utils import get_act_name
from transformer_lens.utilities.exploratory_utils import test_prompt

device = t.device(
    "mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu"
)


def _get_hook_layer(sae: SAE) -> int:
    """Extract the layer number from an SAE's hook name (e.g. 'blocks.7.hook_resid_pre' → 7)."""
    return int(sae.cfg.metadata.hook_name.split(".")[1])


import part33_interp_with_saes.tests as tests
import part33_interp_with_saes.utils as utils

MAIN = __name__ == "__main__"

# LOW_GPU_MEM fires automatically on GPUs with less than 28 GiB (e.g. Colab's 16GB T4), or with no CUDA GPU at all.
LOW_GPU_MEM = (
    not t.cuda.is_available() or t.cuda.get_device_properties(0).total_memory / (1024**3) < 28
)
print(
    f"{LOW_GPU_MEM=}"
    + (": gemma-2b-it in bfloat16, smaller sae_vis batches" if LOW_GPU_MEM else "")
)

# %% Show all SAE releases
metadata_rows = [
    [data.model, data.release, data.repo_id, len(data.saes_map)]
    for data in get_pretrained_saes_directory().values()
]

# Print all SAE releases, sorted by base model
print(
    tabulate(
        sorted(metadata_rows, key=lambda x: x[0]),
        headers=["model", "release", "repo_id", "n_saes"],
        tablefmt="simple_outline",
    )
)


# %% Check an SAE release of GPT-2
def format_value(value):
    return (
        "{{{!r}: {!r}, ...}}".format(*next(iter(value.items())))
        if isinstance(value, dict) and value
        else repr(value)
    )


release = get_pretrained_saes_directory()["gpt2-small-res-jb"]

print(
    tabulate(
        [[k, format_value(v)] for k, v in release.__dict__.items()],
        headers=["Field", "Value"],
        tablefmt="simple_outline",
    )
)

# %% Check each SAE in the release
data = [[id, path, release.neuronpedia_id[id]] for id, path in release.saes_map.items()]

print(
    tabulate(
        data,
        headers=["SAE id", "SAE path (HuggingFace)", "Neuronpedia ID"],
        tablefmt="simple_outline",
    )
)

# %% Load the SAE after layer 7
t.set_grad_enabled(False)

gpt2_sae = SAE.from_pretrained(
    release="gpt2-small-res-jb",
    sae_id="blocks.7.hook_resid_pre",
    device=str(device),
)

gpt2 = SAETransformerBridge.boot_transformers(
    "gpt2", device=device, **gpt2_sae.cfg.metadata.model_from_pretrained_kwargs
)

# %% Check the SAE
print(
    tabulate(
        list(gpt2_sae.cfg.__dict__.items()) + list(gpt2_sae.cfg.metadata.items()),
        headers=["name", "value"],
        tablefmt="simple_outline",
    )
)


# %% Exercise 1.1: Find interesting latents / "features"
def display_dashboard(
    sae_release="gpt2-small-res-jb",
    sae_id="blocks.7.hook_resid_pre",
    latent_idx=0,
    width=800,
    height=600,
):
    release = get_pretrained_saes_directory()[sae_release]
    neuronpedia_id = release.neuronpedia_id[sae_id]

    url = f"https://neuronpedia.org/{neuronpedia_id}/{latent_idx}?embed=true&embedexplanation=true&embedplots=true&embedtest=true&height=300"

    print(url)
    display(IFrame(url, width=width, height=height))


latent_idx = random.randint(0, gpt2_sae.cfg.d_sae)
display_dashboard(latent_idx=latent_idx)

# %% Run the SAE on a test prompt
prompt = "Mitigating the risk of extinction from AI should be a global"
answer = " priority"

# First see how the model does without SAEs
test_prompt(prompt, answer, gpt2)

# Test our prompt, to see what the model says
with gpt2.saes(saes=[gpt2_sae]):
    test_prompt(prompt, answer, gpt2)

# Same thing, done in a different way
gpt2.add_sae(gpt2_sae)
test_prompt(prompt, answer, gpt2)
gpt2.reset_saes()  # Remember to always do this!

# Using `run_with_saes` method in place of standard forward pass
logits = gpt2(prompt, return_type="logits")
logits_sae = gpt2.run_with_saes(prompt, saes=[gpt2_sae], return_type="logits")
answer_token_id = gpt2.to_single_token(answer)

# Getting model's prediction
top_prob, token_id_prediction = logits[0, -1].softmax(-1).max(-1)
top_prob_sae, token_id_prediction_sae = logits_sae[0, -1].softmax(-1).max(-1)

print(f"""Standard model:
    top prediction = {gpt2.to_string(token_id_prediction)!r}
    prob = {top_prob.item():.2%}
SAE reconstruction:
    top prediction = {gpt2.to_string(token_id_prediction_sae)!r}
    prob = {top_prob_sae.item():.2%}
""")

# %% Get the SAE activations
_, cache = gpt2.run_with_cache_with_saes(prompt, saes=[gpt2_sae])

for name, param in cache.items():
    if "hook_sae" in name:
        print(f"{name:<43}: {tuple(param.shape)}")

# %% Check active latents of final token
# Get top activations on final token
_, cache = gpt2.run_with_cache_with_saes(
    prompt,
    saes=[gpt2_sae],
    stop_at_layer=_get_hook_layer(gpt2_sae) + 1,
)
sae_acts_name = "blocks.7.hook_in.hook_sae_acts_post"
sae_acts_post = cache[sae_acts_name][0, -1, :]

# Plot line chart of latent activations
px.line(
    sae_acts_post.cpu().numpy(),
    title=f"Latent activations at the final token position ({sae_acts_post.nonzero().numel()} alive)",
    labels={"index": "Latent", "value": "Activation"},
    width=1000,
).update_layout(showlegend=False).show()

# Print the top 3 latents, and inspect their dashboards
for act, ind in zip(*sae_acts_post.topk(3)):
    print(f"Latent {ind} had activation {act:.2f}")
    display_dashboard(latent_idx=ind)

# %% Run with error term added to model
logits_no_saes, cache_no_saes = gpt2.run_with_cache(prompt)

gpt2_sae.use_error_term = False
logits_with_sae_recon, cache_with_sae_recon = gpt2.run_with_cache_with_saes(prompt, saes=[gpt2_sae])

gpt2_sae.use_error_term = True
logits_without_sae_recon, cache_without_sae_recon = gpt2.run_with_cache_with_saes(
    prompt, saes=[gpt2_sae]
)

# Both SAE caches contain the hook values
assert sae_acts_name in cache_with_sae_recon
assert sae_acts_name in cache_without_sae_recon

# But final output will be different, because we don't use SAE reconstructions when use_error_term
t.testing.assert_close(logits_no_saes, logits_without_sae_recon)
logit_diff_from_sae = (logits_no_saes - logits_with_sae_recon).abs().mean()
print(f"Average logit diff from using SAE reconstruction: {logit_diff_from_sae:.4f}")

# %% Load an activations store
gpt2_act_store = ActivationsStore.from_sae(
    model=gpt2,
    sae=gpt2_sae,
    dataset="NeelNanda/pile-10k",
    streaming=True,
    store_batch_size_prompts=16,
    n_sequences_in_buffer=32,
    device=str(device),
)

# Example of how you can use this:
tokens = gpt2_act_store.get_batch_tokens()
assert tokens.shape == (gpt2_act_store.store_batch_size_prompts, gpt2_act_store.context_size)


# %% Exercise 1.2: Activation distribution
def show_activation_histogram(
    model: SAETransformerBridge,
    sae: SAE,
    act_store: ActivationsStore,
    latent_idx: int,
    total_batches: int = 200,
):
    """
    Displays the activation histogram for a particular latent, computed across `total_batches`
    batches from `act_store`.
    """
    batch_size = act_store.store_batch_size_prompts
    context_len = act_store.context_size
    latent_acts = t.zeros((total_batches, batch_size, context_len))

    for i in tqdm(range(total_batches)):
        tokens = act_store.get_batch_tokens()
        _, cache = model.run_with_cache_with_saes(
            tokens,
            saes=[sae],
            stop_at_layer=_get_hook_layer(sae) + 1,
        )
        latent_acts[i] = cache[sae_acts_name][..., latent_idx]

    is_active = latent_acts != 0
    density = t.sum(is_active) / t.numel(is_active)
    positive_acts = latent_acts[is_active]

    fig = px.histogram(
        positive_acts,
        title=f"ACTIVATIONS DENSITY {density:.3%}",
        labels={"value": "Activation"},
        color_discrete_sequence=["darkorange"],
        nbins=50,
    )
    fig.update_layout(showlegend=False)
    fig.show()


show_activation_histogram(gpt2, gpt2_sae, gpt2_act_store, latent_idx=9)


# %% Helper functions for exercise 1.3
def get_k_largest_indices(
    x: Float[Tensor, "batch seq"], k: int, buffer: int = 0
) -> Int[Tensor, "k 2"]:
    """
    The indices of the top k elements in the input tensor, i.e. output[i, :] is the (batch, seqpos)
    value of the i-th largest element in x.

    Won't choose any elements within `buffer` from the start or end of their sequence.
    """
    if buffer > 0:
        x = x[:, buffer:-buffer]
    indices = x.flatten().topk(k=k).indices
    rows = indices // x.size(1)
    cols = indices % x.size(1) + buffer
    return t.stack((rows, cols), dim=1)


x = t.arange(40, device=device, dtype=t.float32).reshape((2, 20))
x[0, 10] += 50  # 2nd highest value
x[0, 11] += 100  # highest value
x[1, 1] += 150  # not inside buffer (it's less than 3 from the start of the sequence)
top_indices = get_k_largest_indices(x, k=2, buffer=3)
assert top_indices.tolist() == [[0, 11], [0, 10]]


def index_with_buffer(
    x: Real[Tensor, "batch seq"], indices: Int[Tensor, "k 2"], buffer: int | None = None
) -> Real[Tensor, " k *buffer_x2_plus1"]:
    """
    Indexes into `x` with `indices` (which should have come from the `get_k_largest_indices`
    function), and takes a +-buffer range around each indexed element. If `indices` are less than
    `buffer` away from the start of a sequence then we just take the first `2*buffer+1` elems (same
    for at the end of a sequence).

    If `buffer` is None, then we don't add any buffer and just return the elements at the given indices.
    """
    rows, cols = indices.unbind(dim=-1)
    if buffer is not None:
        rows = einops.repeat(rows, "k -> k buffer", buffer=buffer * 2 + 1)
        cols[cols < buffer] = buffer
        cols[cols > x.size(1) - buffer - 1] = x.size(1) - buffer - 1
        cols = einops.repeat(cols, "k -> k buffer", buffer=buffer * 2 + 1) + t.arange(
            -buffer, buffer + 1, device=cols.device
        )
    return x[rows, cols]


x_top_values_with_context = index_with_buffer(x, top_indices, buffer=3)
assert x_top_values_with_context[0].tolist() == [
    8,
    9,
    10 + 50,
    11 + 100,
    12,
    13,
    14,
]  # highest value in the middle
assert x_top_values_with_context[1].tolist() == [
    7,
    8,
    9,
    10 + 50,
    11 + 100,
    12,
    13,
]  # 2nd highest value in the middle


def display_top_seqs(data: list[tuple[float, list[str], int]]):
    """
    Given a list of (activation: float, str_toks: list[str], seq_pos: int), displays a table of
    these sequences, with the relevant token highlighted.

    We also turn newlines into "\\n", and remove unknown tokens � (usually weird quotation marks)
    for readability.
    """
    table = Table("Act", "Sequence", title="Max Activating Examples", show_lines=True)
    for act, str_toks, seq_pos in data:
        formatted_seq = (
            "".join(
                [
                    f"[b u green]{str_tok}[/]" if i == seq_pos else str_tok
                    for i, str_tok in enumerate(str_toks)
                ]
            )
            .replace("�", "")
            .replace("\n", "↵")
        )
        table.add_row(f"{act:.3f}", repr(formatted_seq))
    rprint(table)


example_data = [
    (0.5, [" one", " two", " three"], 0),
    (1.5, [" one", " two", " three"], 1),
    (2.5, [" one", " two", " three"], 2),
]
display_top_seqs(example_data)


# %% Exercise 1.3: Max activating examples
def fetch_max_activating_examples(
    model: SAETransformerBridge,
    sae: SAE,
    act_store: ActivationsStore,
    latent_idx: int,
    total_batches: int = 100,
    k: int = 10,
    buffer: int = 10,
) -> list[tuple[float, list[str], int]]:
    """
    Returns the max activating examples across a number of batches from the activations store.
    """
    batch_size = act_store.store_batch_size_prompts
    context_len = act_store.context_size

    tokens = t.zeros((total_batches, batch_size, context_len))
    latent_acts = t.zeros((total_batches, batch_size, context_len))

    for i in tqdm(range(total_batches)):
        batch_tokens = act_store.get_batch_tokens()
        _, cache = model.run_with_cache_with_saes(
            batch_tokens,
            saes=[sae],
            stop_at_layer=_get_hook_layer(sae) + 1,
        )
        tokens[i] = batch_tokens
        latent_acts[i] = cache[sae_acts_name][..., latent_idx]

    tokens = einops.rearrange(tokens, "n bat seq -> (n bat) seq")
    latent_acts = einops.rearrange(latent_acts, "n bat seq -> (n bat) seq")

    top_indices = get_k_largest_indices(latent_acts, k, buffer)
    top_tokens = index_with_buffer(tokens, top_indices, buffer)

    activation = latent_acts[tuple(top_indices.T)].tolist()
    str_toks = [model.to_str_tokens(seq) for seq in top_tokens]

    return list(zip(activation, str_toks, [buffer] * k))


# Fetch & display the results
buffer = 10
data = fetch_max_activating_examples(
    gpt2,
    gpt2_sae,
    gpt2_act_store,
    latent_idx=9,
    buffer=buffer,
    k=5,
)
display_top_seqs(data)

# Test one of the results, to see if it matches the expected output
first_seq_str_tokens = data[0][1]
assert first_seq_str_tokens[buffer] == " new"

# %% Issue: multiple firing tokens in one sentence
data = fetch_max_activating_examples(
    gpt2,
    gpt2_sae,
    gpt2_act_store,
    latent_idx=16873,
    total_batches=200,
)
display_top_seqs(data)


# %% Fix overlap in get_k_largest_indices
def get_k_largest_indices(
    x: Float[Tensor, "batch seq"],
    k: int,
    buffer: int = 0,
    no_overlap: bool = True,
) -> Int[Tensor, "k 2"]:
    """
    Returns the tensor of (batch, seqpos) indices for each of the top k elements in the tensor x.

    Args:
        buffer:     We won't choose any elements within `buffer` from the start or end of their seq
                    (this helps if we want more context around the chosen tokens).
        no_overlap: If True, this ensures that no 2 top-activating tokens are in the same seq and
                    within `buffer` of each other.
    """
    assert buffer * 2 < x.size(1), "Buffer is too large for the sequence length"
    assert not no_overlap or k <= x.size(0), (
        "Not enough sequences to have a different token in each sequence"
    )

    if buffer > 0:
        x = x[:, buffer:-buffer]

    indices = x.flatten().argsort(-1, descending=True)
    rows = indices // x.size(1)
    cols = indices % x.size(1) + buffer

    if no_overlap:
        unique_indices = t.empty((0, 2), device=x.device).long()
        while len(unique_indices) < k:
            unique_indices = t.cat(
                (unique_indices, t.tensor([[rows[0], cols[0]]], device=x.device))
            )
            is_overlapping_mask = (rows == rows[0]) & ((cols - cols[0]).abs() <= buffer)
            rows = rows[~is_overlapping_mask]
            cols = cols[~is_overlapping_mask]
        return unique_indices

    return t.stack((rows, cols), dim=1)[:k]


x = t.arange(40, device=device, dtype=t.float32).reshape((2, 20))
x[0, 10] += 150  # highest value
x[0, 11] += 100  # 2nd highest value, but won't be chosen because of overlap
x[1, 10] += 50  # 3rd highest, will be chosen
top_indices = get_k_largest_indices(x, k=2, buffer=3)
assert top_indices.tolist() == [[0, 10], [1, 10]]

data = fetch_max_activating_examples(
    gpt2,
    gpt2_sae,
    gpt2_act_store,
    latent_idx=16873,
    total_batches=200,
)
display_top_seqs(data)


# %% Exercise 1.4: Top logits
def show_top_logits(
    model: SAETransformerBridge,
    sae: SAE,
    latent_idx: int,
    k: int = 10,
) -> None:
    """
    Displays the top & bottom logits for a particular latent.
    """
    # Latent -> sae.W_dec -> model.W_U -> Logits
    logits = sae.W_dec[latent_idx] @ model.W_U

    top_logits, top_tokens = t.topk(logits, k)
    top_str_tokens = model.to_str_tokens(top_tokens)
    top_str_tokens = map(repr, top_str_tokens)

    bottom_logits, bottom_tokens = t.topk(logits, k, largest=False)
    bottom_str_tokens = model.to_str_tokens(bottom_tokens)
    bottom_str_tokens = map(repr, bottom_str_tokens)

    print(
        tabulate(
            zip(bottom_str_tokens, bottom_logits, top_str_tokens, top_logits),
            headers=["Bottom tokens", "Value", "Top tokens", "Value"],
            tablefmt="simple_outline",
            floatfmt="+.3f",
        )
    )


show_top_logits(gpt2, gpt2_sae, latent_idx=9)
tests.test_show_top_logits(show_top_logits, gpt2, gpt2_sae)

# %% Exercise 1.6: Investigate attention SAEs
attn_saes = {
    layer: SAE.from_pretrained(
        "gpt2-small-hook-z-kk",
        f"blocks.{layer}.hook_z",
        device=str(device),
    )
    for layer in range(gpt2.cfg.n_layers)
}

layer = 9

display_dashboard(
    sae_release="gpt2-small-hook-z-kk",
    sae_id=f"blocks.{layer}.hook_z",
    latent_idx=2,  # or you can try `random.randint(0, attn_saes[layer].cfg.d_sae)`
)


# %% Helper functions for exercise 1.7
@dataclass
class AttnSeqDFA:
    act: float
    str_toks_dest: list[str]
    str_toks_src: list[str]
    dest_pos: int
    src_pos: int


def display_top_seqs_attn(data: list[AttnSeqDFA]):
    """
    Same as previous function, but we now have 2 str_tok lists and 2 sequence positions to
    highlight, the first being for top activations (destination token) and the second for top DFA
    (src token). We've given you a dataclass to help keep track of this.
    """
    table = Table(
        "Top Act",
        "Src token DFA (for top dest token)",
        "Dest token",
        title="Max Activating Examples",
        show_lines=True,
    )
    for seq in data:
        formatted_seqs = [
            repr(
                "".join(
                    [
                        f"[b u {color}]{str_tok}[/]" if i == seq_pos else str_tok
                        for i, str_tok in enumerate(str_toks)
                    ]
                )
                .replace("�", "")
                .replace("\n", "↵")
            )
            for str_toks, seq_pos, color in [
                (seq.str_toks_src, seq.src_pos, "dark_orange"),
                (seq.str_toks_dest, seq.dest_pos, "green"),
            ]
        ]
        table.add_row(f"{seq.act:.3f}", *formatted_seqs)
    rprint(table)


str_toks = [" one", " two", " three", " four"]
example_data = [
    AttnSeqDFA(
        act=0.5,
        str_toks_dest=str_toks[1:],
        str_toks_src=str_toks[:-1],
        dest_pos=0,
        src_pos=0,
    ),
    AttnSeqDFA(
        act=1.5,
        str_toks_dest=str_toks[1:],
        str_toks_src=str_toks[:-1],
        dest_pos=1,
        src_pos=1,
    ),
    AttnSeqDFA(
        act=2.5,
        str_toks_dest=str_toks[1:],
        str_toks_src=str_toks[:-1],
        dest_pos=2,
        src_pos=0,
    ),
]
display_top_seqs_attn(example_data)


# %% Exercise 1.7: Direct feature attribution (DFA)
def fetch_max_activating_examples_attn(
    model: SAETransformerBridge,
    sae: SAE,
    act_store: ActivationsStore,
    latent_idx: int,
    total_batches: int = 250,
    k: int = 10,
    buffer: int = 10,
) -> list[AttnSeqDFA]:
    """
    Returns the max activating examples across a number of batches from the activations store.
    """
    batch_size = act_store.store_batch_size_prompts
    context_size = act_store.context_size

    latent_name = f"blocks.{_get_hook_layer(sae)}.attn.o.hook_in.hook_sae_acts_pre"

    # Tensor for storing tokens and latent activations
    seqs = t.zeros((total_batches, batch_size, context_size), device=device, dtype=t.long)
    latents = t.zeros((total_batches, batch_size, context_size), device=device)

    # Run batches through the model (with the SAE)
    for i in tqdm(range(total_batches)):
        batch_tokens = act_store.get_batch_tokens()
        _, cache = model.run_with_cache_with_saes(
            batch_tokens,
            saes=[sae],
            stop_at_layer=_get_hook_layer(sae) + 1,
        )
        seqs[i] = batch_tokens
        latents[i] = cache[latent_name][..., latent_idx]

    # Get the tokens with the largest activations
    latents = einops.rearrange(latents, "n bat seq -> (n bat) seq")
    top_dest_idx = get_k_largest_indices(latents, k, buffer)

    # Get the sequences with the largest activations
    seqs = einops.rearrange(seqs, "n bat seq -> (n bat) seq")
    top_seqs = seqs[top_dest_idx[:, 0]]

    # Re-run the model on the top sequences
    _, cache = model.run_with_cache_with_saes(
        top_seqs,
        saes=[sae],
        stop_at_layer=_get_hook_layer(sae) + 1,
    )
    assert isinstance(cache, ActivationCache)

    # Shape: batch, seq, n_heads, d_head
    v = cache["v", _get_hook_layer(sae)]

    # Shape: batch, n_heads, seq_q, seq_k
    pattern = cache["pattern", _get_hook_layer(sae)]

    # Shape: batch, n_heads, seq_k
    arange = t.arange(k, device=device, dtype=t.long)
    pattern = pattern[arange, :, top_dest_idx[:, 1]]

    # Get values contributed by each token
    v_weighted = einops.einsum(
        v,
        pattern,
        "batch seq n_heads d_head, batch n_heads seq -> batch seq n_heads d_head",
    )

    # Concatenate the heads
    v_weighted = einops.rearrange(
        v_weighted,
        "batch seq n_heads d_head -> batch seq (n_heads d_head)",
    )

    # Compute contribution of each token towards latent
    latent_axis = sae.W_enc[:, latent_idx]
    dfa = einops.einsum(
        v_weighted,
        latent_axis,
        "batch seq dim, dim -> batch seq",
    )

    # Get token with largest DFA in each sequence
    src_idx = t.argmax(dfa, dim=-1)
    src_idx = t.stack((arange, src_idx), dim=1)

    # Assemble the information to display
    act = latents[tuple(top_dest_idx.T)]
    str_toks_dest = index_with_buffer(seqs, top_dest_idx, buffer)
    str_toks_src = index_with_buffer(top_seqs, src_idx, buffer)

    output: list[AttnSeqDFA] = []
    for i in range(k):
        output.append(
            AttnSeqDFA(
                act=act[i].item(),
                str_toks_dest=model.to_str_tokens(str_toks_dest[i]),
                str_toks_src=model.to_str_tokens(str_toks_src[i]),
                dest_pos=buffer,
                src_pos=min(buffer, src_idx[i, 1].item()),
            )
        )

    return output


# Test your function: compare it to dashboard above
# (max DFA should come from source tokens like " guns", " firearms")
layer = 9
data = fetch_max_activating_examples_attn(gpt2, attn_saes[layer], gpt2_act_store, latent_idx=2)
display_top_seqs_attn(data)

# %% Indirect object identification (IOI)
names = [" John", " Mary"]
name_tokens = [gpt2.to_single_token(name) for name in names]

prompt_template = "When{A} and{B} went to the shops,{S} gave the bag to"
prompts = [
    prompt_template.format(A=names[i], B=names[1 - i], S=names[j])
    for i, j in itertools.product(range(2), range(2))
]
correct_answers = names[::-1] * 2
incorrect_answers = names * 2
correct_toks = gpt2.to_tokens(correct_answers, prepend_bos=False)[:, 0].tolist()
incorrect_toks = gpt2.to_tokens(incorrect_answers, prepend_bos=False)[:, 0].tolist()


def logits_to_ave_logit_diff(
    logits: Float[Tensor, "batch seq d_vocab"],
    correct_toks: list[int] = correct_toks,
    incorrect_toks: list[int] = incorrect_toks,
    reduction: Literal["mean", "sum"] | None = "mean",
    keep_as_tensor: bool = False,
) -> list[float] | float | Float[Tensor, "*batch"]:
    """
    Returns the avg logit diff on a set of prompts, with fixed s2 pos and stuff.
    """
    correct_logits = logits[range(len(logits)), -1, correct_toks]
    incorrect_logits = logits[range(len(logits)), -1, incorrect_toks]
    logit_diff = correct_logits - incorrect_logits
    if reduction is not None:
        logit_diff = logit_diff.mean() if reduction == "mean" else logit_diff.sum()
    return logit_diff if keep_as_tensor else logit_diff.tolist()


# Testing a single prompt (where correct answer is John), verifying model gets it right
test_prompt(prompts[1], names, gpt2)

# Testing logits over all 4 prompts, verifying the model always has a high logit diff
logits = gpt2(prompts, return_type="logits")
logit_diffs = logits_to_ave_logit_diff(logits, reduction=None)
print(
    tabulate(
        zip(prompts, correct_answers, logit_diffs),
        headers=["Prompt", "Answer", "Logit Diff"],
        tablefmt="simple_outline",
        numalign="left",
        floatfmt="+.3f",
    )
)

# %% Exercise 1.8: IOI after substituting activations with SAE
assert isinstance(logit_diffs, list)
baseline_diff = sum(logit_diffs) / len(logit_diffs)

logit_diffs_by_layer: list[float] = []

for layer in range(gpt2.cfg.n_layers):
    with gpt2.saes([attn_saes[layer]]):
        logits = gpt2(prompts, return_type="logits")
        logit_diff = logits_to_ave_logit_diff(logits)
        assert isinstance(logit_diff, float)
        logit_diffs_by_layer.append(logit_diff)

# TODO: SAE in L0 makes GPT-2 unable to perform IOI (logit diff roughly 0),
# but the official solution says otherwise. Why?
print(
    tabulate(
        zip(
            ["Clean"] + [f"SAE in L{i:02d}" for i in range(gpt2.cfg.n_layers)],
            [baseline_diff] + logit_diffs_by_layer,
            [1] + [x / baseline_diff for x in logit_diffs_by_layer],
        ),
        headers=["Ablation", "Logit diff", r"% of clean"],
        tablefmt="simple_outline",
        floatfmt=["", "+.3f", ".1%"],
    )
)

# %% Exercise 1.9: Max latent activation
_, cache = gpt2.run_with_cache_with_saes(
    prompts,
    saes=[attn_saes[9]],
    stop_at_layer=10,
)

latents = cache["blocks.9.attn.o.hook_in.hook_sae_acts_post"]
latents = latents[:, -1]
latents = t.mean(latents, dim=0)
n_alive_latents = t.nonzero(latents).numel()

fig = px.line(
    latents.cpu().numpy(),
    title=f"Activations at the final token position ({n_alive_latents} alive)",
    labels={"index": "Latent", "value": "Activation"},
)
fig.update_layout(showlegend=False)
fig.show()

_, top_latent_idx = t.topk(latents, 3)
top_latent_idx = top_latent_idx.tolist()

for idx in top_latent_idx:
    display_dashboard(
        sae_release="gpt2-small-hook-z-kk",
        sae_id="blocks.9.hook_z",
        latent_idx=idx,
    )

# %% Exercise 1.10: Find name mover heads
latent_axes = attn_saes[9].W_dec[top_latent_idx]

latent_axes = einops.rearrange(
    latent_axes,
    "n_latents (n_heads d_head) -> n_latents n_heads d_head",
    n_heads=gpt2.cfg.n_heads,
)

norms_by_head: Tensor = t.linalg.vector_norm(latent_axes, dim=-1)
proportion_by_head = norms_by_head / t.sum(norms_by_head, dim=-1, keepdim=True)

table = Table("Head", *[f"Latent {idx}" for idx in top_latent_idx])

for idx in range(gpt2.cfg.n_heads):
    table.add_row(f"9.{idx}", *[f"{p:.2%}" for p in proportion_by_head[:, idx].tolist()])

rprint(table)

# %% Exercise 1.11: Latent DLA
_, cache = gpt2.run_with_cache_with_saes(
    prompts,
    saes=[attn_saes[9]],
    stop_at_layer=10,
)

latents = cache["blocks.9.attn.o.hook_in.hook_sae_acts_post"]
latents = latents[:, -1]

# Flatten layer 9's W_O
W_O = einops.rearrange(gpt2.W_O[9], "n_heads d_head d_model -> (n_heads d_head) d_model")

# Calculate how these latents change the correct tokens' logits
# Shape: (d_sae, batch)
correct_logits = attn_saes[9].W_dec @ W_O @ gpt2.W_U[:, correct_toks]

# Then scale by the actual latent activation
correct_logits = correct_logits * latents.T

# Same goes for incorrect logits
incorrect_logits = attn_saes[9].W_dec @ W_O @ gpt2.W_U[:, incorrect_toks]
incorrect_logits = incorrect_logits * latents.T

# Now we can obtain the DLA
dla = correct_logits - incorrect_logits
dla = t.mean(dla, dim=-1)

fig = px.line(
    dla.cpu().numpy(),
    title="Latent DLA (in IO - S direction) at the final token position",
    labels={"index": "Latent", "value": "Activation"},
)
fig.update_layout(showlegend=False)
fig.show()

_, top_dla_idx = t.topk(dla, 3)
top_dla_idx = top_dla_idx.tolist()

for idx in top_dla_idx:
    display_dashboard(
        sae_release="gpt2-small-hook-z-kk",
        sae_id="blocks.9.hook_z",
        latent_idx=idx,
    )

# %% Exercise 1.13: Latent ablation
layer = 3
s2_pos = 10
assert gpt2.to_str_tokens(prompts[0])[s2_pos] == " John"


def ablate_sae_latent(
    sae_acts: Tensor,
    hook: HookPoint,
    latent_idx: int | None = None,
    seq_pos: int | None = None,
) -> Tensor:
    """
    Ablate a particular latent at a particular sequence position. If either argument is None, we
    ablate at all latents / sequence positions respectively.
    """
    sae_acts[:, seq_pos, latent_idx] = 0
    return sae_acts


# Most latents are already zero, and nothing happens when they are ablated
# We check which latents are nonzero and ablate only those
logits, cache = gpt2.run_with_cache_with_saes(
    prompts,
    saes=[attn_saes[layer]],
)

hook_name = f"blocks.{layer}.attn.o.hook_in.hook_sae_acts_post"
latents = cache[hook_name][:, s2_pos]
is_alive = t.any(latents != 0, dim=0)

alive_latent_ids = t.nonzero(is_alive)
n_alive_latents = t.numel(alive_latent_ids)

d_sae = attn_saes[layer].cfg.d_sae
ablation_effects = t.zeros(d_sae, device=device)

baseline_diff = logits_to_ave_logit_diff(logits)
assert isinstance(baseline_diff, float)

for i in alive_latent_ids.tolist():
    hook_function = partial(ablate_sae_latent, latent_idx=i, seq_pos=s2_pos)

    logits: Tensor = gpt2.run_with_hooks_with_saes(
        prompts,
        saes=[attn_saes[layer]],
        fwd_hooks=[(hook_name, hook_function)],
    )

    logit_diff = logits_to_ave_logit_diff(logits)
    assert isinstance(logit_diff, float)

    # Note: We expect the logit difference to drop after ablation
    # So it's baseline_diff - logit_diff, not the other way around
    ablation_effects[i] = baseline_diff - logit_diff

fig = px.line(
    ablation_effects.cpu().numpy(),
    title=f"Causal effects of latent ablation on logit diff ({n_alive_latents} alive)",
    labels={"index": "Latent", "value": "Causal effect on logit diff"},
)
fig.update_layout(showlegend=False)
fig.show()

_, top_latent_ids = t.topk(ablation_effects, 3)
top_latent_ids = top_latent_ids.tolist()

for idx in top_latent_ids:
    display_dashboard(
        sae_release="gpt2-small-hook-z-kk",
        sae_id=f"blocks.{layer}.hook_z",
        latent_idx=idx,
    )
