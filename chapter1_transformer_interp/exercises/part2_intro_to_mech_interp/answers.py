# %% Setup 1
import arena_lib

exercises_dir, section_dir = arena_lib.setup("1.2")

# %% Setup 2
import functools
import math
from collections.abc import Callable

import circuitsvis as cv
import einops
import torch as t
import torch.nn.functional as F
from eindex import eindex
from IPython.display import display
from jaxtyping import Float, Int
from torch import Tensor
from tqdm.auto import tqdm
from transformer_lens import (
    ActivationCache,
    FactoredMatrix,
)
from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.utilities.components_utils import get_act_name
from transformer_lens.utilities.tensors import to_numpy

device = t.device(
    "mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu"
)

from part2_intro_to_mech_interp import tests
from part2_intro_to_mech_interp.shortformer import ShortformerConfig, ShortformerTransformer
from plotly_utils import plot_logit_attribution, plot_loss_difference

from arena_lib.plot import imshow

# Saves computation time, since we don't need it for the contents of this notebook
t.set_grad_enabled(False)

# --- Section 1 ---

# %% Load GPT-2
gpt2_small: TransformerBridge = TransformerBridge.boot_transformers("gpt2")

# %% Exercise 1.1: Inspect
gpt2_small.cfg

# Layers:           12
# Heads:            12
# Context window: 1024

# %% Run the model
model_description_text = """## Loading Models

HookedTransformer comes loaded with >40 open source GPT-style models. You can load any of them in with `HookedTransformer.from_pretrained(MODEL_NAME)`. Each model is loaded into the consistent HookedTransformer architecture, designed to be clean, consistent and interpretability-friendly.

For this demo notebook we'll look at GPT-2 Small, an 80M parameter model. To try the model out, let's find the loss on this paragraph!"""

loss = gpt2_small(model_description_text, return_type="loss")
print("Model loss:", loss)

# %% Exercise 1.2: Calculate accuracy
logits: Tensor = gpt2_small(model_description_text, return_type="logits")
prediction = logits.argmax(dim=-1).squeeze()[:-1]
labels = gpt2_small.to_tokens(model_description_text)[0, 1:]
print(f"Correct tokens: {t.sum(prediction == labels).item()}")

# %% Cache activations
gpt2_text = "Natural language processing tasks, such as question answering, machine translation, reading comprehension, and summarization, are typically approached with supervised learning on task-specific datasets."
gpt2_tokens = gpt2_small.to_tokens(gpt2_text)
gpt2_logits, gpt2_cache = gpt2_small.run_with_cache(gpt2_tokens, remove_batch_dim=True)

print(type(gpt2_logits), type(gpt2_cache))

# %% Exercise 1.3: Verify activations
layer0_pattern_from_cache = gpt2_cache["pattern", 0]

layer0_q = gpt2_cache["q", 0]
layer0_k = gpt2_cache["k", 0]

# Multiply
attn_scores = einops.einsum(
    layer0_q,
    layer0_k,
    "q_pos head dim, k_pos head dim -> head q_pos k_pos",
)

# Scale
attn_scores = attn_scores / math.sqrt(gpt2_small.cfg.d_head)

# Mask
seq_len = layer0_q.size(0)
causal_mask = t.ones((seq_len, seq_len), device=layer0_q.device).triu(diagonal=1).bool()
attn_scores.masked_fill_(causal_mask, float("-inf"))

# Softmax
layer0_pattern_from_q_and_k = F.softmax(attn_scores, dim=-1)

t.testing.assert_close(layer0_pattern_from_cache, layer0_pattern_from_q_and_k)
print("Tests passed!")

# %% See attention patterns
print(type(gpt2_cache))
attention_pattern = gpt2_cache["pattern", 0]
print(attention_pattern.shape)
gpt2_str_tokens = gpt2_small.to_str_tokens(gpt2_text)

print("Layer 0 Head Attention Patterns:")
display(
    cv.attention.attention_patterns(
        tokens=gpt2_str_tokens,
        attention=attention_pattern,
        attention_head_names=[f"L0H{i}" for i in range(12)],
    )
)

# --- Section 2 ---

# %% Define toy transformer
cfg = ShortformerConfig(
    d_model=768,
    d_head=64,
    n_heads=12,
    n_layers=2,
    n_ctx=2048,
    d_vocab=50278,
    tokenizer_name="EleutherAI/gpt-neox-20b",
    seed=398,
    use_attn_result=True,
    device=device,
)

# %% Download the weights
from huggingface_hub import hf_hub_download

REPO_ID = "arena-education/attn_only_2L_half"
FILENAME = "attn_only_2L_half.pth"

weights_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)

# %% Create model and load weights
model = ShortformerTransformer(cfg)
pretrained_weights = t.load(weights_path, map_location=device, weights_only=True)
model.load_state_dict(pretrained_weights)

# %% Exercise 2.1: Visualise and inspect attention patterns
text = "We think that powerful, significantly superhuman machine intelligence is more likely than not to be created this century. If current machine learning techniques were scaled up to this level, we think they would by default produce systems that are deceptive or manipulative, and that no solid plans are known for how to avoid this."

logits, cache = model.run_with_cache(text, remove_batch_dim=True)
str_tokens = model.to_str_tokens(text)

attention_pattern = cache["pattern", 0]
display(
    cv.attention.attention_patterns(
        tokens=str_tokens,
        attention=attention_pattern,
        attention_head_names=[f"L0H{i}" for i in range(12)],
    )
)

attention_pattern = cache["pattern", 1]
display(
    cv.attention.attention_patterns(
        tokens=str_tokens,
        attention=attention_pattern,
        attention_head_names=[f"L1H{i}" for i in range(12)],
    )
)


# %% Exercise 2.2: Head detectors
def current_attn_detector(cache: ActivationCache) -> list[str]:
    """
    Returns a list e.g. ["0.2", "1.4", "1.9"] of "layer.head" which you judge to be current-token heads
    """
    heads: list[str] = []
    for layer_idx in range(cfg.n_layers):
        for head_idx in range(cfg.n_heads):
            if t.diagonal(cache["pattern", layer_idx][head_idx]).mean() >= 0.5:
                heads.append(f"{layer_idx}.{head_idx}")
    return heads


def prev_attn_detector(cache: ActivationCache) -> list[str]:
    """
    Returns a list e.g. ["0.2", "1.4", "1.9"] of "layer.head" which you judge to be prev-token heads
    """
    heads: list[str] = []
    for layer_idx in range(cfg.n_layers):
        for head_idx in range(cfg.n_heads):
            if t.diagonal(cache["pattern", layer_idx][head_idx], offset=-1).mean() >= 0.5:
                heads.append(f"{layer_idx}.{head_idx}")
    return heads


def first_attn_detector(cache: ActivationCache) -> list[str]:
    """
    Returns a list e.g. ["0.2", "1.4", "1.9"] of "layer.head" which you judge to be first-token heads
    """
    heads: list[str] = []
    for layer_idx in range(cfg.n_layers):
        for head_idx in range(cfg.n_heads):
            if t.mean(cache["pattern", layer_idx][head_idx, :, 0]) >= 0.5:
                heads.append(f"{layer_idx}.{head_idx}")
    return heads


print("Heads attending to current token  = ", ", ".join(current_attn_detector(cache)))
print("Heads attending to previous token = ", ", ".join(prev_attn_detector(cache)))
print("Heads attending to first token    = ", ", ".join(first_attn_detector(cache)))


# %% Exercise 2.3: Induction capability check
def generate_repeated_tokens(
    model: TransformerBridge, seq_len: int, batch_size: int = 1
) -> Int[Tensor, "batch_size full_seq_len"]:
    """
    Generates a sequence comprised of a `seq_len` uniformly randomly
    sampled tokens, then the same sequence repeated again.
    Each row should be of the form `[<BOS>, x_1, ..., x_n, x_1, ..., x_n]`
    where `n = seq_len`.

    Outputs are:
        rep_tokens: [batch_size, 1+2*seq_len]
    """
    t.manual_seed(0)  # for reproducibility
    prefix = (t.ones(batch_size, 1) * model.tokenizer.bos_token_id).long()

    random_seq = t.randint(0, model.cfg.d_vocab, (batch_size, seq_len))
    return t.cat((prefix, random_seq, random_seq), dim=-1).to(device)


def run_and_cache_model_repeated_tokens(
    model: TransformerBridge, seq_len: int, batch_size: int = 1
) -> tuple[Tensor, Tensor, ActivationCache]:
    """
    Generates a sequence of repeated random tokens, and runs the model on it, returning (tokens,
    logits, cache). This function should use the `generate_repeated_tokens` function above.

    Outputs are:
        rep_tokens: [batch_size, 1+2*seq_len]
        rep_logits: [batch_size, 1+2*seq_len, d_vocab]
        rep_cache: The cache of the model run on rep_tokens
    """
    rep_tokens = generate_repeated_tokens(model, seq_len, batch_size)
    rep_logits, rep_cache = model.run_with_cache(rep_tokens)
    return rep_tokens, rep_logits, rep_cache


def get_log_probs(
    logits: Float[Tensor, "batch posn d_vocab"], tokens: Int[Tensor, "batch posn"]
) -> Float[Tensor, "batch posn-1"]:
    logprobs = logits.log_softmax(dim=-1)
    # We want to get logprobs[b, s, tokens[b, s+1]], in eindex syntax this looks like:
    correct_logprobs = eindex(logprobs, tokens, "b s [b s+1]")
    return correct_logprobs


tests.test_generate_repeated_tokens(generate_repeated_tokens, model)
tests.test_run_and_cache_model_repeated_tokens(run_and_cache_model_repeated_tokens, model)

seq_len = 50
batch_size = 1
(rep_tokens, rep_logits, rep_cache) = run_and_cache_model_repeated_tokens(
    model, seq_len, batch_size
)
rep_cache.remove_batch_dim()
rep_str = model.to_str_tokens(rep_tokens)
model.reset_hooks()
log_probs = get_log_probs(rep_logits, rep_tokens).squeeze()
print(f"Performance on the first half: {log_probs[:seq_len].mean():.3f}")
print(f"Performance on the second half: {log_probs[seq_len:].mean():.3f}")

plot_loss_difference(log_probs, rep_str, seq_len)

# %% Display attention
attention_pattern = rep_cache["pattern", 0]
display(
    cv.attention.attention_patterns(
        tokens=rep_str,
        attention=attention_pattern,
        attention_head_names=[f"L0H{i}" for i in range(12)],
    )
)

attention_pattern = rep_cache["pattern", 1]
display(
    cv.attention.attention_patterns(
        tokens=rep_str,
        attention=attention_pattern,
        attention_head_names=[f"L1H{i}" for i in range(12)],
    )
)


# %% Exercise 2.4: Induction head detector
def induction_attn_detector(cache: ActivationCache) -> list[str]:
    """
    Returns a list e.g. ["0.2", "1.4", "1.9"] of "layer.head" which you judge to be induction heads

    Remember - the tokens used to generate rep_cache are (bos_token, *rand_tokens, *rand_tokens)
    """
    attention_pattern = cache["pattern", 1]
    n_heads, seq_len, _ = attention_pattern.shape
    offset = -(seq_len // 2 - 1)

    heads: list[str] = []
    for head_idx in range(n_heads):
        if t.diagonal(attention_pattern[head_idx], offset).mean() >= 0.5:
            heads.append(f"1.{head_idx}")

    return heads


print("Induction heads = ", ", ".join(induction_attn_detector(rep_cache)))

# --- Section 3 ---

# %% Exercise 3.1: Induction score from hooks
seq_len = 50
batch_size = 10
rep_tokens_10 = generate_repeated_tokens(model, seq_len, batch_size)

# We make a tensor to store the induction score for each head.
# We put it on the model's device to avoid needing to move things between the GPU and CPU,
# which can be slow.
induction_score_store = t.zeros((model.cfg.n_layers, model.cfg.n_heads), device=model.cfg.device)


def induction_score_hook(
    pattern: Float[Tensor, "batch head_index dest_pos source_pos"], hook: HookPoint
):
    """
    Calculates the induction score, and stores it in the [layer, head] position of the
    `induction_score_store` tensor.
    """
    offset = -(seq_len - 1)
    diagonals = t.diagonal(pattern, offset, dim1=-2, dim2=-1)

    scores = t.mean(diagonals, dim=(0, -1))
    layer_idx = hook.layer()
    induction_score_store[layer_idx] = scores


# We make a boolean filter on activation names, that's true only on attention pattern names
pattern_hook_names_filter = lambda name: name.endswith("pattern")

# Run with hooks (this is where we write to the `induction_score_store` tensor)
model.run_with_hooks(
    rep_tokens_10,
    return_type=None,  # For efficiency, we don't need to calculate the logits
    fwd_hooks=[(pattern_hook_names_filter, induction_score_hook)],
)

# Plot the induction scores for each head in each layer
imshow(
    induction_score_store,
    labels={"x": "Head", "y": "Layer"},
    title="Induction Score by Head",
    text_auto=".2f",
    width=900,
    height=350,
)


# %% Exercise 3.2: Induction heads in GPT-2
def visualize_pattern_hook(
    pattern: Float[Tensor, "batch head_index dest_pos source_pos"],
    hook: HookPoint,
    tokens: Int[Tensor, " seq"],
):
    """Displays the attention patterns at this hook (averaged over the batch), labelled with `tokens`."""
    print("Layer: ", hook.layer())
    display(
        cv.attention.attention_patterns(
            tokens=gpt2_small.to_str_tokens(tokens),
            attention=pattern.mean(0),
        )
    )


rep_tokens_batch = generate_repeated_tokens(gpt2_small, seq_len, batch_size)
induction_score_store = t.zeros(
    (gpt2_small.cfg.n_layers, gpt2_small.cfg.n_heads),
    device=gpt2_small.cfg.device,
)

gpt2_small.run_with_hooks(
    rep_tokens_10,
    return_type=None,  # For efficiency, we don't need to calculate the logits
    fwd_hooks=[(pattern_hook_names_filter, induction_score_hook)],
)

imshow(
    induction_score_store,
    labels={"x": "Head", "y": "Layer"},
    title="Induction Score by Head",
    text_auto=".2f",
    width=640,
    height=640,
)

# %% Visualise induction heads in GPT-2
# Visualize attention patterns for the layers containing induction heads
induction_head_layers = [5, 6, 7]

fwd_hooks = [
    (
        get_act_name("pattern", induction_head_layer),
        lambda pattern, hook: visualize_pattern_hook(pattern, hook, tokens=rep_tokens_batch[0]),
    )
    for induction_head_layer in induction_head_layers
]

gpt2_small.run_with_hooks(
    rep_tokens_batch[:1],
    return_type=None,
    fwd_hooks=fwd_hooks,
)


# %% Exercise 3.3: Logit attribution
def logit_attribution(
    embed: Float[Tensor, "seq d_model"],
    l1_results: Float[Tensor, "seq nheads d_model"],
    l2_results: Float[Tensor, "seq nheads d_model"],
    W_U: Float[Tensor, "d_model d_vocab"],
    tokens: Int[Tensor, " seq"],
) -> Float[Tensor, "seq-1 n_components"]:
    """
    Inputs:
        embed: the embeddings of the tokens (i.e. token + position embeddings)
        l1_results: the outputs of the attention heads at layer 0 (with head as one of the dims)
        l2_results: the outputs of the attention heads at layer 1 (with head as one of the dims)
        W_U: the unembedding matrix
        tokens: the token ids of the sequence

    Returns:
        Tensor of shape (seq_len-1, n_components)
        represents the concatenation (along dim=-1) of logit attributions from:
            the direct path (seq-1,1)
            layer 0 logits (seq-1, n_heads)
            layer 1 logits (seq-1, n_heads)
        so n_components = 1 + 2*n_heads
    """
    # Shape: d_model, seq-1
    W_U_correct_tokens = W_U[:, tokens[1:]]

    direct_attr = einops.einsum(
        embed[:-1],
        W_U_correct_tokens,
        "seq d_model, d_model seq -> seq",
    )

    l1_attr = einops.einsum(
        l1_results[:-1],
        W_U_correct_tokens,
        "seq n_heads d_model, d_model seq -> seq n_heads",
    )

    l2_attr = einops.einsum(
        l2_results[:-1],
        W_U_correct_tokens,
        "seq n_heads d_model, d_model seq -> seq n_heads",
    )

    return t.cat((t.unsqueeze(direct_attr, dim=-1), l1_attr, l2_attr), dim=-1)


text = "We think that powerful, significantly superhuman machine intelligence is more likely than not to be created this century. If current machine learning techniques were scaled up to this level, we think they would by default produce systems that are deceptive or manipulative, and that no solid plans are known for how to avoid this."
logits, cache = model.run_with_cache(text, remove_batch_dim=True)
str_tokens = model.to_str_tokens(text)
tokens = model.to_tokens(text)

with t.inference_mode():
    embed = cache["embed"]
    l1_results = cache["result", 0]
    l2_results = cache["result", 1]
    logit_attr = logit_attribution(embed, l1_results, l2_results, model.W_U, tokens[0])
    # Uses fancy indexing to get a len(tokens[0])-1 length tensor, where the kth entry is the predicted logit for the correct k+1th token
    correct_token_logits = logits[0, t.arange(len(tokens[0]) - 1), tokens[0, 1:]]
    t.testing.assert_close(logit_attr.sum(1), correct_token_logits, atol=1e-3, rtol=0)
    print("Tests passed!")

# %% Visualise logit attribution
embed = cache["embed"]
l1_results = cache["result", 0]
l2_results = cache["result", 1]
logit_attr = logit_attribution(embed, l1_results, l2_results, model.W_U, tokens.squeeze())

plot_logit_attribution(model, logit_attr, tokens, title="Logit attribution (demo prompt)")

# %% Exercise 3.4: Logit attribution for induction heads
embed = rep_cache["embed"]
l1_results = rep_cache["result", 0]
l2_results = rep_cache["result", 1]
logit_attr = logit_attribution(embed, l1_results, l2_results, model.W_U, rep_tokens.squeeze())

plot_logit_attribution(model, logit_attr, rep_tokens, title="Logit attribution (repeated tokens)")


# %% Exercise 3.5: Zero ablation
def head_zero_ablation_hook(
    z: Float[Tensor, "batch seq n_heads d_head"],
    hook: HookPoint,
    head_index_to_ablate: int,
) -> None:

    z[:, :, head_index_to_ablate] = 0


def get_ablation_scores(
    model: TransformerBridge,
    tokens: Int[Tensor, "batch seq"],
    ablation_function: Callable = head_zero_ablation_hook,
) -> Float[Tensor, "n_layers n_heads"]:
    """
    Returns a tensor of shape (n_layers, n_heads) containing the increase in cross entropy loss
    from ablating the output of each head.
    """
    # Initialize an object to store the ablation scores
    ablation_scores = t.zeros((model.cfg.n_layers, model.cfg.n_heads), device=model.cfg.device)

    # Calculating loss without any ablation, to act as a baseline
    model.reset_hooks()
    seq_len = (tokens.shape[1] - 1) // 2
    logits = model(tokens, return_type="logits")
    loss_no_ablation = -get_log_probs(logits, tokens)[:, -(seq_len - 1) :].mean()

    for layer in tqdm(range(model.cfg.n_layers)):
        for head in range(model.cfg.n_heads):
            hook_name = get_act_name("z", layer)
            hook_function = functools.partial(ablation_function, head_index_to_ablate=head)

            logits = model.run_with_hooks(tokens, fwd_hooks=[(hook_name, hook_function)])
            loss = -get_log_probs(logits, tokens)[:, -(seq_len - 1) :].mean()
            ablation_scores[layer, head] = loss - loss_no_ablation

    return ablation_scores


ablation_scores = get_ablation_scores(model, rep_tokens)

# %% Plot ablation scores
imshow(
    ablation_scores,
    labels={"x": "Head", "y": "Layer", "color": "Loss diff"},
    title="Loss Difference After Ablating Heads",
    text_auto=".2f",
    width=900,
    height=350,
)


# %% Exercise 3.6: Mean ablation
def head_mean_ablation_hook(
    z: Float[Tensor, "batch seq n_heads d_head"],
    hook: HookPoint,
    head_index_to_ablate: int,
) -> None:

    mean = t.mean(z[:, :, head_index_to_ablate], dim=0)
    z[:, :, head_index_to_ablate] = mean


tests.test_head_mean_ablation_hook(head_mean_ablation_hook)

rep_tokens_batch = run_and_cache_model_repeated_tokens(model, seq_len=50, batch_size=10)[0]

mean_ablation_scores = get_ablation_scores(
    model,
    rep_tokens_batch,
    ablation_function=head_mean_ablation_hook,
)

imshow(
    mean_ablation_scores,
    labels={"x": "Head", "y": "Layer", "color": "Loss diff"},
    title="Loss Difference After Ablating Heads",
    text_auto=".2f",
    width=900,
    height=350,
)

# --- Section 4 ---

# Based on these interventions, we can guess how the induction circuit works:

# L0h7 is an attention head that pays attention to the previous token and
# writes to the current token Y "my previous token is X".

# L1h4 and L1h10 are induction heads that, upon receiving X, pays attention to
# tokens with "my previous token is X" and writes "output Y".

# Matrix interpretation problems:

# W_{OV}^h takes the residual stream as input and outputs the activations
# to add to the residual stream. It controls what to write to the residual.

# W_E W_{OV}^h W_U maps from tokens to logits. It shows how head h would
# increase the logits when then tokens are fully paid attention to.

# W_{QK}^h maps from the residual stream to an "attention vector" showing
# what residuals it would pay attention the most.

# W_E W_{QK}^h W_E^T similarly shows which tokens would attend to
# which other tokens in head h.

# W_{pos} W_{QK}^h W_{pos}^T shows which token positions would attend to
# which other token positions in head h.

# W_E W_{OV}^{h_1} W_{QK}^{h_2} W_E^T shows what the values written by h_1
# would pay attention to which other tokens in head h_2.

# %% Exercise 4.1: Factored matrix properties

# To calculate the trace of M, take the dot products of the i-th row of A
# and the i-th column of B, then sum them.

# For the eigenvalues of M, calculate that of BA instead.
# The eigenvalues of AB and BA are equal.

# For the SVD of M, first find SVDs of A and B.
# A = U_A S_A V_A^T
# B = U_B S_B V_B^T

# Then M = AB
# = (U_A S_A V_A^T) (U_B S_B V_B^T)
# = U_A (S_A V_A^T U_B S_B) V_B^T

# Denote C = S_A V_A^T U_B S_B and perform SVD on C.
# C = U_C S_C V_C^T

# M = U_A (U_C S_C V_C^T) V_B^T
# = (U_A U_C) S_C (V_C^T V_B^T)
# This is an SVD of M.

# %% Exercise 4.2: OV circuit of L1h4
head_index = 4
layer = 1

W_V = model.W_V[layer, head_index]
W_O = model.W_O[layer, head_index]
OV_circuit = FactoredMatrix(W_V, W_O)
full_OV_circuit = model.W_E @ OV_circuit @ model.W_U

tests.test_full_OV_circuit(full_OV_circuit, model, layer, head_index)

# %% Does it look diagonal?
indices = t.randint(0, model.cfg.d_vocab, (200,))
full_OV_circuit_sample = full_OV_circuit[indices, indices].AB

imshow(
    full_OV_circuit_sample,
    labels={"x": "Logits on output token", "y": "Input token"},
    title="Full OV circuit for copying head",
    width=700,
    height=600,
)


# %% Exercise 4.3: OV circuit accuracy
def top_1_acc(full_OV_circuit: FactoredMatrix, batch_size: int = 1000) -> float:
    """
    Return the fraction of the time that the maximum value is on the circuit diagonal.
    """
    vocab_size = full_OV_circuit.shape[0]
    n_correct = 0

    for start in range(0, vocab_size, batch_size):
        end = min(start + batch_size, vocab_size)
        mat = full_OV_circuit.A[start:end] @ full_OV_circuit.B
        is_correct = t.argmax(mat, dim=-1) == t.arange(start, end).to(device)
        n_correct += t.sum(is_correct).item()

    return n_correct / vocab_size


tests.test_top_1_acc(top_1_acc)

print(f"Fraction of time that the best logit is on diagonal: {top_1_acc(full_OV_circuit):.4f}")

# %% Exercise 4.4: The entire OV circuit (L1h4 + L1h10)
W_V = t.cat((model.W_V[1, 4], model.W_V[1, 10]), dim=-1)
W_O = t.cat((model.W_O[1, 4], model.W_O[1, 10]), dim=0)
OV_circuit = FactoredMatrix(W_V, W_O)
full_OV_circuit = model.W_E @ OV_circuit @ model.W_U

print(f"Fraction of time that the best logit is on diagonal: {top_1_acc(full_OV_circuit):.4f}")

# %% Exercise 4.5: Interpret the QK circuit
layer = 0
head_index = 7

# Compute full QK matrix (for positional embeddings)
W_pos = model.W_pos
W_QK = model.W_Q[layer, head_index] @ model.W_K[layer, head_index].T
pos_by_pos_scores = W_pos @ W_QK @ W_pos.T

# Mask, scale and softmax the scores
mask = t.tril(t.ones_like(pos_by_pos_scores)).bool()
pos_by_pos_pattern = t.where(mask, pos_by_pos_scores / model.cfg.d_head**0.5, -1.0e6).softmax(-1)

# Plot the results
print(f"Avg lower-diagonal value: {pos_by_pos_pattern.diag(-1).mean():.4f}")
imshow(
    to_numpy(pos_by_pos_pattern[:200, :200]),
    labels={"x": "Key", "y": "Query"},
    title="Attention patterns for prev-token QK circuit, first 200 indices",
    width=700,
    height=600,
)

# The full QK matrix has large entries one below the diagonal.
# It means that given token position i, L0h7 would pay the most attention to token i-1.
# This shows that L0h7 is a previous token head.


# %% Exercise 4.6: Relative importance of Q and K matrices
def decompose_qk_input(cache: ActivationCache) -> Float[Tensor, "n_heads+2 posn d_model"]:
    """
    Retrieves all the input tensors to the second attention layer (layer 1), and concatenates them along the
    0th dim.

    The [i, :, :]th element is y_i (from notation above). The sum of these tensors along the 0th
    dim should be the input to the second attention layer (layer 1).
    """
    return t.cat(
        (
            einops.rearrange(cache["embed"], "p d -> 1 p d"),
            einops.rearrange(cache["pos_embed"], "p d -> 1 p d"),
            einops.rearrange(cache["result", 0], "p h d -> h p d"),
        )
    )


def decompose_q(
    decomposed_qk_input: Float[Tensor, "n_heads+2 posn d_model"],
    ind_head_index: int,
    model: TransformerBridge,
) -> Float[Tensor, "n_heads+2 posn d_head"]:
    """
    Computes the tensor of query vectors for each decomposed QK input.

    The [i, :, :]th element is y_i @ W_Q (so the sum along axis 0 is just the q-values).
    """
    W_Q = model.W_Q[1, ind_head_index]
    return decomposed_qk_input @ W_Q


def decompose_k(
    decomposed_qk_input: Float[Tensor, "n_heads+2 posn d_model"],
    ind_head_index: int,
    model: TransformerBridge,
) -> Float[Tensor, "n_heads+2 posn d_head"]:
    """
    Computes the tensor of key vectors for each decomposed QK input.

    The [i, :, :]th element is y_i @ W_K (so the sum along axis 0 is just the k-values)
    """
    W_K = model.W_K[1, ind_head_index]
    return decomposed_qk_input @ W_K


# Recompute rep tokens/logits/cache, if we haven't already
seq_len = 50
batch_size = 1
(rep_tokens, rep_logits, rep_cache) = run_and_cache_model_repeated_tokens(
    model, seq_len, batch_size
)
rep_cache.remove_batch_dim()

ind_head_index = 4

# First we get decomposed q and k input, and check they're what we expect
decomposed_qk_input = decompose_qk_input(rep_cache)
decomposed_q = decompose_q(decomposed_qk_input, ind_head_index, model)
decomposed_k = decompose_k(decomposed_qk_input, ind_head_index, model)

t.testing.assert_close(
    decomposed_qk_input.sum(0),
    rep_cache["resid_pre", 1] + rep_cache["pos_embed"],
    rtol=0.01,
    atol=1e-05,
)

t.testing.assert_close(
    decomposed_q.sum(0),
    rep_cache["q", 1][:, ind_head_index],
    rtol=0.01,
    atol=0.001,
)

t.testing.assert_close(
    decomposed_k.sum(0),
    rep_cache["k", 1][:, ind_head_index],
    rtol=0.01,
    atol=0.01,
)

# Second, we plot our results
component_labels = ["Embed", "PosEmbed"] + [f"0.{h}" for h in range(model.cfg.n_heads)]
for decomposed_input, name in [(decomposed_q, "query"), (decomposed_k, "key")]:
    imshow(
        to_numpy(decomposed_input.pow(2).sum([-1])),
        labels={"x": "Position", "y": "Component"},
        title=f"Squared norms of components of {name}",
        y=component_labels,
        width=800,
        height=400,
    )


# %% Exercise 4.7: Decompose attention scores
def decompose_attn_scores(
    decomposed_q: Float[Tensor, "q_comp q_pos d_head"],
    decomposed_k: Float[Tensor, "k_comp k_pos d_head"],
    model: TransformerBridge,
) -> Float[Tensor, "q_comp k_comp q_pos k_pos"]:
    """
    Output is decomposed_scores with shape [query_component, key_component, query_pos, key_pos]

    The [i, j, 0, 0]th element is y_i[0] @ W_QK @ y_j[0]^T / sqrt(d_head) (so the sum along both first axes are the
    attention scores)
    """
    d_head = decomposed_q.shape[-1]

    return einops.einsum(
        decomposed_q,
        decomposed_k,
        "q_comp q_pos d_head, k_comp k_pos d_head -> q_comp k_comp q_pos k_pos",
    ) / math.sqrt(d_head)


# %% Plot decomposed attention scores
# First plot: attention score contribution from (query_component, key_component) = (Embed, L0H7), you can replace this
# with any other pair and see that the values are generally much smaller, i.e. this pair dominates the attention score
# calculation
decomposed_scores = decompose_attn_scores(decomposed_q, decomposed_k, model)

q_label = "Embed"
k_label = "0.7"
decomposed_scores_from_pair = decomposed_scores[
    component_labels.index(q_label),
    component_labels.index(k_label),
]

imshow(
    to_numpy(t.tril(decomposed_scores_from_pair)),
    title=f"Attention score contributions from query = {q_label}, key = {k_label}<br>(by query & key sequence positions)",
    width=700,
)


# Second plot: std dev over query and key positions, shown by component. This shows us that the other pairs of
# (query_component, key_component) are much less important, without us having to look at each one individually like we
# did in the first plot!
decomposed_stds = einops.reduce(
    decomposed_scores,
    "query_decomp key_decomp query_pos key_pos -> query_decomp key_decomp",
    t.std,
)

imshow(
    to_numpy(decomposed_stds),
    labels={"x": "Key Component", "y": "Query Component"},
    title="Std dev of attn score contributions across sequence positions<br>(by query & key comp)",
    x=component_labels,
    y=component_labels,
    width=700,
)

# %% This is a big plot
decomposed_scores_centered = t.tril(
    decomposed_scores - decomposed_scores.mean(dim=-1, keepdim=True)
)

decomposed_scores_reshaped = einops.rearrange(
    decomposed_scores_centered,
    "q_comp k_comp q_token k_token -> (q_comp q_token) (k_comp k_token)",
)

fig = imshow(
    decomposed_scores_reshaped,
    title="Attention score contributions from all pairs of (key, query) components",
    width=1200,
    height=1200,
    return_fig=True,
)
assert fig is not None

full_seq_len = seq_len * 2 + 1
for i in range(0, full_seq_len * len(component_labels), full_seq_len):
    fig.add_hline(y=i, line_color="black", line_width=1)
    fig.add_vline(x=i, line_color="black", line_width=1)

fig.show(config={"staticPlot": True})


# %% Exercise 4.8: K-composition circuit
def find_K_comp_full_circuit(
    model: TransformerBridge, prev_token_head_index: int, ind_head_index: int
) -> FactoredMatrix:
    """
    Returns a (vocab, vocab)-size FactoredMatrix, with the first dimension being the query side
    (direct from token embeddings) and the second dimension being the key side (going via the
    previous token head).
    """
    W_Q = model.W_Q[1, ind_head_index]
    W_K = model.W_K[1, ind_head_index]
    W_QK = FactoredMatrix(W_Q, W_K.T)

    W_O = model.W_O[0, prev_token_head_index]
    W_V = model.W_V[0, prev_token_head_index]
    W_OV = FactoredMatrix(W_V, W_O)

    W_E = model.W_E
    return W_E @ W_QK @ W_OV.T @ W_E.T


prev_token_head_index = 7
ind_head_index = 4
K_comp_circuit = find_K_comp_full_circuit(model, prev_token_head_index, ind_head_index)

print(f"Token frac where max-activating key = same token: {top_1_acc(K_comp_circuit):.4f}")

# %%
