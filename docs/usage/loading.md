---
title: Loading a model
one_liner: "`StandardizedTransformer(repo_id, ...)` picks the family from the config's `model_type`, renames the tree to the standard vocabulary, and takes every `TransformersModel` argument."
tags: [usage, loading, families, rename, envoys, tokenizer]
related: [docs/usage/vocabulary.md, docs/usage/availability.md, docs/usage/root-values.md, docs/usage/residual-stream.md]
sources: [nnterp/standardized.py, nnterp/families/__init__.py, nnterp/families/default.py, nnterp/components/standard.py]
---

# Loading a model

## What this is for

`StandardizedTransformer` is an nnsight `TransformersModel` whose envoy tree also answers
to one set of names (`model.layers[i].self_attn`, `model.norm`, ...) and carries the
standard values (`layer_output`, `attention_output`, `logits`, ...). Loading one is the
same call as loading a `TransformersModel`, plus four keyword arguments of its own:
`family=`, `rename=`, `envoys=` and `tokenizer_kwargs=`. This page is what happens at load and which
arguments matter for what you can read afterwards.

## Canonical pattern

```python
import torch
from nnterp import StandardizedTransformer

model = StandardizedTransformer(
    "openai-community/gpt2",
    dispatch=True,                  # load the weights now rather than at the first trace
    attn_implementation="eager",    # needed for the attention interior (pattern, scores, q/k/v)
    dtype=torch.bfloat16,
    device_map="auto",
)

print(model.family)                 # <module 'nnterp.families.gpt2' ...>
print(model.num_layers, model.hidden_size, model.num_heads)

with model.trace("The Eiffel Tower is in"):
    pattern = model.layers[3].self_attn.attention_probabilities.save()
    resid = model.layers[3].layer_output.save()
    logits = model.logits.save()
```

Every argument other than `family`, `rename`, `envoys` and `tokenizer_kwargs` goes straight to
`TransformersModel`: `dispatch`, `dtype`, `device_map`, `attn_implementation`, `revision`,
`trust_remote_code`, `task` and the rest; the config read that picks the family gets the hub
ones among them (`cache_dir`, `revision`, `token`, `local_files_only`, ...), so a checkpoint
that lives only in a `cache_dir`, or needs a `token`, resolves where the build will look for it.
`task` defaults to `"text-generation"`;
`task="image-text-to-text"` loads a vision-language checkpoint as its wrapper with its
processor, which is what gives it `model.vision` ([vision.md](vision.md)).

Without `dtype` the weights load in the checkpoint's own dtype (its config's
`torch_dtype`), on CPU too: `facebook/opt-125m` loads in float16, `Qwen/Qwen2.5-0.5B`
in bfloat16, `openai-community/gpt2` in float32. Pass `dtype=torch.float32` when CPU
work needs full precision.

## How the family is chosen

The constructor reads the checkpoint's config before any model is built, with
`AutoConfig.from_pretrained(repo_id, ...)` and the load's arguments that say where the
checkpoint is and how to fetch it (`revision`, `cache_dir`, `token`, `local_files_only`,
`subfolder`, `trust_remote_code`, ...), so the config is read from where the model will be. A `config=` argument (a config
object or a path to one) is read in place of the checkpoint's and is also the config the
model is built from. The config's `model_type` is the
family: `nnterp.families.<model_type>` is imported on first use (`gpt2.py` for `gpt2`,
`gemma3_text.py` for `gemma3_text`), and that module's `RENAME` and `ENVOYS` become
nnsight's `rename=` and `envoys=`. A multimodal config nests the language model's config
as `text_config`, and that `model_type` is the one looked up under either task: the family
is the text model's (`gemma3_text` for a Gemma 3 wrapper, `llama` for Llava 1.5), and it
carries the wrapper's spellings and the vision tower's names beside the text model's. A
wrapper with a family module of its own resolves to that one whatever its text config says
(`kimi_k25.py`, Kimi K2's family under the wrapper's name, since transformers labels its
text config `deepseek_v3`); `nnterp.families.resolve(config)` is the rule.

`model.family` is the module the checkpoint resolved to; `nnterp.families.known()` lists
the shipped ones (99, counting `kimi_k25`) without loading anything. To know before a load
whether a checkpoint gets a family of its own, ask `nnterp.families.resolve(config)`: it
returns the family the load would use, from the config alone, and `nnterp.families.default`
where the load would fall back to the best-effort default
([below](#an-architecture-with-no-family)); a sweep over unfamiliar checkpoints can skip or
flag the uncovered ones before loading any weights. `nnterp.families.covers(model_type)`
answers for one type: `True` for a shipped or registered family, so `False` on a wrapper's
own type whose text model has a family.

## An architecture with no family

A `model_type` with no family module and nothing registered loads with
`nnterp.families.default`, a best-effort family, and a warning:

```
UserWarning: nnterp has no family for model_type 'nanochat'; the default family standardizes it as a
best-effort guess. Check model.support() for what it found, and add nnterp/families/nanochat.py (or
nnterp.families.register(family, 'nanochat')) for a standardization you can rely on.
```

The default serves what a name guess makes safe. It knows the spellings the shipped families
use (`transformer.h`, `gpt_neox.layers`, `model.decoder.final_layer_norm`, `attn`,
`self_attention`, `feed_forward`, ...) and maps them onto Llama's names, and it checks its
guess at load: the root needs `embed_tokens`, `layers`, `norm` and `lm_head`, block 0 must take
and the blocks return a `[batch, seq, hidden_size]` stream, and the logits must start `[batch, seq]`,
on a shape-only scan (fake tensors; nothing loads). When the names fail it raises
`UnsupportedFamily`, with a `rename=` read off the module tree when it can find one:

```
UnsupportedFamily: the default family cannot standardize GPTNeoXJapaneseForCausalLM: found no embed_tokens,
layers, norm under any name it knows. Name the native modules with rename={'<native path>': '<standard
name>'} at load; going by the module tree, perhaps rename={'gpt_neox_japanese.embed_in': 'embed_tokens',
'gpt_neox_japanese.layers': 'layers', 'gpt_neox_japanese.final_layer_norm': 'norm'}, or add a family
module named after the model_type (docs/extending/adding-a-family.md).
```

(GPT-NeoX-Japanese has a family; this is the default forced onto it.) Passing that `rename=`
completes the default's names, and the load goes through. A scan that cannot run on fake
tensors is refused too, naming the error: grouped expert matmuls (`experts_implementation=
"batched_mm"` at load lets the scan run), data-dependent shapes, CUDA-only kernels.

What loads serves:

- `layer_output` (the block's output, or a tuple's first element, as the scan finds), the
  module boundaries its aliases reach (`attention_norm_output` and `mlp_input`, each unavailable
  where the guess found no such module; `attention_premix`, and `mlp_activation` and `mlp_neurons`
  on an MLP that is not a mixture), the root values (`logits`,
  `token_embeddings`, `final_norm_output`, `lm_head_output`, `input_ids`, `attention_mask`,
  `input_size`, `next_token_probs`) and the sizes; `skip_layers` and `steer`, which work on the stream.
  `final_norm_output` is unavailable where the forward does not call `norm` exactly once (NanoChat
  norms the embeddings with it too, so `norm.output` is that first call's).
- The attention interior (`attention_queries/keys/values/scores/probabilities/head_outputs`),
  read on transformers' shared attention interface as on any family, wherever the module
  calls it, and with `attn_implementation="eager"`, and `self_attn.interface`, which calls
  that function again ([attention-interior](attention-interior.md#calling-the-attention-function-again-interface)).
  A module that makes no `attention_interface` call (GPT-J, Falcon) reports them and
  `interface` unavailable ("The attention does its own arithmetic rather than transformers'
  shared attention interface"); a model whose eager
  attention forward is its own, with no `nn.functional.softmax` (GPT-OSS's sink, Granite's
  sliding window), raises `SourceNotAvailable` naming the missing op when the scores are read.

It does not serve `attention_output` and `mlp_output` ("the default family cannot tell what
this sublayer adds to the stream"), nor `layer_mid` ("the default family cannot tell whether the
block has a stream between its sublayers"), nor `mlp_norm_output` ("the default family cannot tell
whether post_attention_layernorm feeds the MLP": a sandwich or post-norm block norms the
attention's output under that name; `mlp_input` is what the MLP reads), nor the interior of a
mixture of experts (an MLP with `experts`, a `router` or a `gate`), nor `project_on_vocab` and `get_topk_closest_tokens` ("the
default family cannot tell what follows lm_head"), nor `attention_queries_prerope`,
`attention_keys_prerope` and `self_attn.rotate` ("the default family cannot tell where this
attention applies its rotary embedding, if it has one, or with what"): a post-norm (Gemma-2),
a residual taken inside the sublayer (BLOOM), a scale (Granite), a softcap past the head or the
call a block rotates its queries and keys with is code a name does not show. A block's
`self_attn.*` or `mlp.*` is unavailable when it has no module under a name the default knows.
The contributions, the logit lens, the values before the rotary, the mixture values and the
recurrent mixers (`linear_attn`) need a family module ([adding-a-family](../extending/adding-a-family.md)).

`family=` skips all of this for one load: `StandardizedTransformer(repo_id,
family=my_family)` uses `my_family` (a module, or a `types.SimpleNamespace` with `RENAME`
and `ENVOYS`) without reading the config or touching the registry, and `model.family` is
`my_family`. The load runs the default's check only when the family *is*
`nnterp.families.default`: a copy of it (`types.SimpleNamespace(**vars(default))`) skips
the check, so call `default.check(model)` after the load yourself, or register the default
itself under the model type (`families.register(default, "<model_type>")`) and load without
`family=`. On a vision-language wrapper the passed family carries the wrapper's and the
vision tower's names, as the text family it stands in for does
([registering](../extending/registering.md#passing-a-family-at-load)).
`StandardizedVLLM(repo_id, family=my_family)` takes one the same way, a family written
against vLLM's module classes in place of `lookup(model_type, engine="vllm")`
([vllm](vllm.md#adding-a-vllm-family)).

## Passing an already-loaded module

`repo_id` can be a `torch.nn.Module` instead of a string. Its own `config` is read for the
family and the module is wrapped as is, so a model you built or edited yourself gets the
same tree:

```python
from transformers import AutoModelForCausalLM

raw = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", attn_implementation="eager")
model = StandardizedTransformer(raw)
model.family.__name__            # 'nnterp.families.gpt2'

with model.trace("Hello world"):
    x = model.layers[0].layer_output.save()
```

## `device` and `device_map`

`device="cpu"` (or `"cuda:0"`) puts the whole model on that device. `device_map` is passed on
to transformers, but the transformers pipeline nnsight loads through then moves a model that
sits on one device to its own, the first GPU when there is one: a model loaded with
`device_map="cpu"` (or `{"": "cpu"}`) on a machine with a GPU lands on `cuda:0`. A map that
puts the model on more than one device (`"auto"` over several GPUs or past one GPU's memory, a
dict naming several) is kept. Use `device=` to choose one device, and `device_map` to spread a model over
several:

```python
model = StandardizedTransformer("openai-community/gpt2", dispatch=True, device="cpu")
next(model._module.parameters()).device          # device(type='cpu')
```

## `dispatch` and `attn_implementation`

Without `dispatch=True` the model is built on the meta device and the weights load at the
first trace, as with any `TransformersModel`; `model.support()` and the sizes work either
way, since they read the config.

`attn_implementation` is transformers' argument and it keeps transformers' default
(`sdpa` where available). The attention interior (`attention_probabilities`,
`attention_scores`, `attention_queries`, `attention_keys`, `attention_values`,
`attention_head_outputs`) is read on and inside the eager attention forward, so under any other
implementation those values are unavailable and `support()` says so:

```
"read inside the eager attention forward, but this model runs 'sdpa'; load with attn_implementation='eager'"
```

The boundary values (`layer_output`, `attention_output`, `mlp_output`, the root's `logits`,
`token_embeddings`, `next_token_probs`, `input_ids`) do not depend on it. Pass
`attn_implementation="eager"` whenever the interior is on the menu; see
[availability](availability.md).

## Your own `rename=` and `envoys=`

Both merge over the family's, and a key you give wins:

```python
model = StandardizedTransformer(
    "openai-community/gpt2",
    dispatch=True,
    rename={"transformer.wpe": "embed_positions", "mlp": "ffn"},
)
model.embed_positions is model.transformer.wpe     # True: a dotted key mounts on the root
model.layers[0].ffn is model.layers[0].mlp         # True: a single-component key binds in every block
model.layers[0].self_attn is model.transformer.h[0].attn   # the family's aliases are still there
```

The key forms are nnsight's (nnsight docs/usage/rename-modules.md): a dotted key binds
where it resolves from, the root; a single-component key binds on every envoy that has a
child of that name; a key that resolves nowhere is skipped.

`envoys=` maps a module *type* or a dotted path to an `Envoy` subclass. nnsight
tries the type keys first, over the module's MRO, then the path keys, so:

```python
from transformers.models.gpt2.modeling_gpt2 import GPT2MLP
from nnterp.families import gpt2

class MyMlp(gpt2.Mlp):
    ...

# replaces the family's Mlp on every GPT2MLP: key on the same type
model = StandardizedTransformer("openai-community/gpt2", dispatch=True, envoys={GPT2MLP: MyMlp})
type(model.layers[0].mlp) is MyMlp                 # True
```

A path key reaches only a module no type key in the merged map matches. The family keys
its block, attention and MLP by type, so `envoys={"transformer.h.0.mlp": MyMlp}` leaves
the family's `Mlp` in place there, while `envoys={"ln_f": MyNorm}` wraps the final norm,
which no family keys. A path key matches the native path (`transformer.h.0.mlp`) or any
alias spelling of it, composed through the ancestors' aliases: `"self_attn"` reaches GPT-2's
`attn`, `"layers.0.mlp"` its `transformer.h.0.mlp`, and `"layers.*"` (a `*` is any one
component) every block.
When the load shards across GPUs (`distributed_config=`), nnsight's tensor-parallel envoys
are the base of the merge, so a family's or your own map never drops them.

## Across GPUs: `distributed_config=`

A load with `distributed_config=DistributedConfig(tp_size=N)`, launched with
`torchrun --nproc_per_node=N script.py` (one process per GPU, each running the whole script),
splits the model tensor-parallel. The sharding is nnsight's, and so is the transformers version
it needs (nnsight docs/models/tensor-parallel.md). The standard values read whole, the same on every rank. nnsight reassembles a split module's own input and output; where a rank
holds only its share of the heads or neurons, in the attention interior (`attention_queries`
through `attention_head_outputs`) and at `mlp_activation`, nnterp gathers the value along that
axis. An edit to one, in place or by assignment, goes back to each rank as its piece of the
whole:

```python
from transformers.distributed import DistributedConfig

model = StandardizedTransformer(
    "meta-llama/Llama-3.2-1B", attn_implementation="eager",
    distributed_config=DistributedConfig(tp_size=2),
)
attn = model.layers[1].self_attn
with model.trace("The Eiffel Tower is in the city of"):
    attn.attention_head_outputs[:, :, 20] = 0     # head 20, whichever rank holds it
    logits = model.logits.save()                   # the same on every rank
```

Every rank runs the block, and a read of one of these values is a collective, so read them
unconditionally, never under a branch on the rank. Each read costs a gather, and a copy the
size of the whole value when gradients are on.

`expert_outputs` is unavailable when the experts are split. Under tensor parallelism
each rank holds only a partial sum of each expert's output before the all-reduce.
Under expert parallelism the slots are dispatched to different ranks. Read
`routed_output` for the complete routed sum.

## The tokenizer

`tokenizer_kwargs=` sets attributes on the loaded tokenizer, for the two a batch of
prompts usually needs:

```python
model = StandardizedTransformer(
    "meta-llama/Llama-3.1-8B",
    tokenizer_kwargs={"padding_side": "left", "pad_token": "<|end_of_text|>"},
)
model.tokenizer.padding_side       # 'left'
```

`model.add_prefix_false_tokenizer` is the checkpoint's tokenizer loaded with
`add_prefix_space=False`, once, on first use, so `"word"` and `" word"` tokenize to
different first tokens. `nnterp.prompt_utils.get_first_tokens` uses it.

## What the repr shows

Standard names print beside the native name as `alias/native`, and every standard value
prints with its layout (the alias name and its axes, when the value has one) and its description, so `print(model.layers[i])` is the reference for what a block
of this family has:

```
GPT2Block(
  (input_layernorm/ln_1): LayerNorm((768,), eps=1e-05, elementwise_affine=True, bias=True)
  (self_attn/attn): GPT2Attention(
    (c_attn): Conv1D()
    (o_proj/c_proj): Conv1D()
    (attn_dropout): Dropout(p=0.1, inplace=False)
    (resid_dropout): Dropout(p=0.1, inplace=False)
    (attention_queries_prerope) -> Queries [batch num_heads seq qk_head_dim]: The queries entering the rotary embedding
    (attention_keys_prerope) -> Keys [batch num_kv_heads seq qk_head_dim]: The keys entering the rotary embedding
    (attention_queries) -> Queries [batch num_heads seq qk_head_dim]: The queries entering attention
    (attention_keys) -> Keys [batch num_kv_heads seq qk_head_dim]: The keys entering attention
    (attention_values) -> Values [batch num_kv_heads seq head_dim]: The values entering attention
    (attention_scores) -> Pattern [batch num_heads query key]: The attention scores entering the softmax, masked
    (attention_premix) -> HeadOutputs [batch seq num_heads head_dim]: Every head's output side by side, as the output projection takes it
    (attention_output) -> Residual [batch seq hidden_size]: What the attention adds to the residual stream
    (attention_probabilities) -> Pattern [batch num_heads query key]: The attention pattern the values are mixed with
    (attention_head_outputs) -> HeadOutputs [batch seq num_heads head_dim]: The per-head outputs before the output projection
    (interface): The attention function this call ran, as f(queries, keys, values) -> (head outputs, pattern), with the rest of the call's arguments
  )
  (post_attention_layernorm/ln_2): LayerNorm((768,), eps=1e-05, elementwise_affine=True, bias=True)
  (mlp): GPT2MLP(
    (c_fc): Conv1D()
    (down_proj/c_proj): Conv1D()
    (act_fn/act): NewGELUActivation()
    (dropout): Dropout(p=0.1, inplace=False)
    (mlp_activation) -> Neurons [batch seq intermediate_size]: The activation function's output
    (mlp_neurons) -> Neurons [batch seq intermediate_size]: What the down projection receives: act(gate)·up on a gated MLP, the activation itself otherwise
    (mlp_output) -> Residual [batch seq hidden_size]: What the MLP adds to the residual stream
  )
  (layer_input) -> Residual [batch seq hidden_size]: The residual stream entering the block
  (attention_norm_output) -> Residual [batch seq hidden_size]: The normed stream entering the attention
  (layer_mid) -> Residual [batch seq hidden_size]: The residual stream after the attention add
  (mlp_norm_output) -> Residual [batch seq hidden_size]: The normed stream entering the MLP
  (mlp_input) -> Residual [batch seq hidden_size]: What the MLP is called with
  (layer_output) -> Residual [batch seq hidden_size]: The residual stream leaving the block, a tensor even when the block returns a tuple
)
```

The root's own values (`logits`, `token_embeddings`, `final_norm_output`, `lm_head_output`,
`next_token_probs`, `input_ids`, `attention_mask`, `input_size`) print the same way at the end of `print(model)`; see
[root-values](root-values.md). A value is listed whether or not this checkpoint has it;
`support()` is what says.

## Gotchas

- **`attn_implementation` is not defaulted to eager.** A model loaded without it runs
  transformers' default, and the attention interior is unavailable; the boundary values
  still work.
- **Your `envoys=` key must be the type to displace a family envoy.** Type keys are tried
  before path keys, and the family keys its modules by type.
- **`envoys=` paths match the alias spellings too.** `"self_attn"` reaches GPT-2's `attn` and
  `"layers.0.mlp"` its `transformer.h.0.mlp`, and either is shadowed by the family's type key.
- **A `rename=` alias that would shadow an existing name raises at construction** (an
  `Envoy` attribute, a sibling module, a name on the wrapped model). That is nnsight's rule;
  see nnsight docs/usage/rename-modules.md.
- **The config is read twice** (once for the family, once by the load); with
  `HF_HUB_OFFLINE=1` both reads hit the cache.
- **`device_map="cpu"` does not keep a model off the GPU**; `device="cpu"` does.

## Related

- [vocabulary](vocabulary.md): the standard names and how they map per family.
- [availability](availability.md): `support()` and what a checkpoint lacks.
- [root-values](root-values.md): `logits`, `token_embeddings`, sizes.
- [residual-stream](residual-stream.md): the three contribution values.
- nnsight docs/usage/rename-modules.md: the `rename=` key forms.
