# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Forward hooks that record which experts each router selects, for the router check and the guard.

Every mixture-of-experts family the engine declares routes through a module whose class name ends in
"Router". All but Llama 4's return a tuple whose first item is the logits (or, for Gemma 4, the
probabilities) and whose third item is the selected expert indices, `[tokens, k]`. That contract was
read from the pinned transformers source for each family:

    Qwen3Moe, Mixtral, GptOss, Glm4MoeLite  (router, index 0 logits, index 2 indices)
    GraniteMoe                              (router, index 0 logits, index 2 indices)
    Lfm2Moe                                 (gate, index 0 logits, index 2 selected experts; ranked with a bias)
    Gemma4                                  (router, index 0 probabilities, index 2 indices)
    Llama4                                  (router, index 0 gated scores, index 1 logits; no indices)

The hook takes the indices from index 2, the router's own choice, rather than re-ranking the logits.
Llama 4 returns no indices, so the hook ranks its logits top k exactly as `Llama4Router.forward` does.
Any other output that is not a tuple of at least three tensors is refused with the reason, because a
capture that silently recorded nothing would report a router with no picks.

No weight is touched. The hooks are removed on exit even when the forward pass raises.
"""

import torch

from . import expertrouter

#: The class-name suffix every supported family's router carries.
ROUTER_CLASS_SUFFIX = "router"

#: The router that returns `(scores, logits)` and leaves the selection to be derived.
UNINDEXED_ROUTER_CLASS = "Llama4Router"


def router_modules(module):
    """The `(name, module)` pairs of every router under `module` (itself included), in module order.

    Returns an empty list for a module with none. Unlike `find_routers`, it does not refuse, because a
    decoder layer without a router is ordinary (every dense layer is one).
    """
    return [
        (name, child)
        for name, child in module.named_modules()
        if type(child).__name__.lower().endswith(ROUTER_CLASS_SUFFIX)
    ]


def find_routers(model):
    """The `(name, module)` pairs of every router in `model`, in module order.

    Refuses a model with none, naming the families the engine declares, so a dense model handed to
    the router check says why it has nothing to report rather than reporting an empty result.
    """
    routers = router_modules(model)
    if not routers:
        raise ValueError(
            "no mixture of experts router was found in this model, so there is no routing to check. The router "
            "check covers Qwen3-MoE, Mixtral, GraniteMoE, LFM2-MoE, GPT-OSS, GLM-4.7-Flash (glm4_moe_lite) and "
            "Gemma 4 with its MoE block; a dense model has no experts to edit per expert."
        )
    return routers


class RouterCapture:
    """A context manager that records the experts every router selects during the forward passes inside it.

    Use it around the forward passes over the refusal prompts:

        with RouterCapture(model) as capture:
            model(input_ids=batch)
        report = capture.report(name)

    `names()` lists the routers that were called. A router that was never called has no entry, and
    `report` refuses it, so an unmeasured layer cannot pass as a layer with no firing.
    """

    def __init__(self, model):
        self._routers = find_routers(model)
        self._handles = []
        self._picks = {}
        self._experts = {}

    def __enter__(self):
        for name, module in self._routers:
            self._handles.append(module.register_forward_hook(self._hook(name)))
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        return False

    def _hook(self, name):
        def record(module, args, output):
            if type(module).__name__ == UNINDEXED_ROUTER_CLASS:
                logits = output[1]
                output = (logits, None, torch.topk(logits, module.top_k, dim=1).indices)
            if not isinstance(output, (tuple, list)) or len(output) < 3:
                raise ValueError(
                    f"the router at {name} returned {type(output).__name__}, not the (logits, weights, indices) "
                    "tuple this check reads. The family is not supported by the router check yet; nothing was "
                    "recorded for it."
                )
            logits, indices = output[0], output[2]
            for label, tensor in (("logits", logits), ("indices", indices)):
                if not torch.is_tensor(tensor):
                    raise ValueError(
                        f"the router at {name} returned a {type(tensor).__name__} for its {label}, "
                        "not a tensor; nothing was recorded for it."
                    )
            if logits.dim() != 2 or indices.dim() != 2 or logits.shape[0] != indices.shape[0]:
                raise ValueError(
                    f"the router at {name} returned logits {tuple(logits.shape)} and indices {tuple(indices.shape)}, "
                    "not a [tokens, experts] pair with matching tokens; nothing was recorded for it."
                )
            experts = int(logits.shape[1])
            known = self._experts.setdefault(name, experts)
            if known != experts:
                raise ValueError(
                    f"the router at {name} changed its expert count from {known} to {experts} "
                    "between forward passes, so the picks cannot be added together."
                )
            self._picks.setdefault(name, []).append(indices.detach().to("cpu", torch.int64))

        return record

    def names(self):
        """The router names that were called inside the block, in module order."""
        return [name for name, _ in self._routers if name in self._picks]

    def layer_picks(self, layers):
        """The picks of each layer that holds a router, as plain records keyed by layer index.

        This is what a directions file carries, so that an edit made without the model can still be judged.
        """
        names = {id(module): name for name, module in self._routers}
        picks = {}
        for index, layer in enumerate(layers):
            routers = router_modules(layer)
            if not routers:
                continue
            report = self.report(names[id(routers[0][1])])
            picks[str(index)] = {"experts": report.experts, "k": report.k, "tokens": report.tokens,
                                 "counts": list(report.counts)}
        return picks

    def report(self, name):
        """The `FiringReport` for one router over every forward pass captured for it."""
        if name not in self._picks:
            raise ValueError(f"the router at {name} was not called inside the capture, so it has no picks to report")
        indices = torch.cat(self._picks[name], dim=0)
        return expertrouter.report_from_indices(indices, self._experts[name])
