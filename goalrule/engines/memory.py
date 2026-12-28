"""Room on the card without changing a number: what a run of text never uses is dropped, and on a small card the table of the words lies in the memory of
the machine. The states and the chances stay the same, bit for bit. Also here: is the table for the output the one of the file?"""

import json
import re

GB = 2**30
SMALL = 30 * GB  # a card below this is small (L4, 24 GB)
PICTURES = re.compile(r"(^|\.)(vision_tower|vision_model|visual|multi_modal_projector|audio_tower|embed_vision|embed_audio)(\.|$)")


def auto_class(name, revision=None, trust_remote_code=False):
    """the class of transformers under which a model that writes text is found. Some models for text and pictures stand only in the second list"""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    c = AutoConfig.from_pretrained(name, revision=revision, trust_remote_code=trust_remote_code)
    both = type(c) not in AutoModelForCausalLM._model_mapping and type(c) in AutoModelForImageTextToText._model_mapping
    return AutoModelForImageTextToText if both else AutoModelForCausalLM


def small(total):
    return total < SMALL


def size(m):
    return sum(p.numel() * p.element_size() for p in m.parameters())


def only_text(model):
    """takes the parts for pictures and sound out of a model -> their bytes"""
    gone = 0
    for name, m in list(model.named_modules()):
        up, _, last = name.rpartition(".")
        if PICTURES.search(name) and not PICTURES.search(up):
            gone += size(m)
            setattr(model.get_submodule(up), last, None)
    return gone


def tables(model):
    """-> [the table of the words], if the output has one of its own; else nothing, because the output uses it"""
    words, head = model.get_input_embeddings(), model.get_output_embeddings()
    own = head is not None and head.weight is not words.weight and head.weight.data_ptr() != words.weight.data_ptr()
    return [words] * own


def table_aside(model, dev):
    """these tables go to the memory of the machine; a step looks up a few rows there -> their bytes"""
    gone = 0
    for table in tables(model):
        if hasattr(table, "_hf_hook"):
            from accelerate.hooks import remove_hook_from_module

            remove_hook_from_module(table)
        table.to("cpu")
        table.register_forward_pre_hook(lambda m, a: (a[0].to("cpu"), *a[1:]))
        table.register_forward_hook(lambda m, a, o: o.to(dev))
        gone += size(table)
    return gone


def names_in_file(name, revision=None):
    """-> {name of a tensor: its file} of a model, or None if they are not told"""
    from transformers.utils import cached_file

    more = dict(_raise_exceptions_for_missing_entries=False, _raise_exceptions_for_gated_repo=False, _raise_exceptions_for_connection_errors=False)
    if f := cached_file(name, "model.safetensors.index.json", revision=revision, **more):
        with open(f, encoding="utf-8") as g:
            return {k: cached_file(name, x, revision=revision, **more) if k.endswith("lm_head.weight") else x for k, x in json.load(g)["weight_map"].items()}
    if f := cached_file(name, "model.safetensors", revision=revision, **more):
        from safetensors import safe_open

        with safe_open(f, "np") as s:
            return dict.fromkeys(s.keys(), f)
    return None


def wrong_head(model, names):
    """a model's file has a table of its own for the output, or it has none. If the loaded model does not agree, its words would come from another table
    -> "" or what is wrong"""
    if names is None:
        return ""
    own = next((n for n in names if re.search(r"(^|\.)lm_head\.weight$", n)), None)
    head, table = model.get_output_embeddings(), model.get_input_embeddings()
    if head is None:
        return ""
    shared = head.weight is table.weight or head.weight.data_ptr() == table.weight.data_ptr()
    if own and names[own]:
        from safetensors import safe_open

        with safe_open(names[own], "pt") as s:
            rows = s.get_slice(own)[:64]
        w = head.weight
        if w.dim() != 2 or not w.is_floating_point() or rows.shape[1] != w.shape[1]:  # packed by a quantization
            return ""
        return "" if bool((rows.to(w.device, w.dtype) == w[: len(rows)]).all()) else "the table for the output is not the one of its file"
    if own and shared:
        return "its file has a table of its own for the output, but the loaded model uses the table of the input"
    if not own and not shared:
        return "its file has no table for the output, and the loaded model does not use the one of the input, so it would write at random"
    return ""

