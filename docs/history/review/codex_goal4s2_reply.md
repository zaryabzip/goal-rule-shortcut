No genuine crash or wrong-number errors found in the port or the `model2` analysis path.

- Span, third-tool-output region, and class logic agree with the [official Qwen2.5 template](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/tokenizer_config.json), including tool formatting and absence of a think block.
- Dimensions are dynamic throughout, accommodating [28 layers, hidden size 3584, and 18944 neurons](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json). Holm correction uses `NL`; “over 36” remains only a stale printed label.
- Checked all 300 message structures and verified packed source, messages, and 50 selected keys match.

No files changed. Exact Qwen2.5 tokenizer replay and model execution were unavailable locally, so this is not runtime validation.