"""One chat format for stock Halo SFT and constrained one-token Qwen3 predictions."""

TOPICS = ("account", "billing", "delivery", "refund", "technical")
ASSISTANT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _names(labels):
    names = tuple(labels)
    if len(names) != len(TOPICS) or set(names) != set(TOPICS):
        raise ValueError("Expected the five distinct support topics.")
    return names


def messages(text, labels, target=None):
    names = _names(labels)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a nonempty support request.")
    if any(s in text for s in ("<|", "<think>", "</think>")):
        raise ValueError("The request contains reserved chat markers.")
    system = (
        "Classify the customer's main support request. "
        "Reply with exactly one lowercase topic word from this list: "
        + ", ".join(names) + ". Do not add an explanation or punctuation."
    )
    chat = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    if target is not None:
        if target not in names:
            raise ValueError("The assistant target must be one of the supplied topic words.")
        chat.append({"role": "assistant", "content": target})
    return chat


def prefix(tokenizer, text, labels):
    """Use Qwen3's empty thinking block, including its trailing blank line, as prompt."""
    ids = tokenizer.apply_chat_template(
        messages(text, labels),
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=False,
    )
    return list(ids)


def targets(tokenizer, labels):
    """Return the logits indices in the caller's label order. Reject ambiguous tokenizers."""
    encoded = [tokenizer.encode(s, add_special_tokens=False) for s in _names(labels)]
    if any(len(ids) != 1 for ids in encoded):
        raise ValueError("Each support topic must be one literal tokenizer token.")
    tokens = [ids[0] for ids in encoded]
    if len(set(tokens)) != len(tokens):
        raise ValueError("Topic tokens must be distinct.")
    return tokens
