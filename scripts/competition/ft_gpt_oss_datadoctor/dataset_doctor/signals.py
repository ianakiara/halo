"""Word tokenizer used by preference slice tagging."""

import re
import unicodedata


def tokens(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())
