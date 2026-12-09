import re


def text_windows(text, reference):
    """Keep original offsets across overlapping windows; reference mode uses whole fields."""
    if reference or len(text) <= 2300:
        yield 0, text
        return
    start = 0
    while start < len(text):
        end = min(len(text), start + 2300)
        if end < len(text):
            breaks = list(re.finditer(r"\n+|[.!?。](?=\s)", text[end - 480 : end]))
            if breaks:
                end = end - 480 + breaks[-1].end()
        yield start, text[start:end]
        if end == len(text):
            return
        start = end - 420
