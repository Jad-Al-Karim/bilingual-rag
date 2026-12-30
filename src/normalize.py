"""Give characters that look the same the same Unicode codes.

Without this, a search for a word can fail although it looks identical on screen.
"""

import unicodedata

FORMS = ("NFC", "NFKC", "none")


def normalize(text: str, form: str) -> str:
    """Apply one Unicode form. "none" returns the text as it is, for comparison.

    An unknown form is an error, so a typo in the config cannot turn this off.
    """
    if form not in FORMS:
        raise ValueError(f"Unknown normalization '{form}'. Use one of: {', '.join(FORMS)}")
    return text if form == "none" else unicodedata.normalize(form, text)
