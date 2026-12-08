"""Dataset loading with explicit baseline utility dependency."""

from pathlib import Path
from typing import Any


def load_encoded(path: str | Path) -> tuple[list[list[int]], list[str], list[str], Any]:
    """Load label/tab/sequence rows and encode tokens in sorted vocabulary order."""
    from ISDS import utils

    db, labels, itemset, max_sequence_length = utils.datainput(str(path))
    index = {token: position + 1 for position, token in enumerate(itemset)}
    encoded = [[index[token] for token in sequence] for sequence in db]
    return encoded, labels, itemset, max_sequence_length
