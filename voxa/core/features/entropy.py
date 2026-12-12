"""Shannon entropy over raw bytes. Roadmap Chunk 2.1, task 3.

Base-2 (bits), matching EMBER's section-entropy definition -- see
docs/feature_spec.md, "Semantic grounding". Unit-tested against hand-computed values
in tests/unit/test_entropy.py.
"""

from __future__ import annotations

import math


def shannon_entropy(data: bytes) -> float:
    """Shannon entropy of `data` in bits, base-2. Returns 0.0 for empty input
    (an empty byte string carries no information, and 0.0 avoids a log(0))."""
    if not data:
        return 0.0

    counts = [0] * 256
    for byte in data:
        counts[byte] += 1

    length = len(data)
    entropy = 0.0
    for count in counts:
        if count == 0:
            continue
        probability = count / length
        entropy -= probability * math.log2(probability)
    return entropy
