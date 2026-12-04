import math

from voxa.core.features.entropy import shannon_entropy


def test_empty_bytes_is_zero():
    assert shannon_entropy(b"") == 0.0


def test_single_repeated_byte_is_zero():
    # Zero variety -> zero information -> zero entropy, regardless of length.
    assert shannon_entropy(b"\x00" * 1000) == 0.0
    assert shannon_entropy(b"A" * 5) == 0.0


def test_two_equiprobable_bytes_is_one_bit():
    # Hand-computed: 256 A's and 256 B's -> p(A)=p(B)=0.5 -> H = -2*(0.5*log2(0.5)) = 1.0
    data = b"A" * 256 + b"B" * 256
    assert math.isclose(shannon_entropy(data), 1.0, abs_tol=1e-9)


def test_four_equiprobable_bytes_is_two_bits():
    # Hand-computed: 4 equiprobable symbols -> H = log2(4) = 2.0
    data = bytes([0, 1, 2, 3]) * 100
    assert math.isclose(shannon_entropy(data), 2.0, abs_tol=1e-9)


def test_all_256_byte_values_equiprobable_is_eight_bits():
    # Hand-computed: 256 equiprobable symbols -> H = log2(256) = 8.0 (max possible)
    data = bytes(range(256)) * 4
    assert math.isclose(shannon_entropy(data), 8.0, abs_tol=1e-9)


def test_entropy_is_bounded_between_zero_and_eight():
    import random

    rng = random.Random(42)
    data = bytes(rng.randrange(256) for _ in range(2000))
    result = shannon_entropy(data)
    assert 0.0 <= result <= 8.0
