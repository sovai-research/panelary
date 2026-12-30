"""Training fold isolation, byte bounds and exact top-label tie handling."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from nogpu._text import text_features, token_head


def test_future_strings_cannot_change_vocabulary_idf_or_held_rows():
    train = ["aa bb", "aa aa"]
    x, z = text_features(train, ["bb", ""])
    # Word columns are sorted by train document frequency, then term.
    # "aa" appears in both documents. The other three occur once.
    rare = 1 + np.log(3 / 2)
    expected = np.array([[1, 0, rare, rare], [1 + np.log(2), rare, 0, 0]])
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    assert_allclose(x[:, :4], expected / np.sqrt(2))
    assert_allclose(z[0, :4], [0, 0, 0, 1 / np.sqrt(2)])
    assert not z[1].any()
    future = ["zz zz", "bb zz", "secret"] * 10
    other, full = text_features(train, ["bb", "", *future])
    assert_array_equal(x, other)
    assert_array_equal(z, full[:2])
    # Putting these strings in the fit fold instead changes the vocabulary.
    leaky, _ = text_features(train + future, ["bb"])
    assert x.shape[1] < leaky.shape[1]


def test_cap_order_unicode_and_empty_query_set():
    train = ["Beta", "ALPHA", "Ｓｎｏｗ"]
    x, z = text_features(train, ["alpha", "snow", "unseen"], max_features=1)
    y, no_rows = text_features(reversed(train), [], max_features=1)
    assert x.shape == (3, 2)
    assert x[1, 0] > 0 and not x[0, 0]
    assert_array_equal(x[::-1], y)
    assert_array_equal(x[1], z[0])
    assert_array_equal(x[2], z[1])
    assert no_rows.shape == (0, 2)
    # Single-letter documents retain a boundary trigram.
    a, b = text_features(["A", "Z"], ["a"])
    assert_array_equal(a[0], b[0])
    assert_allclose(a @ b.T, [[1], [0]])


def test_frozen_vectors_use_row_norms_and_half_kernel_weight():
    train, test = ["alpha", "alpha beta"], ["beta"]
    x, z = text_features(train, test)
    vectors = np.array([[3, 4], [-4, 3]], dtype="float32")
    a, b = text_features(train, test, train_vectors=vectors, vectors=[[0, 1]])
    assert a.dtype == b.dtype == np.float64
    assert_allclose(a @ b.T, (x @ z.T + np.array([[0.8], [0.6]])) / 2)
    other, full = text_features(
        train,
        [*test, "entirely new", ""],
        train_vectors=vectors,
        vectors=[[0, 1], [1e300, 1e300], [0, 0]],
    )
    assert_array_equal(other, a)
    assert_array_equal(full[:1], b)
    assert_allclose(full[1, -2:], [0.5, 0.5])
    assert not full[2].any()
    assert_array_equal(vectors, [[3, 4], [-4, 3]])


@pytest.mark.parametrize(
    "train,test,error",
    [
        ([], [], ValueError),
        ([" "], [], ValueError),
        (["ok"], "string", TypeError),
        ("string", [], TypeError),
        (["ok"], [None], TypeError),
    ],
)
def test_invalid_text(train, test, error):
    with pytest.raises(error):
        text_features(train, test)


@pytest.mark.parametrize(
    "options",
    [
        {"max_features": True},
        {"max_features": 1.5},
        {"max_features": 0},
        {"vectors": [[1]]},
        {"train_vectors": [[1]]},
        {"train_vectors": [[1, 2]], "vectors": [[2]]},
        {"train_vectors": [[3], [4]], "vectors": [[2]]},
        {"train_vectors": [[3]], "vectors": [[np.nan]]},
        {"train_vectors": [[3]], "vectors": [[1j]]},
    ],
)
def test_invalid_feature_options(options):
    with pytest.raises(ValueError):
        text_features(["training"], ["score"], **options)


def test_upper_bound_tie_keeps_earlier_class():
    # First class upper bound equals the second class lower bound exactly.
    scores = [[255 * 256, 256 * 255], [32767 * 256, 32767 * 255]]
    head = token_head(scores)
    assert head.predict([[0]]).tolist() == [0]
    assert head.predict([[0]], split=False).tolist() == [0]
    assert token_head([[0, 0]]).predict([[0]]).tolist() == [0]


@pytest.mark.parametrize("classes", [2, 4, 77])
def test_split_and_direct_match_independently_quantised_table(classes):
    rng = np.random.default_rng(5210)
    table = rng.integers(-32767, 32768, size=(60, classes), dtype=np.int16)
    table[:2] = np.array([[32767], [-32767]])
    scale = 2.0 ** rng.integers(-40, 41, size=classes)
    scores = table * scale
    head = token_head(scores)
    assert head.nbytes == 2 * table.size + 8 * classes
    ids = [[0], [1], [1, 0], [3] * 512]
    ids.extend(rng.integers(0, len(table), size=k).tolist() for k in range(1, 150, 3))
    expected = [(table[r].sum(axis=0, dtype=np.int64) * scale).argmax() for r in ids]
    assert_array_equal(head.predict(ids), expected)
    assert_array_equal(head.predict(ids, split=False), expected)
    assert_array_equal(head.predict(ids[:4]), expected[:4])
    assert_array_equal(head.predict([]), [])
    scores[:] = 0
    assert_array_equal(head.predict(ids), expected)


def test_unambiguous_scores_skip_low_bytes_even_with_long_inputs():
    head = token_head([[1, -1], [-1, 1]])
    rows = [[0] * 70000, [1]]
    predictions, reads = head._evaluate(rows, True)
    assert reads == 0
    assert_array_equal(predictions, [0, 1])
    assert_array_equal(head.predict(rows, split=False), predictions)


def test_quantisation_can_change_a_float_label():
    # A very small class difference vanishes at this scale.
    scores = [[0, 1e-12], [1, 1]]
    assert np.argmax(scores[0]) == 1
    assert token_head(scores).predict([[0]]).tolist() == [0]


@pytest.mark.parametrize(
    "scores", [[[1]], [], np.empty((0, 2)), [[0, np.inf]], [[0, np.nan]], [["a", "b"]]]
)
def test_bad_tables(scores):
    with pytest.raises(ValueError):
        token_head(scores)


@pytest.mark.parametrize("row", [[], [-1], [2], [True], [[1]], [0.0], [2**64 - 1]])
def test_bad_token_sequences(row):
    with pytest.raises(ValueError):
        token_head([[1, 2], [3, 4]]).predict([row])


def test_reject_accumulation_overflow():
    with pytest.raises(ValueError, match="too large"):
        token_head([[1e308, 0]]).predict([[0, 0]])
