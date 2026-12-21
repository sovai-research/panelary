"""Cross-version regressions for mixed zero shares and exact decimal digits."""

import numpy as np
import polars as pl

import panelary  # noqa: F401 - register the xs namespace
from panelary.feature_extractors import benford_correlation


def test_zero_shares_count_towards_the_normalizer() -> None:
    # Zero contributes no entropy but is still one of the three observations.
    frame = pl.DataFrame(
        {
            "date": [1, 1, 1, 1, 2, 2, 3, 3],
            "value": [1.0, 0.0, -2.0, None, 0.0, 0.0, 1.0, 0.0],
        }
    )
    entropy = pl.col("value").xs.entropy().over("date")
    result = frame.select(entropy).to_series()
    p = np.array([1 / 3, 2 / 3])
    np.testing.assert_allclose(result.head(4), -np.dot(p, np.log(p)) / np.log(3))
    assert result.tail(4).to_list() == [None, None, 0.0, 0.0]
    assert result.head(4).equals(frame.head(4).select(entropy).to_series())


def test_benford_digit_at_decimal_boundary() -> None:
    # Floating division by 10**-5 can give 6.999999999999999 for 7e-5.
    s = pl.Series("v", [7e-5, -7e-6, 1e-25, 9e-8, 0.0, None, float("inf")])
    counts = np.array([1, 0, 0, 0, 0, 0, 2, 0, 1])
    expected = np.corrcoef(counts, np.log10(1 + 1 / np.arange(1, 10)))[0, 1]
    expr = benford_correlation(pl.col("v"))
    np.testing.assert_allclose(benford_correlation(s), expected)
    np.testing.assert_allclose(
        s.to_frame().lazy().select(expr).collect().item(), expected
    )


def test_benford_has_no_correlation_for_uniform_digit_frequencies() -> None:
    s = pl.Series("v", [1e-5, 2e-5, 3e-5, 4e-5, 5e-5, 6e-5, 7e-5, 8e-5, 9e-5])
    assert np.isnan(benford_correlation(s))
    assert np.isnan(s.to_frame().select(benford_correlation(pl.col("v"))).item())
