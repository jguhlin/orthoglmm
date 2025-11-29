import pytest


try:  # pragma: no cover - optional dependency in CI
    import numpyro.distributions as dist  # type: ignore
except Exception:  # pragma: no cover
    dist = None


skip_no_numpyro = pytest.mark.skipif(dist is None, reason="NumPyro not installed")


@skip_no_numpyro
def test_numpyro_negativebinomial2_available():
    assert hasattr(dist, "NegativeBinomial2"), "numpyro.distributions.NegativeBinomial2 is missing"
    # Smoke instantiate: accept either signature depending on numpyro version
    nb = None
    for kwargs in (
        dict(mean=1.5, concentration=2.0),
        dict(mu=1.5, alpha=0.7),
        dict(total_count=2.0, probs=0.6),
    ):
        try:
            nb = dist.NegativeBinomial2(**kwargs)
            break
        except TypeError:
            continue
    assert hasattr(nb, "log_prob")

@skip_no_numpyro
def test_numpyro_negativebinomial_absent_or_skip():
    # Older APIs had NegativeBinomial; in current env it's expected to be absent
    assert not hasattr(dist, "NegativeBinomial"), "Unexpected NegativeBinomial present; code should use NegativeBinomial2"
