def test_numpyro_negativebinomial2_available():
    import numpyro.distributions as dist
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

def test_numpyro_negativebinomial_absent_or_skip():
    import numpyro.distributions as dist
    # Older APIs had NegativeBinomial; in current env it's expected to be absent
    assert not hasattr(dist, "NegativeBinomial"), "Unexpected NegativeBinomial present; code should use NegativeBinomial2"
