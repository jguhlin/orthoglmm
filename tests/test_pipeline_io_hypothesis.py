import numpy as np
import pandas as pd
import warnings
from hypothesis import HealthCheck, given, settings, strategies as st

from orthoglmm.pipeline_io import load_busco_vector, load_count_matrix


@st.composite
def _species_values(draw, min_n=1, max_n=30, min_val=0.0, max_val=100.0):
    n = draw(st.integers(min_value=min_n, max_value=max_n))
    values = draw(
        st.lists(
            st.floats(
                allow_nan=False,
                allow_infinity=False,
                min_value=min_val,
                max_value=max_val,
            ),
            min_size=n,
            max_size=n,
        )
    )
    species = [f"Sp_{i}" for i in range(n)]
    return species, values


@settings(
    max_examples=150,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(species_values=_species_values(min_val=0.0, max_val=100.0))
def test_load_busco_vector_normalizes_percent(species_values, tmp_path):
    species, values = species_values

    df = pd.DataFrame({"Species": species, "Complete": values})
    path = tmp_path / "busco.csv"
    df.to_csv(path, index=False)

    out = load_busco_vector(
        str(path), species, species_col="Species", value_col="Complete", normalize=True
    )
    n = len(species)
    assert out.shape == (n,)
    if np.nanmax(values) > 1.5:
        assert np.nanmax(out) <= 1.0 + 1e-9
    else:
        np.testing.assert_allclose(
            out, np.array(values, dtype=float), rtol=0, atol=1e-12
        )


@settings(
    max_examples=150,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(species_values=_species_values(min_val=0.0, max_val=1.4))
def test_load_busco_vector_preserves_small_values(species_values, tmp_path):
    species, values = species_values

    df = pd.DataFrame({"Species": species, "Complete": values})
    path = tmp_path / "busco.csv"
    df.to_csv(path, index=False)

    out = load_busco_vector(
        str(path), species, species_col="Species", value_col="Complete", normalize=True
    )
    np.testing.assert_allclose(out, np.array(values, dtype=float), rtol=0, atol=1e-12)


@st.composite
def _count_matrix_case(draw):
    n = draw(st.integers(min_value=1, max_value=20))
    m = draw(st.integers(min_value=1, max_value=15))
    species = [f"Sp_{i}" for i in range(n)]
    include_mask = draw(st.lists(st.booleans(), min_size=n, max_size=n))
    include = [s for s, keep in zip(species, include_mask) if keep]
    if not include:
        include = [species[0]]
    ids = [f"OG{i}" for i in range(m)]
    counts = draw(
        st.lists(
            st.lists(
                st.integers(min_value=0, max_value=50),
                min_size=len(include),
                max_size=len(include),
            ),
            min_size=m,
            max_size=m,
        )
    )
    return species, include, ids, counts


@settings(
    max_examples=120,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(case=_count_matrix_case())
def test_load_count_matrix_alignment_and_missing(case, tmp_path):
    species, include, ids, counts = case
    df = pd.DataFrame(counts, columns=include)
    df.insert(0, "OG", ids)

    path = tmp_path / "counts.tsv"
    df.to_csv(path, sep="\t", index=False)

    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        family_ids, mat = load_count_matrix(str(path), species, sep="\t")

    n = len(species)
    frac_missing = (n - len(include)) / n if n else 0.0
    warned = any(issubclass(w.category, UserWarning) for w in wlist)
    if frac_missing > 0.3:
        assert warned
    else:
        assert not warned

    assert family_ids == ids
    m = len(ids)
    assert mat.shape == (m, n)

    for j, sp in enumerate(species):
        if sp in include:
            col = np.array(df[sp].to_numpy(dtype=float), dtype=float)
            np.testing.assert_allclose(mat[:, j], col, rtol=0, atol=1e-12)
        else:
            np.testing.assert_allclose(
                mat[:, j], np.zeros(m, dtype=float), rtol=0, atol=1e-12
            )
