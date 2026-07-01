"""
Render a single orthoglmm JSON result as a concise human-readable summary.
"""

from __future__ import annotations

import math
import os
import warnings
from typing import Any, Dict, List, Optional, Tuple

_NUMERIC_CONVERSION_ERRORS = (TypeError, ValueError, OverflowError)
_SUMMARY_COMPUTE_ERRORS = (ArithmeticError, TypeError, ValueError, OverflowError)
_METRICS_LOAD_ERRORS = (OSError, TypeError, ValueError)


def _is_finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except _NUMERIC_CONVERSION_ERRORS:
        return False


def _fmt(x: Any, ndigits: int = 3) -> str:
    if x is None:
        return "NA"
    try:
        xf = float(x)
        if math.isnan(xf) or math.isinf(xf):
            return "NaN"
        # Use compact formatting
        return f"{xf:.{ndigits}g}"
    except _NUMERIC_CONVERSION_ERRORS:
        return str(x)


def _pair(values: Any) -> List[Any]:
    values = values or [None, None]
    return [values[0], values[1]]


def _safe_exp(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return math.exp(float(value))
    except _NUMERIC_CONVERSION_ERRORS:
        return None


def _exp_pair(values: Any) -> List[Optional[float]]:
    lo, hi = _pair(values)
    return [_safe_exp(lo), _safe_exp(hi)]


def _fill_exp_scale(
    effect: Any, ci_log: Any, mean_value: Any, point_value: Any, ci_value: Any
) -> Tuple[Any, Any, List[Any]]:
    ci_ratio = _pair(ci_value)
    if mean_value is None:
        mean_value = _safe_exp(effect)
    if point_value is None:
        point_value = _safe_exp(effect)
    if ci_ratio[0] is None or ci_ratio[1] is None:
        exp_ci = _exp_pair(ci_log)
        if exp_ci[0] is not None and exp_ci[1] is not None:
            ci_ratio = exp_ci
    return mean_value, point_value, ci_ratio


def _append_if_present(lines: List[str], value: Any, template: str) -> None:
    if value is not None:
        lines.append(template.format(value=_fmt(value)))


def _tail_probability_line(label: str, value: Any, alpha: float) -> Optional[str]:
    if value is None:
        return None
    try:
        p_value = float(value)
    except _NUMERIC_CONVERSION_ERRORS as exc:
        warnings.warn(
            f"invalid {label} p-value {value!r}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return f"  {label}: NaN -> invalid"
    if not math.isfinite(p_value) or p_value < 0.0 or p_value > 1.0:
        warnings.warn(
            f"invalid {label} p-value {value!r}; expected finite value in [0, 1]",
            RuntimeWarning,
            stacklevel=2,
        )
        return f"  {label}: NaN -> invalid"
    flag = "sig" if p_value < alpha else "ns"
    return f"  {label}: {_fmt(p_value)} -> {flag}"


def _significance_from_ci(
    ci_low: Optional[float], ci_high: Optional[float], zero_reference: float
) -> Optional[str]:
    bounds = _ci_bounds(ci_low, ci_high)
    if bounds is None:
        return None
    lo, hi = bounds
    if lo > zero_reference:
        return "+ (CI entirely above reference)"
    if hi < zero_reference:
        return "- (CI entirely below reference)"
    return "ns (CI overlaps reference)"


def _ci_bounds(ci_low: Any, ci_high: Any) -> Optional[Tuple[float, float]]:
    if ci_low is None or ci_high is None:
        return None
    try:
        lo = float(ci_low)
        hi = float(ci_high)
    except _NUMERIC_CONVERSION_ERRORS:
        return None
    if math.isnan(lo) or math.isnan(hi):
        return None
    return lo, hi


def _summarize_logistic_block(
    name: str, block: Dict[str, Any], alpha: float
) -> List[str]:
    lines = [f"{name} [logistic]:"]
    eff = block.get("effect_logit")
    ci_log = _pair(block.get("ci_logit"))
    or_mean, or_point, ci_or = _fill_exp_scale(
        eff,
        ci_log,
        block.get("odds_ratio"),
        block.get("odds_ratio_point"),
        block.get("ci_or"),
    )
    phy = block.get("phylo_var_mean")
    pr_gt0 = block.get("post_pr_gt0")
    bayes_two = block.get("bayes_two_sided")

    sig_log = _significance_from_ci(ci_log[0], ci_log[1], 0.0)
    sig_or = _significance_from_ci(ci_or[0], ci_or[1], 1.0)

    lines.append(
        f"  log-odds effect: {_fmt(eff)} (95% CI {_fmt(ci_log[0])}, {_fmt(ci_log[1])}) -> {sig_log or 'ns'}"
    )
    lines.append(
        f"  odds ratio: {_fmt(or_mean)} (point {_fmt(or_point)}; 95% CI {_fmt(ci_or[0])}, {_fmt(ci_or[1])}) -> {sig_or or 'ns'}"
    )
    _append_if_present(lines, phy, "  phylogenetic var (mean): {value}")
    _append_if_present(lines, pr_gt0, "  posterior Pr(effect>0): {value}")
    tail_line = _tail_probability_line("Bayesian two-sided tail prob", bayes_two, alpha)
    if tail_line is not None:
        lines.append(tail_line)

    return lines


def _summarize_count_block(name: str, block: Dict[str, Any], alpha: float) -> List[str]:
    lines = [f"{name} [{block.get('family', 'count')}]:"]
    eff = block.get("effect_log_rate")
    ci_log = _pair(block.get("ci_log_rate"))
    rr_mean = block.get("rate_ratio")
    rr_point = block.get("rate_ratio_point")
    ci_rr = _pair(block.get("ci_rate_ratio"))
    phy = block.get("phylo_var_mean")
    overdisp = block.get("overdisp_alpha_mean")
    pr_gt0 = block.get("post_pr_gt0")
    bayes_two = block.get("bayes_two_sided")

    sig_log = _significance_from_ci(ci_log[0], ci_log[1], 0.0)
    sig_rr = _significance_from_ci(ci_rr[0], ci_rr[1], 1.0)

    lines.append(
        f"  log-rate effect: {_fmt(eff)} (95% CI {_fmt(ci_log[0])}, {_fmt(ci_log[1])}) -> {sig_log or 'ns'}"
    )
    lines.append(
        f"  rate ratio: {_fmt(rr_mean)} (point {_fmt(rr_point)}; 95% CI {_fmt(ci_rr[0])}, {_fmt(ci_rr[1])}) -> {sig_rr or 'ns'}"
    )
    _append_if_present(lines, phy, "  phylogenetic var (mean): {value}")
    _append_if_present(
        lines, overdisp, "  overdispersion alpha (mean; NB only): {value}"
    )
    _append_if_present(lines, pr_gt0, "  posterior Pr(effect>0): {value}")
    tail_line = _tail_probability_line("Bayesian two-sided tail prob", bayes_two, alpha)
    if tail_line is not None:
        lines.append(tail_line)

    return lines


def _ppc_line(label: str, block: Dict[str, Any]) -> str:
    ci = _pair(block.get("rep_ci"))
    return (
        f"  PPC ({label}): obs={_fmt(block.get('obs'))}, "
        f"rep_mean={_fmt(block.get('rep_mean'))}, "
        f"rep 95% CI {_fmt(ci[0])}, {_fmt(ci[1])}; "
        f"p_two={_fmt(block.get('p_two_sided'))}"
    )


def _summarize_presence_ppc(block: Dict[str, Any]) -> List[str]:
    return [_ppc_line(str(block.get("stat")), block)]


def _summarize_copynumber_ppc(block: Dict[str, Any]) -> List[str]:
    return [
        _ppc_line("mean", block.get("stat_mean") or {}),
        _ppc_line("variance", block.get("stat_var") or {}),
    ]


def _summarize_ppc(block: Dict[str, Any], prefix: str) -> List[str]:
    if not isinstance(block, dict):
        return []
    if prefix == "presence":
        return _summarize_presence_ppc(block)
    if prefix == "copynumber":
        return _summarize_copynumber_ppc(block)
    return []


def _has_flat_effect_fields(result: Dict[str, Any], flat_prefix: str) -> bool:
    keys = [
        f"{flat_prefix}_effect",
        f"{flat_prefix}_ci_low",
        f"{flat_prefix}_ci_high",
    ]
    return all(k in result for k in keys)


def _legacy_logistic_block(result: Dict[str, Any], flat_prefix: str) -> Dict[str, Any]:
    return {
        "family": "logistic",
        "effect_logit": result.get(f"{flat_prefix}_effect"),
        "ci_logit": [
            result.get(f"{flat_prefix}_ci_low"),
            result.get(f"{flat_prefix}_ci_high"),
        ],
        # OR fields can be filled downstream
        "odds_ratio": None,
        "odds_ratio_point": None,
        "ci_or": [None, None],
        "phylo_var_mean": result.get(f"{flat_prefix}_phylo_var"),
    }


def _legacy_count_block(result: Dict[str, Any], flat_prefix: str) -> Dict[str, Any]:
    ci_low = result.get(f"{flat_prefix}_ci_low")
    ci_high = result.get(f"{flat_prefix}_ci_high")
    return {
        "family": "poisson",
        "effect_log_rate": result.get(f"{flat_prefix}_effect"),
        "ci_log_rate": [ci_low, ci_high],
        "rate_ratio": None,
        "rate_ratio_point": None,
        "ci_rate_ratio": [_safe_exp(ci_low), _safe_exp(ci_high)],
        "phylo_var_mean": result.get(f"{flat_prefix}_phylo_var"),
    }


def _legacy_flat_block(
    result: Dict[str, Any], flat_prefix: str, kind: str
) -> Optional[Dict[str, Any]]:
    if not _has_flat_effect_fields(result, flat_prefix):
        return None
    if kind == "logistic":
        return _legacy_logistic_block(result, flat_prefix)
    return _legacy_count_block(result, flat_prefix)


def _maybe_nested(
    result: Dict[str, Any], nested_key: str, flat_prefix: str, kind: str
) -> Optional[Dict[str, Any]]:
    if nested_key in result and isinstance(result[nested_key], dict):
        return result[nested_key]
    # Backwards-compat flat fields
    return _legacy_flat_block(result, flat_prefix, kind)


def _summarize_convergence(block: Dict[str, Any]) -> Optional[str]:
    if not isinstance(block, dict):
        return None
    traj = block.get("elbo_trajectory")
    final = block.get("final_loss") or block.get("final_elbo")
    if isinstance(traj, list) and len(traj) > 5:
        return f"steps {len(traj)}, final loss {_fmt(final)}"
    if final is not None:
        return f"final loss {_fmt(final)}"
    return None


def _append_header(lines: List[str], result: Dict[str, Any], markdown: bool) -> None:
    og = result.get("orthogroup_id")
    header = f"Summary for {og}" if og else "Summary"
    if markdown:
        lines.append(f"## {header}")
    else:
        lines.append(header)
        lines.append("-" * len(header))


def _append_top_level_warnings(lines: List[str], result: Dict[str, Any]) -> None:
    nan_keys = []
    for k, v in result.items():
        if isinstance(v, (int, float)) and not _is_finite(v):
            nan_keys.append(k)
    if nan_keys:
        lines.append(
            f"Warning: non-finite values detected in fields: {', '.join(nan_keys)}"
        )


def _canary_pvalues(result: Dict[str, Any], null_key: str) -> List[float]:
    cn = result.get("canary_null") or {}
    out: List[float] = []
    for item in cn.get(null_key) or []:
        p_value = item.get("bayes_two_sided") if isinstance(item, dict) else None
        if p_value is not None:
            out.append(float(p_value))
    return out


def _empirical_gate_call(
    bayes_two: float, p_emp: float, alpha: float, emp_alpha: float
) -> str:
    call = (bayes_two < alpha) and (p_emp < emp_alpha)
    return "robust" if call else "ns"


def _append_empirical_gate(
    lines: List[str],
    *,
    result: Dict[str, Any],
    block: Dict[str, Any],
    null_key: str,
    alpha: float,
    emp_alpha: float,
) -> None:
    try:
        perms = _canary_pvalues(result, null_key)
        pobs = block.get("bayes_two_sided")
        if not perms or pobs is None or not math.isfinite(float(pobs)):
            return
        bayes_two = float(pobs)
        c = sum(1 for v in perms if v <= bayes_two)
        p_emp = (1 + c) / (1 + len(perms))
        lines.append(
            f"  empirical p (perm): {_fmt(p_emp)} -> {'sig' if p_emp < alpha else 'ns'}"
        )
        lines.append(
            f"  call (gate: bayes<{_fmt(alpha)} & perm<{_fmt(emp_alpha)}): "
            f"{_empirical_gate_call(bayes_two, p_emp, alpha, emp_alpha)}"
        )
    except _SUMMARY_COMPUTE_ERRORS as exc:
        warnings.warn(
            f"failed to compute empirical gate for {null_key}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )


def _append_convergence(
    lines: List[str], block: Dict[str, Any], fallback: Any = None
) -> None:
    cmsg = _summarize_convergence(block.get("convergence") or fallback)
    if cmsg:
        lines.append(f"  convergence: {cmsg}")


def _input_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    return (result.get("input_fingerprint") or {}).get("summary") or {}


def _summary_float(summary: Dict[str, Any], key: str) -> Optional[float]:
    value = summary.get(key)
    return float(value) if value is not None else None


def _append_presence_warning(lines: List[str], result: Dict[str, Any]) -> None:
    try:
        summ = _input_summary(result)
        nsp = _summary_float(summ, "n_species")
        ps = _summary_float(summ, "presence_sum")
        if nsp and ps is not None:
            prev = ps / nsp
            if prev < 0.05 or prev > 0.95:
                lines.append(
                    "  note: gene prevalence is extreme (<5% or >95%); "
                    "estimates may be sensitive to separation."
                )
    except _SUMMARY_COMPUTE_ERRORS as exc:
        warnings.warn(
            f"failed to evaluate presence prevalence warning: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )


def _append_copy_warning(lines: List[str], result: Dict[str, Any]) -> None:
    try:
        summ = _input_summary(result)
        cs = _summary_float(summ, "copynumber_sum")
        nsp = _summary_float(summ, "n_species")
        if nsp and cs is not None and cs / nsp < 0.2:
            lines.append(
                "  note: copy counts are sparse on average; NB overdispersion may "
                "drive uncertainty."
            )
    except _SUMMARY_COMPUTE_ERRORS as exc:
        warnings.warn(
            f"failed to evaluate copy-number sparsity warning: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )


def _append_main_tests(
    lines: List[str], result: Dict[str, Any], alpha: float, emp_alpha: float
) -> None:
    presence = _maybe_nested(
        result, "gene_presence_enrichment", "pa_enrichment", kind="logistic"
    )
    copyn = _maybe_nested(
        result, "gene_copynumber_enrichment", "cn_enrichment", kind="poisson"
    )
    dup = _maybe_nested(
        result, "gene_duplication_enrichment", "dup_enrichment", kind="poisson"
    )
    loss = _maybe_nested(
        result, "gene_loss_enrichment", "loss_enrichment", kind="poisson"
    )

    if presence:
        lines += _summarize_logistic_block("Gene presence ~ phenotype", presence, alpha)
        _append_empirical_gate(
            lines,
            result=result,
            block=presence,
            null_key="presence",
            alpha=alpha,
            emp_alpha=emp_alpha,
        )
        _append_convergence(lines, presence, result.get("pa_enrichment_convergence"))
        lines += _summarize_ppc(result.get("ppc_presence"), "presence")
        _append_presence_warning(lines, result)
    if copyn:
        lines.append("")
        lines += _summarize_count_block("Gene copy number ~ phenotype", copyn, alpha)
        _append_empirical_gate(
            lines,
            result=result,
            block=copyn,
            null_key="copynumber",
            alpha=alpha,
            emp_alpha=emp_alpha,
        )
        _append_convergence(lines, copyn, result.get("cn_enrichment_convergence"))
        _append_copy_warning(lines, result)
        lines += _summarize_ppc(result.get("ppc_copynumber"), "copynumber")
    if dup:
        lines.append("")
        lines += _summarize_count_block(
            "Gene duplication count ~ phenotype", dup, alpha
        )
        _append_convergence(lines, dup, result.get("dup_enrichment_convergence"))
    if loss:
        lines.append("")
        lines += _summarize_count_block("Gene loss count ~ phenotype", loss, alpha)
        _append_convergence(lines, loss, result.get("loss_enrichment_convergence"))


def _append_random_slope(
    lines: List[str], result: Dict[str, Any], alpha: float
) -> None:
    rs = result.get("phenotype_vs_gene_random_slope")
    if isinstance(rs, dict):
        lines.append("")
        lines += _summarize_logistic_block("Phenotype ~ gene (random slope)", rs, alpha)
        sv = rs.get("slope_variance")
        iv = rs.get("intercept_variance")
        if sv is not None or iv is not None:
            lines.append(
                f"  random-slope variance: {_fmt(sv)}, intercept variance: {_fmt(iv)}"
            )
    else:
        # Warn if only legacy flat keys exist (structured preferred)
        if any(k.startswith("pa_rs_") for k in result.keys()):
            lines.append("")
            lines.append(
                "Warning: using legacy flat random-slope keys; please re-run with "
                "updated pipeline for structured outputs."
            )


def _append_canary_nulls(
    lines: List[str], result: Dict[str, Any], alpha: float
) -> None:
    cn = result.get("canary_null")
    if not _has_canary_nulls(cn):
        return
    lines.append("")
    lines.append("Null (permuted phenotype) checks:")
    _append_first_canary_block(
        lines, cn.get("presence") or [], "  Canary presence", "logistic", alpha
    )
    _append_first_canary_block(
        lines, cn.get("copynumber") or [], "  Canary copy number", "count", alpha
    )


def _has_canary_nulls(cn: Any) -> bool:
    return isinstance(cn, dict) and bool(cn.get("presence") or cn.get("copynumber"))


def _append_first_canary_block(
    lines: List[str],
    blocks: List[Dict[str, Any]],
    title: str,
    kind: str,
    alpha: float,
) -> None:
    if not blocks:
        return
    if kind == "logistic":
        lines += _summarize_logistic_block(title, blocks[0], alpha)
    else:
        lines += _summarize_count_block(title, blocks[0], alpha)


def _append_node_summary(lines: List[str], result: Dict[str, Any]) -> None:
    ns = result.get("node_summary")
    if isinstance(ns, dict):
        lines.append("")
        lines.append("Node Summary")
        lines.append("------------")

        def _ns(key, label=None):
            if key in ns:
                lines.append(f"* {label or key}: {ns.get(key)}")

        for k in [
            "total_nodes_seen",
            "candidates_after_balance",
            "after_vmap_screen",
            "tested",
            "hits",
            "hits_p_lt",
            "early_stopped",
            "min_two_sided",
            "median_two_sided",
        ]:
            _ns(k)


def _node_key(n: Dict[str, Any]) -> Tuple[float, float]:
    p = n.get("clade_bayes_two_sided")
    if p is None:
        lo, hi = n.get("clade_ci_low"), n.get("clade_ci_high")
        w = float("inf") if (lo is None or hi is None) else abs(float(hi) - float(lo))
        return (1.0, w)
    try:
        return (float(p), 0.0)
    except _NUMERIC_CONVERSION_ERRORS:
        return (1.0, float("inf"))


def _append_node_tests(lines: List[str], result: Dict[str, Any]) -> None:
    nodes = result.get("node_tests")
    if isinstance(nodes, list) and nodes:
        top = sorted(nodes, key=_node_key)[:5]
        lines.append("")
        lines.append("Top clade-level effects (up to 5):")
        for n in top:
            eff = n.get("clade_effect")
            lo, hi = n.get("clade_ci_low"), n.get("clade_ci_high")
            or_pt = n.get("clade_or_point")
            or_lo, or_hi = n.get("clade_or_ci_low"), n.get("clade_or_ci_high")
            bayes = n.get("clade_bayes_two_sided")
            sig = _significance_from_ci(lo, hi, 0.0)
            sig_or = _significance_from_ci(or_lo, or_hi, 1.0)
            lines.append(
                f"  node {n.get('node_id')}: log-odds {_fmt(eff)} (CI {_fmt(lo)}, {_fmt(hi)}) -> {sig or 'ns'}; "
                f"odds ratio {_fmt(or_pt)} (CI {_fmt(or_lo)}, {_fmt(or_hi)}) -> {sig_or or 'ns'}; "
                f"two-sided {_fmt(bayes)}"
            )


def _append_provenance(lines: List[str], result: Dict[str, Any]) -> None:
    fp = result.get("input_fingerprint")
    env = result.get("environment")
    if not (fp or env):
        return
    lines.append("")
    lines.append("Provenance")
    lines.append("----------")
    _append_input_fingerprint(lines, fp)
    _append_environment(lines, env)


def _append_input_fingerprint(lines: List[str], fp: Any) -> None:
    if not isinstance(fp, dict):
        return
    sha = fp.get("sha256")
    summ = fp.get("summary") or {}
    lines.append(f"* input sha256: {sha}")
    lines.append(
        f"* n_species={summ.get('n_species', 'NA')}, "
        f"presence_sum={summ.get('presence_sum','NA')}, "
        f"copy_sum={summ.get('copynumber_sum','NA')}"
    )


def _append_environment(lines: List[str], env: Any) -> None:
    if not isinstance(env, dict):
        return
    lines.append(
        f"* env: python {env.get('python')}, numpyro {env.get('numpyro')}, "
        f"jax {env.get('jax')}, jaxlib {env.get('jaxlib')}"
    )


def _append_ranking(lines: List[str], result: Dict[str, Any]) -> None:
    rk = result.get("ranking")
    if isinstance(rk, dict):
        lines.append("")
        lines.append("Ranking")
        lines.append("--------")

        def _rk_line(name, d):
            if not isinstance(d, dict):
                return
            lines.append(
                f"* {name}: two-sided={_fmt(d.get('two_sided'))}, "
                f"-log10(p)={_fmt(d.get('neglog10_p'))}, "
                f"effect={_fmt(d.get('effect'))}"
            )

        _rk_line("presence", rk.get("presence"))
        _rk_line("copynumber", rk.get("copynumber"))
        _rk_line("best", rk.get("best"))


def _append_effect_labels(lines: List[str], result: Dict[str, Any]) -> None:
    labels = result.get("labels")
    if isinstance(labels, dict):
        lines.append("")
        lines.append("Effect Labels")
        lines.append("-------------")
        for k in ["presence", "copynumber", "random_slope"]:
            if labels.get(k):
                lines.append(f"* {k}: {labels.get(k)}")


def _load_lambda_gc(metrics_csv: str) -> Dict[str, float]:
    import csv

    lambdas: Dict[str, float] = {}
    with open(metrics_csv, "r") as fh:
        rdr = csv.DictReader(fh)
        for row in rdr:
            item = _lambda_gc_metric(row)
            if item is not None:
                test, lam = item
                lambdas[test] = lam
    return lambdas


def _lambda_gc_metric(row: Dict[str, Any]) -> Tuple[str, float] | None:
    test = row.get("test")
    lam = row.get("lambda_gc")
    if not (test and lam):
        return None
    try:
        return str(test), float(lam)
    except _NUMERIC_CONVERSION_ERRORS as exc:
        warnings.warn(
            f"invalid lambda_gc for test {test!r}: {lam!r} ({exc})",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def _append_lambda_lines(lines: List[str], lambdas: Dict[str, float]) -> None:
    for key, label in [
        ("gene_presence_enrichment", "presence"),
        ("gene_copynumber_enrichment", "copynumber"),
    ]:
        lam = lambdas.get(key)
        if lam is not None:
            lines.append(f"* lambda_GC ({label}): {_fmt(lam)}")


def _append_calibration(lines: List[str], metrics_csv: Optional[str]) -> None:
    if metrics_csv and os.path.exists(metrics_csv):
        try:
            lambdas = _load_lambda_gc(metrics_csv)
            if lambdas:
                lines.append("")
                lines.append("Calibration")
                lines.append("-----------")
                _append_lambda_lines(lines, lambdas)
        except _METRICS_LOAD_ERRORS as exc:
            warnings.warn(
                f"failed to read calibration metrics from {metrics_csv}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )


def _append_interpretation_guide(
    lines: List[str], alpha: float, markdown: bool
) -> None:
    lines.append("")
    if markdown:
        lines.append("### Interpretation Guide")
        bullet = "-"
    else:
        lines.append("Interpretation Guide")
        lines.append("---------------------")
        bullet = "*"
    lines.append(
        f"{bullet} For logistic models, positive log-odds (OR>1) means the phenotype is associated with higher gene presence; negative (OR<1) means lower presence."
    )
    lines.append(
        f"{bullet} For count models, positive log-rate (RR>1) means higher counts (copy, duplication, or loss) in the phenotype; negative (RR<1) means lower counts."
    )
    lines.append(
        f"{bullet} If the 95% credible interval excludes 0 (log scale) or 1 (ratio scale), we mark it as 'sig'; if it overlaps, 'ns' (not strong evidence)."
    )
    lines.append(
        f"{bullet} The Bayesian two-sided tail probability (if shown) < {_fmt(alpha)} suggests stronger evidence against no effect."
    )
    lines.append(
        f"{bullet} Phylogenetic variance reflects trait structure across the tree; larger values indicate more phylogenetic signal in residuals."
    )


def summarize(
    result: Dict[str, Any],
    alpha: float,
    emp_alpha: float,
    markdown: bool,
    metrics_csv: Optional[str],
) -> str:
    lines: List[str] = []
    _append_header(lines, result, markdown)
    if "error" in result:
        lines.append(f"ERROR: {result['error']}")
        return "\n".join(lines)

    _append_top_level_warnings(lines, result)
    _append_main_tests(lines, result, alpha, emp_alpha)
    _append_random_slope(lines, result, alpha)
    _append_canary_nulls(lines, result, alpha)
    _append_node_summary(lines, result)
    _append_node_tests(lines, result)
    _append_provenance(lines, result)
    _append_ranking(lines, result)
    _append_effect_labels(lines, result)
    _append_calibration(lines, metrics_csv)
    _append_interpretation_guide(lines, alpha, markdown)
    return "\n".join(lines)
