"""Meta-family and Pfam command handlers for the consolidated tools CLI."""

from __future__ import annotations

import argparse
import sys


def cmd_annotate_pfam(args: argparse.Namespace) -> None:
    from orthoglmm.pfam_annotation import annotate_pfam_outputs

    outputs = annotate_pfam_outputs(
        results=args.results,
        orthofinder=args.orthofinder,
        pfam_domtblout=args.pfam_domtblout,
        pfam_hmm_dat=args.pfam_hmm_dat,
        out=args.out,
        argv=sys.argv,
    )
    for key, value in outputs.items():
        if isinstance(value, list):
            for item in value:
                print(f"Wrote Pfam {key}: {item}")
        else:
            print(f"Wrote Pfam {key}: {value}")


def cmd_make_og_reps(args: argparse.Namespace) -> None:
    from orthoglmm.meta_families import write_og_representatives

    outputs = write_og_representatives(
        orthofinder=args.orthofinder,
        proteins=args.proteins,
        out=args.out,
        small_og_threshold=args.small_og_threshold,
        large_representatives=args.large_representatives,
        min_length=args.min_length,
    )
    print(f"Wrote OG representatives: {outputs['fasta']}")
    print(f"Wrote representative metadata: {outputs['metadata']}")
    print(f"Wrote missing protein report: {outputs['missing']}")


def cmd_build_og_links(args: argparse.Namespace) -> None:
    from orthoglmm.meta_families import run_mmseqs_build_links

    if args.engine != "mmseqs2":
        raise SystemExit(f"Unsupported OG-link engine: {args.engine}")
    out = run_mmseqs_build_links(
        og_reps=args.og_reps,
        out=args.out,
        mmseqs=args.mmseqs_bin,
        evalue_max=args.evalue,
        bitscore_min=args.bitscore,
        query_coverage_min=args.query_coverage,
        target_coverage_min=args.target_coverage,
        tmp_dir=args.tmp_dir,
    )
    print(f"Wrote OG links: {out}")


def cmd_cluster_og_links(args: argparse.Namespace) -> None:
    from orthoglmm.meta_families import run_mcl_cluster_links

    if args.engine != "mcl":
        raise SystemExit(f"Unsupported OG-link clustering engine: {args.engine}")
    out = run_mcl_cluster_links(
        links=args.links,
        out=args.out,
        mcl=args.mcl_bin,
        inflation=args.inflation,
        include_singletons=args.include_singletons,
        tmp_dir=args.tmp_dir,
    )
    print(f"Wrote OG meta-families: {out}")


def cmd_make_meta_features(args: argparse.Namespace) -> None:
    from orthoglmm.meta_families import make_meta_feature_matrices

    outputs = make_meta_feature_matrices(
        orthofinder=args.orthofinder,
        meta_families=args.meta_families,
        out=args.out,
        pfam_feature_summary=args.pfam_feature_summary,
        count_matrix=args.count_matrix,
        count_matrix_cache=args.count_matrix_cache,
        count_matrix_sep=args.count_matrix_sep,
        matrix_read_batch_size=args.matrix_read_batch_size,
    )
    for key, value in outputs.items():
        print(f"Wrote {key}: {value}")
