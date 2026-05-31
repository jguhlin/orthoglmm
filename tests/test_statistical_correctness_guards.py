import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = [
    path
    for path in [
        *REPO_ROOT.glob("orthoglmm/**/*.py"),
        *REPO_ROOT.glob("scripts/**/*.py"),
    ]
    if path.name != "__init__.py"
]


def _function_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def test_pvalue_fdr_and_storey_helpers_are_not_redefined_outside_statistics():
    forbidden = {
        "valid_p_mask",
        "_valid_p_mask",
        "_bh_qvals",
        "_storey_qvals",
        "storey_qvalues",
    }
    offenders = []
    for path in SOURCE_FILES:
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel == "orthoglmm/statistics.py":
            continue
        for name in sorted(_function_names(path) & forbidden):
            offenders.append(f"{rel}:{name}")

    assert offenders == []


def test_bare_exception_pass_is_not_used_in_statistical_output_modules():
    modules = [
        REPO_ROOT / "scripts" / "calibrate.py",
        REPO_ROOT / "orthoglmm" / "concat_results.py",
        REPO_ROOT / "orthoglmm" / "qq_plots.py",
    ]
    offenders = []
    for path in modules:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            if not (isinstance(node.type, ast.Name) and node.type.id == "Exception"):
                continue
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")

    assert offenders == []
