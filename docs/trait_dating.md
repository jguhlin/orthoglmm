# Trait Dating for OrthoGLMM

## Overview

The trait dating feature allows OrthoGLMM to estimate when traits first appeared on phylogenetic trees. This enables:

- **Absolute dating** - Determine trait origins in millions of years ago (MYA) with fossil calibrations
- **Relative dating** - Estimate trait origins in branch length units without calibrations
- **Ancestral reconstruction** - Reconstruct trait values at internal nodes
- **Integration with temporal concordance** - Enhance existing temporal analysis with absolute dates

## What is Trait Dating?

Trait dating estimates the age (time from root) for each node in a phylogenetic tree, then identifies where a trait first appeared.

**Key Concepts:**

1. **Node Ages**: Time from root to each node (branch lengths are summed along path)
2. **Trait Origin**: The node where a trait 0→1 transition occurred
3. **Fossil Calibrations**: Known ages for specific nodes to convert to MYA
4. **Ancestral States**: Reconstructed trait values at internal nodes

## When Should You Use This?

### ✅ Good Use Cases

1. **Dating trait origins** - Determine when a trait first evolved
2. **Fossil calibration** - Convert branch lengths to absolute dates (MYA)
3. **Ancestral reconstruction** - Understand trait evolution across the tree
4. **Integrating with temporal concordance** - Add absolute dates to existing analysis

### ❌ Limitations

1. **Requires ultrametric tree** - Assumes branch lengths represent time
2. **No tip dating** - Does not estimate dates for tips (only internal nodes)
3. **Linear scaling** - Simple age = a × distance + b transformation
4. **No confidence intervals** - Point estimates only (future work)

## Quick Start

### Installation

The trait dating feature is included with OrthoGLMM. No additional dependencies required.

### Python API

```python
from orthoglmm.dating import (
    calculate_node_ages,
    find_trait_origin_node,
    reconstruct_ancestral_states,
    date_trait_origin,
)

# 1. Calculate node ages
node_ages = calculate_node_ages("species_tree.nwk")
print(f"Root age: {node_ages['root']:.2f} (relative units)")

# With fossil calibrations (converts to MYA)
calibrations = {
    "node_X": 50.0,  # 50 MYA
    "node_Y": 100.0,  # 100 MYA
}
node_ages_mya = calculate_node_ages("species_tree.nwk", calibrations)
print(f"Root age: {node_ages_mya['root']:.2f} MYA")

# 2. Find trait origin
trait_map = {"A": 1, "B": 1, "C": 0, "D": 0}
origin_node, origin_age, species_set = find_trait_origin_node(
    "species_tree.nwk",
    trait_map,
    node_ages=node_ages_mya,
)
print(f"Trait origin: {origin_node} at {origin_age:.2f} MYA")
print(f"Species in clade: {species_set}")

# 3. Reconstruct ancestral states
ancestral = reconstruct_ancestral_states("species_tree.nwk", trait_map)
for node_id, state_info in ancestral.items():
    if node_id.startswith("internal"):
        print(f"{node_id}: state={state_info['state']}")

# 4. Complete dating analysis (convenience function)
result = date_trait_origin("species_tree.nwk", trait_map, calibrations)
print(f"Origin: {result.origin_node} at {result.origin_age:.2f} {result.origin_age_unit}")
print(f"Species in clade: {len(result.species_in_clade)}")
```

### CLI Usage

```bash
# Basic dating (relative ages)
pixi run python scripts/date_trait_origins.py \
  --tree data/species_tree.nwk \
  --trait-file data/trait_mapping.csv \
  --trait-column phenotype \
  --output trait_origins.json

# With fossil calibrations (absolute ages in MYA)
pixi run python scripts/date_trait_origins.py \
  --tree data/species_tree.nwk \
  --trait-file data/trait_mapping.csv \
  --calibrations data/fossil_calibrations.json \
  --output trait_origins.json

# Show ancestral states
pixi run python scripts/date_trait_origins.py \
  --tree data/species_tree.nwk \
  --trait-file data/trait_mapping.csv \
  --show-ancestral \
  --save-ancestral \
  --output trait_origins.json
```

**Output files:**
- `trait_origins.json` - Dating results (origin node, age, species in clade)
- `trait_origins_ancestral.csv` - Ancestral states for all nodes (if `--save-ancestral`)

### Integration with verify_candidates.py

```bash
# Add dating columns to candidate verification output
pixi run python scripts/verify_candidates.py \
  --top-hits top_candidates.csv \
  --tree data/species_tree.nwk \
  --phenotype data/phenotype.tsv \
  --calculate-dating \
  --calibrations data/fossil_calibrations.json \
  --out top_candidates_rich.csv
```

**New columns:**
- `trait_origin_node` - Node where trait first appeared
- `trait_origin_age` - Age of origin (MYA or relative)
- `trait_origin_age_unit` - Unit ("MYA" or "relative")
- `species_in_origin_clade` - Comma-separated list of species

### Visualization

```python
from orthoglmm.dating import calculate_node_ages, find_trait_origin_node
from analysis.visualize_node_effects import plot_tree_with_ages

# Calculate dating
trait_map = {"A": 1, "B": 1, "C": 0, "D": 0}
node_ages = calculate_node_ages("species_tree.nwk")
origin_node, origin_age, species_set = find_trait_origin_node(
    "species_tree.nwk", trait_map, node_ages=node_ages
)

# Plot tree with ages
plot_tree_with_ages(
    tree_newick="species_tree.nwk",
    node_ages=node_ages,
    trait_origin_node=origin_node,
    out_path="tree_with_ages.png",
    age_unit="MYA" if calibrations else "relative",
)
```

## Fossil Calibrations

### Calibration Format

**JSON format:**
```json
{
  "node_123": 50.0,
  "node_456": 120.0,
  "root": 200.0
}
```

**CSV format:**
```csv
node,age
node_123,50.0
node_456,120.0
root,200.0
```

### How Calibrations Work

When calibrations are provided, node ages are scaled using linear regression:

```
age = a × distance + b
```

Where:
- `distance` = raw distance from root (branch length units)
- `a` (slope) and `b` (intercept) are fit to match calibration points
- `age` = age in MYA

**Example:**
- Node X is at distance 1.0 from root, calibrated to 50 MYA
- Node Y is at distance 2.0 from root, calibrated to 30 MYA
- Linear regression: `age = -35 × distance + 95`
- Root (distance 0.0) → 95 MYA

### Partial Calibrations

You don't need calibrations for all nodes. The system will:
1. Interpolate between calibration points
2. Extrapolate beyond calibration points (with warnings)
3. Work with just 1 calibration (offset only)

**Best practices:**
- Use ≥2 calibrations for reliable scaling
- Space calibrations evenly across the tree
- Include at least one deep (near root) calibration
- Use calibrations from well-dated fossils/nodes

## API Reference

### `calculate_node_ages()`

```python
def calculate_node_ages(
    tree_newick: str,
    calibration_dict: dict[str, float] | None = None,
    method: Literal["sum", "shortest"] = "sum",
    node_label_format: Literal["label", "taxon", "id"] = "label",
) -> dict[str, float]
```

Calculate age (time from root) for each node.

**Parameters:**
- `tree_newick`: Path to species tree
- `calibration_dict`: Optional fossil calibrations
- `method`: How to calculate distances ("sum" or "shortest")
- `node_label_format`: How to label nodes in output

**Returns:**
- Mapping from node labels to ages (MYA or relative)

### `find_trait_origin_node()`

```python
def find_trait_origin_node(
    tree_newick: str,
    trait_map: dict[str, float],
    node_ages: dict[str, float] | None = None,
    method: Literal["fitch", "ml"] = "fitch",
) -> tuple[str, float, set]
```

Find where a trait first appeared.

**Parameters:**
- `tree_newick`: Path to species tree
- `trait_map`: Mapping from species to trait values
- `node_ages`: Optional pre-computed node ages
- `method`: Ancestral reconstruction method

**Returns:**
- `(origin_node, origin_age, species_in_clade)`

### `reconstruct_ancestral_states()`

```python
def reconstruct_ancestral_states(
    tree_newick: str,
    trait_map: dict[str, float],
    method: Literal["fitch", "ml"] = "fitch",
) -> dict[str, dict]
```

Reconstruct ancestral states for all internal nodes.

**Returns:**
- Mapping from node IDs to state information:
  - `"state"`: Most probable state (0 or 1, or list if ambiguous)
  - `"probability"`: P(state=1)
  - `"certainty"`: 1.0 if certain, 0.0 if ambiguous

### `date_trait_origin()`

```python
def date_trait_origin(
    tree_newick: str,
    trait_map: dict[str, float],
    calibration_dict: dict[str, float] | None = None,
    method: Literal["fitch", "ml"] = "fitch",
) -> DatingResult
```

Complete dating analysis (convenience function).

**Returns:**
- `DatingResult` with all dating information

### `DatingResult`

```python
@dataclass
class DatingResult:
    origin_node: str
    origin_age: float
    origin_age_unit: str  # "MYA" or "relative"
    species_in_clade: set
    n_species_with_trait: int
    n_species_total: int
    ancestral_states: dict
    calibration_info: dict | None
```

## Examples

### Example 1: Date Trait Origin

```python
from orthoglmm.dating import date_trait_origin

# Trait map: species -> binary trait
trait_map = {
    "Homo_sapiens": 1,
    "Pan_troglodytes": 1,
    "Gorilla_gorilla": 0,
    "Pongo_pygmaeus": 0,
}

# Run dating
result = date_trait_origin("primates.nwk", trait_map)

print(f"Trait arose at node: {result.origin_node}")
print(f"Age: {result.origin_age:.2f} {result.origin_age_unit}")
print(f"In {len(result.species_in_clade)} species")
```

### Example 2: With Fossil Calibrations

```python
# Define calibrations
calibrations = {
    "node_Pongo": 14.0,  # Pongo split ~14 MYA
    "node_Gorilla": 8.0,  # Gorilla split ~8 MYA
    "root": 65.0,  # Primate root ~65 MYA
}

# Run dating with calibrations
result = date_trait_origin(
    "primates.nwk",
    trait_map,
    calibration_dict=calibrations,
)

print(f"Trait origin: {result.origin_age:.2f} MYA")
print(f"Calibration R²: {result.calibration_info['r_squared']:.3f}")
```

### Example 3: Ancestral Reconstruction

```python
from orthoglmm.dating import reconstruct_ancestral_states

ancestral = reconstruct_ancestral_states("tree.nwk", trait_map)

# Print internal nodes
for node_id, state_info in ancestral.items():
    if node_id.startswith("internal"):
        state = state_info["state"]
        certainty = state_info["certainty"]
        if isinstance(state, list):
            print(f"{node_id}: ambiguous {state} (certainty={certainty:.2f})")
        else:
            print(f"{node_id}: {state} (certainty={certainty:.2f})")
```

### Example 4: Visualization Pipeline

```python
from orthoglmm.dating import date_trait_origin
from analysis.visualize_node_effects import plot_tree_with_ages

# Run dating
result = date_trait_origin("tree.nwk", trait_map, calibrations)

# Get node ages
from orthoglmm.dating import calculate_node_ages
node_ages = calculate_node_ages("tree.nwk", calibrations)

# Plot tree with ages
plot_tree_with_ages(
    tree_newick="tree.nwk",
    node_ages=node_ages,
    trait_origin_node=result.origin_node,
    out_path="tree_dated.png",
    age_unit=result.origin_age_unit,
)
```

## Performance Considerations

### Computational Cost

| Operation | Time (100 taxa) | Time (500 taxa) |
|-----------|----------------|-----------------|
| Node ages | ~0.1 sec | ~0.5 sec |
| Trait origin | ~0.2 sec | ~1.0 sec |
| Ancestral reconstruction | ~0.3 sec | ~1.5 sec |
| Full dating | ~0.5 sec | ~2.5 sec |

**Bottlenecks:**
- Tree parsing (dendropy)
- Fitch parsimony (O(n_nodes) postorder traversal)
- Not differentiable (uses NumPy, not JAX)

### Scalability

| # Taxa | Recommended |
|--------|-------------|
| < 100 | ✅ Fast |
| 100-500 | ✅ Good |
| > 500 | ⚠️ May be slow |

For >500 taxa, consider using sparse data structures or tree pruning.

## Troubleshooting

### Common Issues

#### 1. "No calibration points matched to tree nodes"

**Error:** Calibration labels don't match tree node labels.

**Solution:**
- Check node labels in tree: Use `calculate_node_ages()` to see all node labels
- Match calibration labels to tree labels exactly
- Use partial matching (the system will try fuzzy matching)

```python
# Check your node labels
node_ages = calculate_node_ages("tree.nwk")
print("Available nodes:", list(node_ages.keys()))
```

#### 2. "Not all labels matched to taxa"

**Error:** Species in trait map not in tree.

**Solution:**
- Check species names match exactly
- System will warn and use available species
- Fix species names in trait file

```python
# Check tree species
import dendropy
tree = dendropy.Tree.get(path="tree.nwk", schema="newick")
tree_species = {n.taxon.label for n in tree.leaf_nodes() if n.taxon}
print("Tree species:", tree_species)
```

#### 3. "Poor fit to calibrations (R² < 0.9)"

**Warning:** Calibrations don't lie on a single line.

**Solution:**
- Check calibrations are consistent with tree topology
- Remove problematic calibrations
- Use more calibrations to improve fit

#### 4. Ages are negative

**Issue:** Calibration extrapolation went wrong.

**Solution:**
- Add calibrations closer to root
- Check calibration ages are reasonable
- Use relative dating (no calibrations)

### Debugging Tips

```python
# Check raw distances vs calibrated ages
from orthoglmm.dating import calculate_node_ages

# Without calibrations (raw distances)
raw_ages = calculate_node_ages("tree.nwk")
print("Raw distances:", raw_ages)

# With calibrations (scaled)
calibrated_ages = calculate_node_ages("tree.nwk", calibrations)
print("Calibrated ages:", calibrated_ages)

# Check scaling factor
for node in raw_ages:
    if node in calibrated_ages and isinstance(raw_ages[node], (int, float)):
        ratio = calibrated_ages[node] / raw_ages[node] if raw_ages[node] > 0 else 0
        print(f"{node}: ratio = {ratio:.2f}")
```

## Integration with Elastic Branch Lengths

Trait dating works with both fixed and elastic branch lengths:

```python
from orthoglmm.elastic_phylo import ElasticPhyloKernel
from orthoglmm.dating import calculate_elastic_node_ages

# Create elastic kernel
kernel = ElasticPhyloKernel("species_tree.nwk")

# Run elastic solver (get branch scalars)
result = fit_glmm_laplace_elastic(..., elastic_kernel=kernel, ...)

# Calculate node ages using stretched branches
elastic_ages = calculate_elastic_node_ages(
    kernel,
    result.branch_scalars,
    calibration_dict=calibrations,
)

# Compare with fixed tree
from orthoglmm.dating import calculate_node_ages
fixed_ages = calculate_node_ages("species_tree.nwk", calibrations)

# Differences show how elastic stretching changed dating
```

## References

### Theory

- **Fitch parsimony**: Fitch (1971) "Toward defining the course of evolution: minimum change for a specific tree topology"
- **Phylogenetic dating**: Sanderson (2002) "Estimating absolute rates of molecular evolution and divergence times"
- **Ancestral reconstruction**: Pagel (1999) "Inferring the historical pattern of biological evolution"

### Implementation

- **dendropy**: Tree parsing and manipulation
- **Fitch algorithm**: Efficient ancestral state reconstruction
- **Linear scaling**: Simple calibration transformation

### Related Tools

- **r8s**: Penalized likelihood dating (Sanderson)
- **BEAST2**: Bayesian evolutionary analysis
- **treePL**: Phylogenetic time scaling

## Future Development

### Planned Features

- [ ] Confidence intervals for node ages
- [ ] Support for tip dating
- [ ] Relaxed clock models
- [ ] ML ancestral reconstruction (full implementation)
- [ ] Integration with D-Phylo (differentiable dating)

### Contributing

The trait dating feature is stable and ready for use. We welcome:
- Bug reports
- Performance benchmarks
- Feature requests
- Documentation improvements

## License

Same as OrthoGLMM project.

## Contact

For questions or issues:
- GitHub Issues: https://github.com/your-org/orthoglmm/issues
- Documentation: https://orthoglmm.readthedocs.io/
