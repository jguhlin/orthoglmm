import argparse
import os
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from ete3 import Tree
from collections import Counter
import subprocess

# --- Simulation Configuration ---
EFFECT_SIZE = 2.5  # Strength of the association
PHYLO_SIGNAL = 0.6 # Heritability of the phenotype

def load_base_data(species_list_file, cov_matrix_file, species_tree_file):
    """Loads the basic phylogenetic data needed for simulation."""
    print("--- Loading Base Data for Simulation ---")
    species_list = np.loadtxt(species_list_file, dtype=str).tolist()
    P_reg = jnp.array(np.loadtxt(cov_matrix_file))
    species_tree = Tree(species_tree_file, format=1)
    print(f"Loaded {len(species_list)} species, covariance matrix, and species tree.")
    return species_list, P_reg, species_tree

def simulate_phenotype(species_list, P_reg, species_tree, rng_key, scenario):
    """Simulates a phenotype with a known phylogenetic association."""
    print(f"--- Simulating Phenotype for Scenario: {scenario} ---")
    n_species = len(species_list)
    
    affected_species = set()
    if scenario in ["presence_absence", "copy_number"]:
        # Find a reasonably sized clade to plant the effect on
        possible_nodes = [n for n in species_tree.traverse() if not n.is_leaf() and 10 < len(n.get_leaves()) < n_species * 0.5]
        if not possible_nodes:
            possible_nodes = [n for n in species_tree.traverse() if not n.is_leaf() and len(n.get_leaves()) > 1]
        
        target_node = np.random.choice(possible_nodes)
        affected_species = set(target_node.get_leaf_names())
        print(f"Planted trait on a single clade with {len(affected_species)} species.")
    elif scenario == "parallel_evolution":
        possible_nodes = [n for n in species_tree.traverse() if not n.is_leaf() and 10 < len(n.get_leaves()) < n_species * 0.3]
        if len(possible_nodes) < 2:
            possible_nodes = [n for n in species_tree.traverse() if not n.is_leaf() and len(n.get_leaves()) > 1]

        node1, node2 = np.random.choice(possible_nodes, 2, replace=False)
        affected_species1 = set(node1.get_leaf_names())
        affected_species2 = set(node2.get_leaf_names())
        affected_species = affected_species1.union(affected_species2)
        print(f"Planted trait on two clades with {len(affected_species1)} and {len(affected_species2)} species.")
    else: # negative_control
        print("No specific trait planted for negative control.")

    node_effect = jnp.array([1 if sp in affected_species else 0 for sp in species_list])
    
    key, subkey = jax.random.split(rng_key)
    phylo_noise = jax.random.multivariate_normal(subkey, mean=jnp.zeros(n_species), cov=PHYLO_SIGNAL * P_reg)
    
    linear_predictor = (node_effect * EFFECT_SIZE) + phylo_noise
    pheno_probs = jax.scipy.special.expit(linear_predictor)
    
    key, subkey = jax.random.split(key)
    y_phenotype = jax.random.bernoulli(subkey, p=pheno_probs)
    
    print(f"Simulated phenotype with {jnp.sum(y_phenotype)} positive cases.")
    return y_phenotype, affected_species

def simulate_gene_tree(species_list, associated_species, output_file, scenario, rng_key):
    """Simulates a gene tree based on the scenario."""
    print(f"--- Simulating Gene Tree for Scenario: {scenario} ---")
    
    present_species = []
    if scenario == "negative_control":
        key, subkey = jax.random.split(rng_key)
        present_species = list(np.random.choice(species_list, size=len(species_list) // 2, replace=False))
        print(f"Negative control: generated random gene tree with {len(present_species)} species.")
    else:
        present_species = list(associated_species)

    if not present_species:
        print("Warning: No species have the gene in this simulation. Creating an empty tree.")
        with open(output_file, 'w') as f:
            f.write("();")
        return output_file

    t = Tree()
    if scenario == "copy_number":
        leaf_names = []
        seed = int(jax.random.randint(rng_key, (), 0, 1_000_000))
        rng = np.random.default_rng(seed)
        for sp in species_list:
            if sp in associated_species:
                mean = 3.0
                dispersion = 1.0
                p = dispersion / (dispersion + mean)
                num_copies = rng.negative_binomial(dispersion, p) + 1
            else:
                mean = 0.5
                dispersion = 1.0
                p = dispersion / (dispersion + mean)
                num_copies = rng.negative_binomial(dispersion, p)
            for i in range(num_copies):
                leaf_names.append(f"{sp}_{i+1}")
        t.populate(len(leaf_names), names_library=leaf_names)
        print(f"Copy number scenario: created tree with {len(leaf_names)} total copies (overdispersed counts).")
    else:
        t.populate(len(present_species), names_library=present_species)
    
    t.write(outfile=output_file)
    print(f"Saved simulated gene tree to {output_file}")
    return output_file

def save_simulation_data(y_phenotype, species_list, phenotype_file):
    """Saves the simulated phenotype data to a CSV file."""
    df = pd.DataFrame({'Species': species_list, 'SimulatedPhenotype': y_phenotype})
    df.to_csv(phenotype_file, sep='\t', index=False)
    print(f"Saved simulated phenotype data to {phenotype_file}")

def run_pipeline(orthogroup_id, gene_tree_dir, phenotype_file):
    """Runs the analysis pipeline on the simulated data."""
    print("--- Running Analysis Pipeline on Simulated Data ---")
    command = [
        'python',
        '-m', 'orthoglmm.pipeline',  # invoke as module to satisfy relative imports
        '--orthogroup_id', orthogroup_id,
        '--gene_tree_dir', gene_tree_dir,
        '--phenotype_file', phenotype_file,
        '--phenotype_column', 'SimulatedPhenotype'
    ]
    
    try:
        process = subprocess.run(command, check=True, capture_output=True, text=True)
        print("\n--- PIPELINE OUTPUT ---")
        print(process.stdout)
        if process.stderr:
            print("Pipeline STDERR:")
            print(process.stderr)
        print("--- END PIPELINE OUTPUT ---")
    except subprocess.CalledProcessError as e:
        print(f"Error running pipeline for {orthogroup_id}")
        print(e.stdout)
        print(e.stderr)

def main():
    parser = argparse.ArgumentParser(description="Run a simulation to validate the pipeline.")
    parser.add_argument("--scenario", default="presence_absence", 
                        choices=["presence_absence", "copy_number", "parallel_evolution", "negative_control"],
                        help="The simulation scenario to run.")
    parser.add_argument("--sim_id", help="A unique ID for this simulation run.")
    parser.add_argument("--species_list", default="species_names_new.txt")
    parser.add_argument("--cov_matrix", default="covariance_matrix_new_regularized.txt")
    parser.add_argument("--species_tree", default="SpeciesTree.tre")
    
    args = parser.parse_args()
    
    sim_id = args.sim_id if args.sim_id else args.scenario

    # Create a directory for the simulation output
    sim_dir = f"./simulation_{sim_id}"
    os.makedirs(sim_dir, exist_ok=True)
    
    print(f"\n=== RUNNING SIMULATION: {sim_id} (Scenario: {args.scenario}) ===")

    # --- 1. Load base data ---
    species_list, P_reg, species_tree = load_base_data(
        args.species_list, args.cov_matrix, args.species_tree
    )
    
    # --- 2. Simulate phenotype ---
    rng_key = jax.random.PRNGKey(42)
    y_phenotype, affected_species = simulate_phenotype(species_list, P_reg, species_tree, rng_key, args.scenario)
    
    phenotype_output_file = os.path.join(sim_dir, "simulated_phenotype.csv")
    save_simulation_data(y_phenotype, species_list, phenotype_output_file)

    # --- 3. Simulate associated gene tree ---
    orthogroup_id = f"{sim_id}_orthogroup"
    gene_tree_output_file = os.path.join(sim_dir, f"{orthogroup_id}_tree.txt")
    simulate_gene_tree(species_list, affected_species, gene_tree_output_file, args.scenario, rng_key)
    
    # --- 4. Run pipeline ---
    run_pipeline(orthogroup_id, sim_dir, phenotype_output_file)
    
    print(f"\n=== SIMULATION {sim_id} COMPLETE ===")
    print(f"All simulation files are in the '{sim_dir}' directory.")
    print("Please inspect the pipeline output above to see if the planted association was recovered.")

if __name__ == "__main__":
    main()
