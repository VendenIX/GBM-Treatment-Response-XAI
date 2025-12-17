import sys 
import os 
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), ('..'))))
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), ('../../'))))

import torch
import torch.nn as nn
import seaborn as sns 
import numpy as np
from tqdm import tqdm
import random
from typing import List, Dict, Tuple, Optional, Any
import pandas as pd 
from src.utils.rendering import format_layer_name, map_layer_to_stage_and_block, is_residual_layer, get_resnet_layers
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import re

# --- 2. Activation Patching Engine ---
class ActivationPatcher:
    """
    Handles the mechanics of Causal Tracing (Intervention).
    It extracts activations from a source image and injects them into a target image
    at a specific layer during the forward pass.
    """
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
        self.model.to(self.device)
        self.model.eval()
        
        # Buffers
        self._saved_activations: Dict[str, torch.Tensor] = {}
        self._activations_to_patch: Dict[str, torch.Tensor] = {}

    def _save_activation_hook(self, layer_name: str):
        """Hook to capture output. IMPORTANT: No GAP here, we keep spatial dims."""
        def hook(module, input, output):
            # We detach and clone to store the tensor safely
            self._saved_activations[layer_name] = output.detach().clone()
        return hook

    def _patch_activation_hook(self, layer_name: str):
        """Hook to perform the surgery (replace output)."""
        def hook(module, input, output):
            if layer_name in self._activations_to_patch:
                # We replace the current calculation with the donor activation
                return self._activations_to_patch[layer_name]
            return output
        return hook

    def get_activations(self, input_tensor: torch.Tensor, target_layer_name: str) -> torch.Tensor:
        """Forward pass to extract activations from the Donor."""
        try:
            target_layer = dict(self.model.named_modules())[target_layer_name]
        except KeyError:
            # Fallback for data parallel or wrapped models
            target_layer = dict(self.model.module.named_modules())[target_layer_name]

        self._saved_activations.clear()
        handle = target_layer.register_forward_hook(self._save_activation_hook(target_layer_name))
        
        with torch.no_grad():
            _ = self.model(input_tensor)
            
        handle.remove()
        return self._saved_activations[target_layer_name]

    def run_patched(self, base_input: torch.Tensor, donor_activation: torch.Tensor, target_layer_name: str):
        """Forward pass with intervention."""
        self._activations_to_patch.clear()
        self._activations_to_patch[target_layer_name] = donor_activation.to(self.device)
        
        try:
            target_layer = dict(self.model.named_modules())[target_layer_name]
        except KeyError:
            target_layer = dict(self.model.module.named_modules())[target_layer_name]

        handle = target_layer.register_forward_hook(self._patch_activation_hook(target_layer_name))
        
        with torch.no_grad():
            logits = self.model(base_input)
            
        handle.remove()
        self._activations_to_patch.clear()
        return logits

def run_average_patching(
    model: nn.Module,
    dataset: Any,
    correct_indices_class_0: List[int], # e.g., Short Survival
    correct_indices_class_1: List[int], # e.g., Long Survival
    target_layers: List[str],
    num_pairs: int = 100,
    device_name: str = "cuda"
) -> pd.DataFrame:
    
    device = torch.device(device_name)
    patcher = ActivationPatcher(model, device)
    
    # Store results
    results = {layer: {'diffs_0_into_1': [], 'diffs_1_into_0': []} for layer in target_layers}
    
    print(f"Running Causal Tracing on {len(target_layers)} layers with {num_pairs} pairs...")
    
    for _ in tqdm(range(num_pairs), desc="Patching Pairs"):
        # 1. Sample a clean pair (TP and TN)
        idx0 = random.choice(correct_indices_class_0)
        idx1 = random.choice(correct_indices_class_1)
        
        img0 = dataset[idx0]["preMRI"].unsqueeze(0).to(device) # Class 0
        img1 = dataset[idx1]["preMRI"].unsqueeze(0).to(device) # Class 1
        
        # 2. Get Baseline Probabilities (e.g., prob of class 1)
        with torch.no_grad():
            base_prob_img0 = torch.sigmoid(model(img0)).item() # Should be low (close to 0)
            base_prob_img1 = torch.sigmoid(model(img1)).item() # Should be high (close to 1)

        # 3. Iterate Layers
        for layer in target_layers:
            # --- Exp A: Inject Class 1 (Donor) into Class 0 (Receiver) ---
            # Hypothesis: If layer contains "Survival" concept, prob should INCREASE
            act_1 = patcher.get_activations(img1, layer)
            logits_patched = patcher.run_patched(img0, act_1, layer)
            prob_patched = torch.sigmoid(logits_patched).item()
            results[layer]['diffs_1_into_0'].append(prob_patched - base_prob_img0)
            
            # --- Exp B: Inject Class 0 (Donor) into Class 1 (Receiver) ---
            # Hypothesis: If layer contains "Survival" concept, prob should DECREASE
            act_0 = patcher.get_activations(img0, layer)
            logits_patched = patcher.run_patched(img1, act_0, layer)
            prob_patched = torch.sigmoid(logits_patched).item()
            results[layer]['diffs_0_into_1'].append(prob_patched - base_prob_img1)

    # Format Dataframe
    final_data = []
    for layer in target_layers:
        d1 = results[layer]['diffs_1_into_0']
        d2 = results[layer]['diffs_0_into_1']
        final_data.append({
            'layer': layer,
            'mean_effect_1_into_0': np.mean(d1), # Expect Positive
            'std_effect_1_into_0': np.std(d1),
            'mean_effect_0_into_1': np.mean(d2), # Expect Negative
            'std_effect_0_into_1': np.std(d2)
        })
        
    return pd.DataFrame(final_data)


def plot_causal_tracing(df, output_dir):
    """
    Visualizes Causal Tracing results using the same aesthetic as the Linear Probing plot.
    Adds highlights for Projection Residual Blocks.
    """

    # Prepare Data
    df = df.copy()
    df['display_name'] = df["layer"].str.replace("model.", "", regex=False)
    df['x_pos'] = range(len(df))

    # --- Logique pour identifier les blocs de projection ---
    def is_projection_block(name):
        # Regex pour trouver 'stages.X.0'
        # On cherche le motif ".0" suivi d'un point ou de la fin de chaine
        # est ce que on met le stem en projection ? a check plus tard
        return bool(re.search(r"stages\.\d+\.0(\.|$)", name))

    df['is_projection'] = df['layer'].apply(is_projection_block)

    def get_stage(name):
        if "stem" in name: return "Stem"
        if "stages.0" in name: return "Stage 0"
        if "stages.1" in name: return "Stage 1"
        if "stages.2" in name: return "Stage 2"
        if "stages.3" in name: return "Stage 3"
        if "final_conv" in name: return "Final Conv"
        return "Unknown"

    df['stage'] = df['layer'].apply(get_stage)

    # Setup Plot
    sns.set_theme(style="white", context="paper", font_scale=1.5)
    fig, ax = plt.subplots(figsize=(24, 12))

    # --- Background Stages ---
    stage_colors = {
        "Stem": "#ffffff",
        "Stage 0": "#ffffff",
        "Stage 1": "#ffffff",
        "Stage 2": "#ffffff",
        "Stage 3": "#ffffff",
        "Final Conv": "#ffffff"
    }

    unique_stages = df['stage'].unique()
    stage_boundaries = []
    
    # Dynamic Y limits
    y_min = min(df['mean_effect_0_into_1'].min(), df['mean_effect_1_into_0'].min()) - 0.05
    y_max = max(df['mean_effect_0_into_1'].max(), df['mean_effect_1_into_0'].max()) + 0.05

    for stage_name in unique_stages:
        stage_df = df[df['stage'] == stage_name]
        if stage_df.empty: continue
        
        start_pos = stage_df['x_pos'].min() - 0.5
        end_pos = stage_df['x_pos'].max() + 0.5
        color = stage_colors.get(stage_name, "#ffffff")
        
        # Color span
        ax.axvspan(start_pos, end_pos, facecolor=color, alpha=0.5, zorder=0)
        
        # Label
        mid_point = (start_pos + end_pos) / 2
        ax.text(mid_point, y_max, stage_name, ha='center', va='bottom', 
                fontsize=16, fontweight='bold', color='#444444')
        
        if end_pos < df['x_pos'].max():
            stage_boundaries.append(end_pos)

    # Boundaries
    for x_bound in stage_boundaries:
        ax.axvline(x=x_bound, color='black', linestyle='-', linewidth=1.5, alpha=0.3, zorder=1)
    
    # Layer grid
    for x_layer in df['x_pos']:
        ax.axvline(x=x_layer, color='gray', linestyle=':', linewidth=0.8, alpha=0.3, zorder=1)

    # --- Plotting Traces ---
    
    # Trace 1: Injecting Class 1 (Long) into Class 0 (Short) -> Expect Prob Increase (Positive)
    line1 = ax.plot(df['x_pos'], df['mean_effect_1_into_0'], marker='^', markersize=10, linestyle='-', 
                    color='#d62728', linewidth=4, label='Patching Long Survival into Short (Effect on Prob)', zorder=10)
    
    # Fill variance
    ax.fill_between(df['x_pos'], 
                    df['mean_effect_1_into_0'] - df['std_effect_1_into_0'], 
                    df['mean_effect_1_into_0'] + df['std_effect_1_into_0'], 
                    color='#d62728', alpha=0.15, zorder=9)

    # Trace 2: Injecting Class 0 (Short) into Class 1 (Long) -> Expect Prob Decrease (Negative)
    line2 = ax.plot(df['x_pos'], df['mean_effect_0_into_1'], marker='v', markersize=10, linestyle='--', 
                    color='#1f77b4', linewidth=4, label='Patching Short Survival into Long (Effect on Prob)', zorder=10)

    # Fill variance
    ax.fill_between(df['x_pos'], 
                    df['mean_effect_0_into_1'] - df['std_effect_0_into_1'], 
                    df['mean_effect_0_into_1'] + df['std_effect_0_into_1'], 
                    color='#1f77b4', alpha=0.15, zorder=9)

    # --- Mettre en évidence les blocs de projection ---
    proj_df = df[df['is_projection']]
    
    if not proj_df.empty:
        # On trace un cercle noir vide autour des points concernés
        # Pour la courbe rouge
        scatter_proj = ax.scatter(proj_df['x_pos'], proj_df['mean_effect_1_into_0'], 
                   s=400, facecolors='none', edgecolors='black', linewidth=2.5, 
                   zorder=12, label='_nolegend_') # _nolegend_ car on ajoute une entrée manuelle plus bas
        
        # Pour la courbe bleue
        ax.scatter(proj_df['x_pos'], proj_df['mean_effect_0_into_1'], 
                   s=400, facecolors='none', edgecolors='black', linewidth=2.5, 
                   zorder=12)

    ax.axhline(0, color='black', linestyle='-', linewidth=1.5, zorder=5)
    
    ax.set_xlim(df['x_pos'].min() - 0.5, df['x_pos'].max() + 0.5)
    ax.set_ylim(y_min, y_max * 1.1) 
    
    ax.set_xticks(df['x_pos'])
    ax.set_xticklabels(df['display_name'], rotation=45, ha='right', fontsize=13)
    
    ax.set_ylabel("Causal Effect (Change in Probability)", fontweight='bold', fontsize=16)
    ax.set_xlabel("Network Depth (Layer)", fontweight='bold', fontsize=16)
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    
    if not proj_df.empty:
        projection_marker = Line2D([0], [0], marker='o', color='w', label='Projection Block (Downsampling/Features)',
                                  markerfacecolor='none', markeredgecolor='black', markersize=15, markeredgewidth=2)
        lines.append(projection_marker)
        labels.append(projection_marker.get_label())

    ax.legend(lines, labels, loc='lower center', frameon=True, fancybox=True, 
              shadow=True, framealpha=0.95, fontsize=14, borderpad=1)

    #plt.title("Causal Tracing: Mechanism Localization via Activation Patching", fontsize=22, pad=40, weight='bold')
    plt.tight_layout()

    plt.savefig(output_dir, dpi=300, bbox_inches='tight')
    plt.show()