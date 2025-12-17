import sys 
import os 
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), ('..'))))
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), ('../../'))))

from typing import Tuple
import pandas as pd 
import seaborn as sns 
from typing import List, Tuple, Dict, Optional, Any 
import numpy as np 
import matplotlib.pyplot as plt
from src.utils.segmentation import get_top_5_percent_brightness_mask_2d
from src.utils.normalize import normalize_to_uint8
import cv2
import torch 
import torch.nn as nn
from typing import List, Dict, Literal

def format_layer_name(name: str) -> str:
    """
    Nettoie le nom de la couche en retirant le préfixe 'model.' 
    et le suffixe '.conv' (uniquement s'il est à la fin).
    """
    # Retirer le préfixe 'model.'
    if name.startswith('model.'):
        name = name[len('model.'):]
        
    # Retirer le suffixe '.conv' s'il existe à la fin
    if name.endswith('.conv'):
        name = name[:-5] # Retire les 5 derniers caractères ('.conv')
        
    return name

def map_layer_to_stage_and_block(layer_name: str) -> Tuple[str, str]:
    parts = layer_name.split('.')
    if "stem" in parts:
        return "Stem", "Stem"
    elif "stages" in parts:
        stage_num = parts[parts.index("stages") + 1]
        block_id = ".".join(parts[parts.index("stages"):parts.index("stages") + 3])
        return f"Stage {stage_num}", block_id
    elif "final_conv" in parts:
        return "Final Conv", "Final Conv"
    return "Unknown", "Unknown"

def map_layer_to_stage(layer_name: str) -> str:
    """Maps a technical layer name to a human-readable stage name."""
    raw_name = layer_name.split('(')[0]
    parts = raw_name.split('.')
    if "stem" in parts: return "Stem"
    if "stages" in parts:
        try:
            return f"Stage {parts[parts.index('stages') + 1]}"
        except (ValueError, IndexError):
            return "Unknown Stage"
    if "final_conv" in parts: return "Final Conv"
    return "Final Layers"

def add_stage_info(df: pd.DataFrame) -> pd.DataFrame:
    """Adds a 'Stage' column to the DataFrame."""
    if 'Layer' in df.columns:
        df['Stage'] = df['Layer'].apply(map_layer_to_stage)
    return df

def is_residual_layer(layer_name: str) -> bool:
    return "shortcut" in layer_name

def format_p_value_annotation(p_value: float, comparison: str, alpha: float) -> str:
    """
    Crée une chaîne d'annotation pour les p-valeurs en utilisant des seuils conventionnels,
    après avoir vérifié la significativité par rapport à l'alpha corrigé.
    """
    # Vérifier si le résultat est significatif en utilisant le seuil corrigé
    if p_value >= alpha:
        return "" # Si non-significatif, ne rien afficher pour ne pas surcharger le graphique


    # Si c'est significatif, déterminer le nombre d'étoiles
    stars = ''
    if p_value < 0.001:
        stars = '***'
    elif p_value < 0.01:
        stars = '**'
    else: # Ici, on sait que p_value < alpha (qui est 0.025) et >= 0.01
        stars = '*'

    return f"{comparison}: {stars}"

def save_ablation_visualizations(
    sample_data_cpu: Dict[str, torch.Tensor],
    patient_id: str,
    save_dir: str = "../outputs/4_ablation_study/patients_viz_debug"
) -> None:
    """
    saves 2d slices of the 7 ablation conditions for one patient,
    individually, with radiological view (transposed).
    
    this version assumes all input tensors in sample_data_cpu are
    already 2d (or 1-channel-2d) slices, e.g., [h, w] or [1, h, w].
    """
    print(f"--- Saving ablation visualizations for patient {patient_id} ---")
    os.makedirs(save_dir, exist_ok=True)

    # --- get the 2d original image (no slice selection) ---
    original_image_tensor = sample_data_cpu['preMRI'].squeeze() # get [h, w]

    if original_image_tensor.dim() != 2:
        print(f"error: expected 2d tensor (e.g., [512, 512]) after squeeze, ")
        print(f"       but got {original_image_tensor.dim()} dims ")
        print(f"       with shape {original_image_tensor.shape}.")
        return
    
    original_slice_np = original_image_tensor.cpu().numpy()
    vmin, vmax = original_slice_np.min(), original_slice_np.max()
    
    # --- get 2d masks (no slice selection) ---
    # .squeeze() handles if the mask is [1, h, w] or [h, w]
    gtv_slice_mask = sample_data_cpu['GTV'].squeeze().cpu().numpy() > 0
    brain_slice_mask = sample_data_cpu['Brain'].squeeze().cpu().numpy() > 0
    enh_slice_mask = sample_data_cpu['Enhancement'].squeeze().cpu().numpy() > 0
    necro_slice_mask = sample_data_cpu['Necrosis'].squeeze().cpu().numpy() > 0
    
    # --- handle the top 5% mask (adapting for 2d) ---
    # add batch/channel dims [1, 1, h, w] to fit the 2d mask function
    img_for_mask_func = original_image_tensor.unsqueeze(0).unsqueeze(0)
    
    top_5_mask_tensor = get_top_5_percent_brightness_mask_2d(
        img_for_mask_func
    )
    # squeeze b/c dims back out -> [h, w]
    top_5_slice_mask = top_5_mask_tensor.squeeze().cpu().numpy() > 0 

    # --- build the conditions dictionary (all inputs are 2d numpy) ---
    conditions = {
        "Image Full": original_slice_np,
        "Image No GTV": original_slice_np * ~gtv_slice_mask,
        "Image No Skull": original_slice_np * brain_slice_mask,
        "Image No GTV & No Skull": original_slice_np * brain_slice_mask * ~gtv_slice_mask,
        "Image No Enhancement": original_slice_np * ~enh_slice_mask,
        "Image No Necrosis": original_slice_np * ~necro_slice_mask,
        "Image No 5% Brightest": original_slice_np * ~top_5_slice_mask
    }

    # --- loop, create figure, transpose, save, and close ---
    for title, img_slice_np in conditions.items():
        
        # apply transposition for radiological view
        img_transposed = img_slice_np.T 
        
        plt.figure(figsize=(6, 6))
        plt.imshow(img_transposed, cmap='gray', vmin=vmin, vmax=vmax)
        
        # removed slice index from title
        plt.title(f"{title} - Patient {patient_id}", fontsize=12)
        plt.axis('off')
        
        # create clean filename and save
        clean_name = title.replace(" ", "_").replace("&", "and").replace("%", "pct")
        
        # removed slice index from filename
        filename = f"patient_{patient_id}_{clean_name}.png"
        filepath = os.path.join(save_dir, filename)
        
        plt.tight_layout()
        plt.savefig(filepath, bbox_inches='tight')
        plt.show() # close figure to free memory

    print(f"✅ saved 7 ablation visualizations for patient {patient_id} to {save_dir}")

def plot_score_distributions(results, sorted_conditions, optimal_thresholds, 
                             fixed_threshold=0.6, save_dir="../outputs/4_ablation_study/ablation_distributions"):
    """
    plots the probability score distribution for each class (0 and 1)
    for each ablation condition, saving each as a separate file.
    """
    print(f"\n--- 📈 Generating and Saving Score Distribution Plots ---")

    os.makedirs(save_dir, exist_ok=True)
    print(f"   ... saving individual plots to: {save_dir}/")

    palette = {
        "Negative (Class 0)": "royalblue",
        "Positive (Class 1)": "red"
    }

    # creating one new figure per loop
    for i, (cond_name, auroc) in enumerate(sorted_conditions):
        
        # --- create a new, single figure for this condition ---
        plt.figure(figsize=(10, 7))
        ax = plt.gca() # get the current axis

        data = results[cond_name]
        
        df = pd.DataFrame({
            'score': data['probs'],
            'Class': ['Positive (Class 1)' if l == 1 else 'Negative (Class 0)' 
                      for l in data['labels']]
        })

        optimal_threshold = optimal_thresholds[cond_name]

        sns.kdeplot(data=df, x='score', hue='Class', fill=True, 
                    common_norm=False, ax=ax, palette=palette, 
                    alpha=0.5, hue_order=list(palette.keys()))
        
        ax.axvline(fixed_threshold, color='black', linestyle='--', lw=2, 
                   label=f'Fixed Threshold = {fixed_threshold}')
        ax.axvline(optimal_threshold, color='green', linestyle='-', lw=2.5, 
                   label=f'Optimal Threshold = {optimal_threshold:.2f}')
        
        ax.set_title(f"{i+1}. {cond_name}\n(AUC = {auroc:.3f})", fontsize=16)
        ax.set_xlabel("Probability Score", fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        
        ax.legend(fontsize="medium")
        ax.grid(True, linestyle='--', alpha=0.5)

        clean_name = cond_name.replace(" ", "_").replace("&", "and") \
                              .replace("%", "pct").replace("/", "_")
        
        filename = f"dist_{i+1:02d}_{clean_name}.png" 
        filepath = os.path.join(save_dir, filename)
        
        plt.tight_layout() 
        plt.savefig(filepath)

        plt.show()

    print(f"✅ all {len(sorted_conditions)} distribution plots saved.")

def get_resnet_layers(model):
    """
    Identifie les couches clés : Stem, Blocks, Final.
    Version corrigée pour attraper les conteneurs parents.
    """
    layers = []
    
    # Stem (La sortie du bloc complet 'stem')
    # Cela correspond à l'entrée du premier bloc résiduel
    layers.append("model.stem.conv1")
    layers.append("model.stem.conv2")
    layers.append("model.stem.conv3")
    layers.append("model.stem.conv4") 
    
    # Stages (Les blocs résiduels)
    # model.stages est un nn.Sequential contenant des nn.Sequential
    for stage_idx, stage in enumerate(model.model.stages):
        for block_idx, block in enumerate(stage):
            # On sonde la sortie de chaque BottleneckBlock
            layer_name = f"model.stages.{stage_idx}.{block_idx}"
            layers.append(layer_name)
            
    # Final Conv (La sortie avant le pooling)
    layers.append("model.final_conv")


    """ 
    WARNING : IT WILL RETURN F(X) + X (  RESIDUAL STREAM)

    ['model.stem.conv1',
    'model.stem.conv2',
    'model.stem.conv3', <--- conv
    'model.stem.conv4',
    'model.stages.0.0',
    'model.stages.0.1', < --- bloc
    'model.stages.1.0',
    'model.stages.1.1',
    'model.stages.1.2',
    'model.stages.1.3',              <-------------- F(X) + X (bloc act, output level)  = GLOBAL CONTRIBUTION OF THE RESIDUAL BLOCK
    'model.stages.2.0',
    'model.stages.2.1',
    'model.stages.2.2',
    'model.stages.2.3',
    'model.stages.2.4',
    'model.stages.2.5',
    'model.stages.3.0',
    'model.stages.3.1',
    'model.stages.3.2',
    'model.stages.3.3',
    'model.final_conv']
    """
    
    return layers

def get_resnet_layers_for_patching(model):
    """
    Cible spécifiquement les flux RÉSIDUELS pour le patching.
    Contrairement au Linear Probing, on ne veut pas l'état global (skip connection),
    mais ce que le bloc AJOUTE au calcul.
    """
    layers = []
    
    # Stem (Ici on prend la sortie complète car c'est le début)
    # Note: Dans ton architecture ByobNet, le stem est une série de convs
    layers.append("model.stem.conv1")
    layers.append("model.stem.conv2")
    layers.append("model.stem.conv3")
    layers.append("model.stem.conv4")
    
    # 2. Stages (Les blocs résiduels)
    if hasattr(model, 'model'):
        # Cas où BinaryModel wrap le vrai modèle
        stages = model.model.stages
        prefix = "model.stages"
    else:
        stages = model.stages
        prefix = "stages"

    for stage_idx, stage in enumerate(stages):
        for block_idx, block in enumerate(stage):
            # ASTUCE CLEF : On regarde l'architecture de ton BottleneckBlock
            # La dernière conv qui porte l'info calculée est 'conv3_1x1'
            # On patche le ConvNormAct complet (qui inclut conv + bn + silu)
            layer_name = f"{prefix}.{stage_idx}.{block_idx}.conv3_1x1"
            layers.append(layer_name)

    # Final Conv
    layers.append("model.final_conv")


    """
    WARNING : IT WILL RETURN F(X)    BUT NOT F(X) + X ( NO RESIDUAL STREAM)

    ['model.stem.conv1',
    'model.stem.conv2', < --- conv 
    'model.stem.conv3',
    'model.stem.conv4',
    'model.stages.0.0.conv3_1x1',         <--- conv
    'model.stages.0.1.conv3_1x1',
    'model.stages.1.0.conv3_1x1',
    'model.stages.1.1.conv3_1x1',             F(X) ( CONV  act, output level)  = LOCAL CONTRIBUTION OF OUTPUT CONV
    'model.stages.1.2.conv3_1x1',
    'model.stages.1.3.conv3_1x1',
    'model.stages.2.0.conv3_1x1',
    'model.stages.2.1.conv3_1x1',
    'model.stages.2.2.conv3_1x1',
    'model.stages.2.3.conv3_1x1',
    'model.stages.2.4.conv3_1x1',
    'model.stages.2.5.conv3_1x1',
    'model.stages.3.0.conv3_1x1',
    'model.stages.3.1.conv3_1x1',
    'model.stages.3.2.conv3_1x1',
    'model.stages.3.3.conv3_1x1',
    'model.final_conv']
    """
    
    return layers

def get_targeted_layers(model: nn.Module, mode: Literal['all', 'outputs', 'analysis'] = 'analysis') -> List[str]:
    """
    Extracts convolutional layer names based on the analysis strategy.
    """
    layers = []
    root_model = model
    
    # Handle DataParallel or wrappers if necessary
    if hasattr(model, 'module'):
        root_model = model.module
    
    for name, module in root_model.named_modules():
        if not isinstance(module, nn.Conv2d):
            continue
            
        clean_name = format_layer_name(name)
        
        if mode == 'all':
            layers.append(clean_name)
        elif mode == 'outputs':
            is_stem = "stem" in name
            is_final_block_conv = "conv3_1x1" in name # Last conv in Bottleneck
            is_final_net_conv = "final_conv" in name
            if is_stem or is_final_block_conv or is_final_net_conv:
                layers.append(clean_name)
        elif mode == 'analysis':
            # Stem + Spatial (3x3) + Projection (last 1x1)
            is_stem = "stem" in name
            is_final_net_conv = "final_conv" in name
            is_spatial = "conv2" in name 
            is_projection = "conv3_1x1" in name 
            if is_stem or is_spatial or is_projection or is_final_net_conv:
                layers.append(clean_name)

    return layers

def visualize_resnet_layers(
    model: nn.Module,
    patient_data: dict,
    giant_dict: dict,
    patient_id: str,
    slice_idx: str,
    mode: Literal['all', 'outputs', 'analysis'] = 'analysis',
    gradcam_key: str = "all_layers_0",
    alpha: float = 0.4,
    transpose: bool = True
):
    """
    Displays Grad-CAM maps filtered by the specified analysis mode.
    
    Args:
        model: The Pytorch model (needed to map indices to layer names).
        mode: 'all', 'outputs', or 'analysis' (determines which layers are shown).
    """
    
    # --- 1. Get Layer Mappings ---
    # We assume the stored .npy file contains ALL convolutional layers (mode='all')
    # in the exact order they appear in model.named_modules().
    all_layers_ref = get_targeted_layers(model, mode='all')
    target_layers = get_targeted_layers(model, mode=mode)
    
    # Map target names to their original integer index in the 'all' list
    indices_to_plot = []
    labels_to_plot = []
    
    for target_name in target_layers:
        if target_name in all_layers_ref:
            idx = all_layers_ref.index(target_name)
            indices_to_plot.append(idx)
            labels_to_plot.append(target_name)
    
    print(f"Mode '{mode}': Selected {len(indices_to_plot)} layers out of {len(all_layers_ref)} total.")

    # Load the single MRI Background ---
    mri_tensor = patient_data[patient_id][slice_idx]["preMRI"]
    if isinstance(mri_tensor, torch.Tensor):
        mri_img = mri_tensor.squeeze().cpu().numpy()
    else:
        mri_img = mri_tensor.squeeze()

    if transpose:
        mri_img = mri_img.T

    mri_uint8 = normalize_to_uint8(mri_img)
    mri_rgb = cv2.cvtColor(mri_uint8, cv2.COLOR_GRAY2RGB)

    # --- Load the Grad-CAM Volume ---
    gradcam_path_or_arr = giant_dict[patient_id][slice_idx]["gradcam"][gradcam_key]
    
    if isinstance(gradcam_path_or_arr, str):
        gradcam_layers = np.load(gradcam_path_or_arr)["arr_0"]
    else:
        gradcam_layers = gradcam_path_or_arr

    # Critical Check: Ensure stored data matches our model reference
    if gradcam_layers.shape[0] != len(all_layers_ref):
        print(f"WARNING: Stored Grad-CAM has {gradcam_layers.shape[0]} layers, "
              f"but model has {len(all_layers_ref)} layers. Indices may be misaligned.")

    # --- Setup Plotting Grid ---
    num_plots = len(indices_to_plot)
    cols = 8
    rows = (num_plots // cols) + (1 if num_plots % cols != 0 else 0)
    
    # Adjust figsize based on rows to prevent squashing
    fig, axes = plt.subplots(rows, cols, figsize=(24, 3.5 * rows))
    axes = axes.flatten()

    # --- Iterate over Selected Layers ---
    for i, original_idx in enumerate(indices_to_plot):
        ax = axes[i]
        layer_name = labels_to_plot[i]
        
        # Extract specific heatmap from the big stack using the original index
        heatmap = gradcam_layers[original_idx]
        
        if transpose:
            heatmap = heatmap.T

        # Normalize locally (per layer) to maximize contrast
        heatmap_uint8 = normalize_to_uint8(heatmap)
        
        # Colorize
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        
        # Resize if necessary
        if heatmap_color.shape[:2] != mri_rgb.shape[:2]:
            heatmap_color = cv2.resize(heatmap_color, (mri_rgb.shape[1], mri_rgb.shape[0]))

        # Overlay
        superimposed = cv2.addWeighted(heatmap_color, alpha, mri_rgb, 1 - alpha, 0)

        # Display
        ax.imshow(superimposed)
        ax.axis('off')
        # Use the actual layer name as title
        ax.set_title(f"{original_idx}: {layer_name}", fontsize=10)

    # Hide unused subplots
    for j in range(num_plots, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()

def analyse_and_plot_distances(results_df):
    """
    Calculates summary statistics and plots the distribution of cosine distances.
    """
    if results_df.empty:
        print("No results to analyse or plot.")
        return

    print("\n--- Mean Cosine Distances by Prediction Class ---")
    summary = results_df.groupby(['Comparison', 'Prediction'])['Distance'].agg(['mean', 'std', 'count']).round(3)
    print(summary)

    print("\nGenerating plot...")
    plt.figure(figsize=(14, 8))
    ax = sns.boxplot(
        data=results_df,
        x='Comparison',
        y='Distance',
        hue='Prediction',
        order=['Brain vs Skull', 'Brain vs GTV', 'Skull vs GTV']
    )
    
    ax.set_title('Latent Space Cosine Distance between Anatomical Regions', fontsize=18, fontweight='bold')
    ax.set_ylabel('Cosine Distance (0=Identical, 2=Opposite)', fontsize=14)
    ax.set_xlabel('Region Comparison', fontsize=14)
    
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, ['Non-Responder (0)', 'Responder (1)'], title='Predicted Class', loc='upper left')

    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    plt.tight_layout()
    plt.savefig("../outputs/7_cosine_latent_distance_rois_analysis/cosine_latent_distance_rois.png", bbox_inches='tight')
    plt.show()

def add_suffix_to_filename(filename, suffix):
    """
    Ajoute un suffixe à un nom de fichier NIfTI, avant l'extension.
    Gère les extensions .nii et .nii.gz.
    Exemple: "patient1.nii.gz" -> "patient1_suffix.nii.gz"
    """
    if filename.endswith(".nii.gz"):
        base = filename[:-7]
        ext = ".nii.gz"
    elif filename.endswith(".nii"):
        base = filename[:-4]
        ext = ".nii"
    else:
        # Si pas de NIfTI, on ajoute à la fin
        base = filename
        ext = ""
    return f"{base}_{suffix}{ext}"


def format_layer_label_for_axis_compact(layer_name: str) -> str:
    """
    Rend le nom de la couche ULTRA compact pour l'axe X pour éviter le chevauchement.
    Ex: 'model.stages.0.1.conv2_kxk.conv' -> 'S0.1.Spatial'
    """
    name = layer_name.replace("model.", "").replace("stages.", "S")
    name = name.replace("stem.", "Stem.")
    name = name.replace("bottleneck.", "").replace(".conv", "")
    
    if "final_conv" in name: return "Final"
    if "shortcut" in name: return "Skip"
    
    return name