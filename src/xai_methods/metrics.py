import sys 
import os 

import numpy as np 
from joblib import Parallel, delayed
from scipy.stats import entropy
from tqdm import tqdm
from src.utils.segmentation import calculate_mask
from collections import defaultdict
from src.utils.rendering import map_layer_to_stage
import pandas as pd 

def calculate_focus_score(heatmap: np.ndarray, mask: np.ndarray) -> float:
    """
    Calcule le score de focus pondéré (énergétique).
    Utilise la magnitude (valeur absolue) de la heatmap pour gérer 
    les pertinences positives et négatives.
    """
    if mask.sum() == 0:
        return 0.0

    # Utiliser la magnitude pour que les valeurs négatives contribuent aussi
    heatmap_magnitude = np.abs(heatmap)
    
    total_relevance = np.sum(heatmap_magnitude)
    if total_relevance == 0:
        return 0.0
        
    relevance_in_mask = np.sum(heatmap_magnitude * mask)
    
    return relevance_in_mask / total_relevance

def process_slice_focus_scores(sample_data, giant_dict, layer_names):
    """
    Fonction "worker" pour traiter une seule coupe.
    Calcule les scores de focus moyens par stage pour différentes régions.
    """
    # --- Récupération des informations de base ---
    patient_id = str(sample_data["patient"])
    slice_id = str(sample_data["slice"])
    true_class = sample_data["class"].item()
    
    # !! Utilisation de la classe PRÉDITE pour charger les cartes (c'est important car cela défini le sens de l'explication, on pourrait très bien expliquée une probabilité souhaitée, ou expliquer la décision adverse par exemple)
    predicted_class = sample_data["prediction"]

    mask_gtv = sample_data["GTV"].squeeze().numpy()
    brain_mask = sample_data["Brain"].squeeze().numpy()
    
    # Recréer les autres masques 
    filled_mask, _ = calculate_mask(sample_data["preMRI"].squeeze().numpy())
    mask_skull = filled_mask - brain_mask
    mask_other_brain = brain_mask - mask_gtv
    
    rois = {
        "GTV": mask_gtv,
        "Skull": mask_skull,
        "Other_Brain": mask_other_brain
    }
    
    # --- Chargement des cartes Grad-CAM pré-calculées ---
    gradcam_path = giant_dict[patient_id][slice_id]['gradcam'][f'all_layers_{predicted_class}']
    gradcam_data = np.load(gradcam_path, allow_pickle=True)['arr_0']
    
    # Vérification de cohérence
    if len(layer_names) != gradcam_data.shape[0]:
        print(f"⚠️ Incohérence de shape pour {patient_id}/{slice_id}. Attendu: {len(layer_names)}, Obtenu: {gradcam_data.shape[0]}")
        return None

    # --- Calcul des scores de focus pour chaque couche ---
    # Dictionnaire pour stocker les listes de scores par stage et par ROI
    # e.g., stage_scores['Stage_2']['GTV'] = [0.55, 0.61, 0.58]
    stage_scores = defaultdict(lambda: defaultdict(list))

    for layer_idx, layer_name in enumerate(layer_names):
        heatmap = gradcam_data[layer_idx]
        stage_name = map_layer_to_stage(layer_name)
        
        for roi_name, roi_mask in rois.items():
            score = calculate_focus_score(heatmap, roi_mask)
            stage_scores[stage_name][roi_name].append(score)

    # --- Moyennage des scores par stage et création de la ligne de résultat ---
    slice_stats = {
        "Patient": patient_id,
        "Slice": slice_id,
        "True_Class": true_class,
        "Predicted_Class": predicted_class
    }
    
    for stage_name, roi_dict in stage_scores.items():
        for roi_name, scores_list in roi_dict.items():
            mean_score = np.mean(scores_list) if scores_list else 0.0
            slice_stats[f"FocusScore_{stage_name}_{roi_name}"] = mean_score
            
    return slice_stats

def generate_focus_score_pipeline(test_dataloader, giant_dict, all_conv_layers, output_dir="focus_score_analysis"):
    """
    Orchestre le calcul des scores de focus pour tout le dataset en parallèle.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    layer_names = list(all_conv_layers.keys())
    dataset = test_dataloader.dataset

    print(f"🚀 Lancement du calcul des scores de focus pour {len(dataset)} coupes...")

    # Lancer le calcul en parallèle avec joblib
    results_list = Parallel(n_jobs=1, backend="loky")(
        delayed(process_slice_focus_scores)(sample, giant_dict, layer_names)
        for sample in tqdm(dataset, desc="Analyse des Scores de Focus")
    )

    # Filtrer les résultats None (erreurs) et créer le DataFrame final
    final_stats_list = [item for item in results_list if item is not None]
    if not final_stats_list:
        print("Aucune statistique n'a pu être générée.")
        return None
        
    df = pd.DataFrame(final_stats_list)
    output_path = os.path.join(output_dir, "focus_score_by_stage.csv")
    df.to_csv(output_path, index=False)
    
    print(f"\n✅ Analyse terminée ! CSV sauvegardé dans '{output_path}'")
    
    return df

    
def gini_coefficient(x):
    """Calcule le coefficient de Gini pour un tableau numpy non-négatif."""
    # s'assurer que le vecteur est en 1D
    x = x.flatten()
    # L'indice de Gini n'est défini que pour les valeurs non-négatives
    if np.amin(x) < 0:
        # on peut soit lever une erreur, mais on va : soit décaler les valeurs :  ?         -3 -2 -1 => amin = -3          x - -3 = x + 3  => 0 1 2 
        x -= np.amin(x)
    # somme totale ne peut pas être nulle
    if np.sum(x) == 0:
        return 0.0
    
    x_sorted = np.sort(x)
    n = len(x)
    # index cumulatif
    cumx = np.cumsum(x_sorted)
    # formule du Gini basée sur la courbe de Lorenz
    gini = (n + 1 - 2 * np.sum(cumx) / cumx[-1]) / n
    return gini

def compute_statistics_v2(heatmap_raw,
                          heatmap_normalized,
                          mask,
                          threshold,
                          patient_id,
                          slice_id,
                          use_normalized_for_dist_metrics=True,
                          percentile=95,
                          isDebug=False):
    """
    Calcule un ensemble complet de métriques. Version avec calcul de Relevance Mass corrigé.
    """
    
    metrics = {
        "iou": 0.0, "dice": 0.0, "pointing_game": 0.0, "hit_rate": 0.0,
        "relevance_mass_in_mask": 0.0, "mean_in_mask": 0.0, "std_in_mask": 0.0,
        "gini_in_mask": 0.0, "entropy_in_mask": 0.0, "focus_score" : 0.0
    }

    if np.sum(mask) == 0:
        return metrics

    # --- Métriques de Chevauchement (inchangé) ---
    binary_heatmap = (heatmap_normalized >= threshold).astype(int)
    intersection = np.logical_and(binary_heatmap, mask).sum()
    union = np.logical_or(binary_heatmap, mask).sum()
    metrics['iou'] = intersection / union if union > 0 else 0.0
    dice_denominator = np.sum(binary_heatmap) + np.sum(mask)
    metrics['dice'] = (2.0 * intersection) / dice_denominator if dice_denominator > 0 else 0.0

    # --- Métriques de Localisation des "Pics" (inchangé, déjà corrigé) ---
    if np.any(heatmap_raw != 0):
        coords_max = np.unravel_index(np.argmax(np.abs(heatmap_raw)), heatmap_raw.shape)
        if mask[coords_max] > 0:
            metrics['pointing_game'] = 1.0
        if isDebug:
            print("-" * 50)
            print("[DEBUG MODE - Pointing Game Visualization]")
            
            # Création de la figure 1x3
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            
            # Colonne 1: Masque de Vérité Terrain
            axes[0].imshow(mask, cmap='gray')
            axes[0].set_title("Vérité Terrain (Masque GT)")
            axes[0].axis('off')

            # Colonne 2: Carte d'explication
            axes[1].imshow(heatmap_normalized, cmap='jet')
            axes[1].set_title("Carte d'Explication (Normalisée)")
            axes[1].axis('off')

            # Colonne 3: Superposition
            axes[2].imshow(mask, cmap='gray', alpha=0.6) # Masque en fond transparent
            # Attention : imshow et scatter n'ont pas les mêmes axes.
            # np.unravel_index donne (row, col) ce qui correspond à (y, x) pour scatter.
            axes[2].scatter(coords_max[1], coords_max[0], color='red', marker='x', s=150, linewidth=3, label='Point le plus chaud')
            axes[2].set_title("Superposition Point Chaud / Masque")
            axes[2].legend()
            axes[2].axis('off')
            
            plt.tight_layout()
            plt.savefig(f"LRP_v3_new_stats_updated_brain_extract_gini_dice_necrosis_enhancement/debug/{patient_id}{slice_id}.png")
                    
            plt.close()
            print(f"-> Résultat du Pointing Game pour cette image : {metrics['pointing_game']}")
            print("-" * 50)

    if np.any(heatmap_normalized > 0):
        hot_pixel_threshold = np.percentile(heatmap_normalized, percentile)
        if hot_pixel_threshold > 0:
            hot_pixels_mask = (heatmap_normalized >= hot_pixel_threshold)
            total_hot_pixels = np.sum(hot_pixels_mask)
            if total_hot_pixels > 0:
                hot_pixels_in_region = np.sum(hot_pixels_mask & (mask > 0))
                metrics['hit_rate'] = hot_pixels_in_region / total_hot_pixels
    
    # =================================================================================
    # --- 3. Métrique de Masse de Pertinence  ---
    # On travaille  avec la magnitude (valeur absolue) pour que la métrique
    # soit juste pour les pertinences positives (classe 1) et négatives (classe 0).
    # =================================================================================
    relevance_magnitude_map = np.abs(heatmap_raw)
    total_relevance_magnitude = np.sum(relevance_magnitude_map)

    if total_relevance_magnitude > 0:
        relevance_magnitude_in_mask = np.sum(relevance_magnitude_map[mask > 0])
        metrics['relevance_mass_in_mask'] = relevance_magnitude_in_mask / total_relevance_magnitude

    # --- Métriques de Distribution Statistique ---
    heatmap_for_dist = heatmap_normalized if use_normalized_for_dist_metrics else heatmap_raw
    region_values = heatmap_for_dist[mask > 0]
    region_values_positive = region_values[region_values > 0]
    if region_values_positive.size > 0:
        metrics['mean_in_mask'] = np.mean(region_values_positive)
        metrics['std_in_mask'] = np.std(region_values_positive)
        metrics['gini_in_mask'] = gini_coefficient(region_values_positive)
        if len(np.unique(region_values_positive)) > 1:
            metrics['entropy_in_mask'] = entropy(region_values_positive)

    return metrics

def compute_region_stats_v2(heatmap_raw, heatmap_norm, threshold, mask, region_name,patient_id, slice_id, isDebug=False):
    """Wrapper mis à jour pour les nouvelles métriques."""
    stats = {}

    #"iou", "dice", "pointing_game", "hit_rate", "relevance_mass_in_mask", "mean_in_mask", "std_in_mask", "gini_in_mask", "entropy_in_mask"

    metrics = compute_statistics_v2(heatmap_raw, heatmap_norm, mask, threshold, patient_id, slice_id, isDebug=isDebug)

    stats.update({
        f"IOU_{region_name}": metrics["iou"],
        f"Dice_{region_name}": metrics["dice"],
        f"HitRate_{region_name}": metrics["hit_rate"],
        f"PointingGame_{region_name}": metrics["pointing_game"],
        f"RelevanceMass_{region_name}": metrics["relevance_mass_in_mask"], 
        f"Gini_{region_name}": metrics["gini_in_mask"],
        f"Entropy_{region_name}": metrics["entropy_in_mask"],
        f"Mean_{region_name}": metrics["mean_in_mask"],
        f"SD_{region_name}": metrics["std_in_mask"]
    })
    
    return stats

def calculate_metrics(heatmap_normalized, mask, percentile_threshold=95):
    """
    Calcule un ensemble de métriques clés à partir d'une carte de chaleur
    normalisée [0, 1] et d'un masque binaire.
    
    Parameters:
    - heatmap_normalized (np.array): Carte de pertinence déjà normalisée sur [0, 1].
    - mask (np.array): Masque binaire de la région d'intérêt.
    - percentile_threshold (int): Percentile (0-100) à utiliser pour les métriques à seuil.
    
    Returns:
    - dict: Un dictionnaire contenant les métriques calculées.
    """
    metrics = {
        "IoU": 0.0, "Dice": 0.0, "PointingGame": 0.0, "HitRate": 0.0,
        "RelevanceMass": 0.0, "Gini": 0.0, "Entropy": 0.0,
        "Mean": 0.0, "SD": 0.0
    }

    if np.sum(mask) == 0 or not np.any(heatmap_normalized):
        print("error")
        return metrics

    # --- Calcul du seuil unique basé sur le percentile ---
    # On l'utilisera pour IoU, Dice, et HitRate.
    threshold = np.percentile(heatmap_normalized, percentile_threshold)

    # --- Métriques de Chevauchement (IoU, Dice) ---
    if threshold > 0:
        binary_heatmap = (heatmap_normalized >= threshold).astype(int)
    else: # Si le seuil est 0, on ne prend que ce qui est > 0 pour éviter le fond
        binary_heatmap = (heatmap_normalized > 0).astype(int)
        
    intersection = np.logical_and(binary_heatmap, mask).sum()
    union = np.logical_or(binary_heatmap, mask).sum()
    metrics['IoU'] = intersection / union if union > 0 else 0.0
    dice_denominator = np.sum(binary_heatmap) + np.sum(mask)
    metrics['Dice'] = (2.0 * intersection) / dice_denominator if dice_denominator > 0 else 0.0

    # --- Métriques de Localisation & Concentration (Pointing Game, Hit Rate) ---
    coords_max = np.unravel_index(np.argmax(heatmap_normalized), heatmap_normalized.shape)
    if mask[coords_max] > 0:
        metrics['PointingGame'] = 1.0

    hot_pixels_mask = (heatmap_normalized >= threshold).astype(int)
    total_hot_pixels = np.sum(hot_pixels_mask)
    if total_hot_pixels > 0:
        hot_pixels_in_region = np.sum(hot_pixels_mask & (mask > 0))
        metrics['HitRate'] = hot_pixels_in_region / total_hot_pixels
        
    # --- Métriques de Caractérisation (Relevance Mass, Gini, Entropie) ---
    total_relevance = np.sum(heatmap_normalized)
    if total_relevance > 0:
        relevance_in_mask = np.sum(heatmap_normalized[mask > 0])
        metrics['RelevanceMass'] = relevance_in_mask / total_relevance
        
    metrics['Gini'] = gini_coefficient(heatmap_normalized) # Gini sur la carte entière
    
    # --- Statistiques de Distribution (dans la région d'intérêt) ---
    region_values = heatmap_normalized[mask > 0]
    region_values_positive = region_values[region_values > 0]
    if region_values_positive.size > 0:
        metrics['Mean'] = np.mean(region_values_positive)
        metrics['SD'] = np.std(region_values_positive)
        if len(np.unique(region_values_positive)) > 1:
            metrics['Entropy'] = entropy(region_values_positive)
            
    return metrics