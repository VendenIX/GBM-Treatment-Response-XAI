import sys 
import os 
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), ('..'))))
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), ('../../'))))

import torch.nn as nn
from typing import List, Tuple, Dict
import torch
from torchmetrics import Precision, Recall, F1Score, AUROC, Accuracy
import numpy as np 
from sklearn.metrics import roc_curve, confusion_matrix
from src.utils.normalize import normalize_minmax
from src.utils.rendering import save_ablation_visualizations, plot_score_distributions
from src.utils.segmentation import get_top_5_percent_brightness_mask
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report
from matplotlib import colors
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr
from matplotlib.colorbar import ColorbarBase
import seaborn as sns

def evaluate_model_with_metrics(model, dataloader, alpha=0.5):
    all_labels = []
    all_probs = []
    all_preds = []
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    # Activation du mode évaluation pour les métriques torchmetrics
    model.test_acc_macro.reset()
    model.test_acc_micro.reset()
    model.test_precision.reset()
    model.test_recall.reset()
    model.test_f1.reset()
    model.test_auroc.reset()

    for batch in dataloader:
        x = batch["preMRI"].to(model.device)
        y = batch["class"].float().to(model.device)
        
        y = torch.where(y == 2.0, torch.tensor(1.0, device=y.device), y)
        #print(x)
        
        # Afficher les images
        #fig, axs = plt.subplots(1, 9, figsize=(20, 5))
        #for i in range(9):
        #    axs[i].imshow(x[i].cpu().numpy().transpose(1, 2, 0))  # Assurez-vous que les dimensions sont correctes
        #    axs[i].axis('off')  # Masquer les axes
        #plt.show()
        #print(y)
        #print()
        with torch.no_grad():
            preds = model(x)
            probs = torch.sigmoid(preds.squeeze())
            pred_class = (probs >= alpha).int() 

            all_probs.extend(np.atleast_1d(probs.cpu().numpy()))
            all_preds.extend(np.atleast_1d(pred_class.cpu().numpy()))
            all_labels.extend(np.atleast_1d(y.cpu().numpy()))

            try:
                if pred_class.dim() == 0:
                    pred_class = pred_class.unsqueeze(0)
                if y.dim() == 0:
                    y = y.unsqueeze(0)
                model.test_acc_macro.update(pred_class.unsqueeze(0), y.unsqueeze(0).int())
                model.test_acc_micro.update(pred_class.unsqueeze(0), y.unsqueeze(0).int())
                model.test_precision.update(pred_class.unsqueeze(0), y.unsqueeze(0).int())
                model.test_recall.update(pred_class.unsqueeze(0), y.unsqueeze(0).int())
                model.test_f1.update(pred_class.unsqueeze(0), y.unsqueeze(0).int())
                model.test_auroc.update(probs.unsqueeze(0), y.unsqueeze(0).int())
            except RuntimeError as e:
                print(f"Error updating metrics: {e}")
                print(f"pred_class: {pred_class}, y: {y}")
                continue

    # Calcul des valeurs finales des métriques
    acc_macro = model.test_acc_macro.compute().item()
    acc_micro = model.test_acc_micro.compute().item()
    precision = model.test_precision.compute().item()
    recall = model.test_recall.compute().item()
    f1 = model.test_f1.compute().item()
    auroc = model.test_auroc.compute().item()
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr, label=f"ROC curve (AUROC = {auroc:.4f})")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()

    cm = confusion_matrix(all_labels, all_preds)
    plt.subplot(1, 2, 2)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=[0, 1], yticklabels=[0, 1])
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.title("Confusion Matrix")

    plt.tight_layout()
    plt.show()
    
    print(f"Accuracy Macro: {acc_macro:.4f}")
    print(f"Accuracy Micro: {acc_micro:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"AUROC: {auroc:.4f}")

def get_convolutional_layers(model: nn.Module) -> List[str]:
    """Retourne les noms des couches convolutionnelles du modèle."""
    conv_layers = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            conv_layers.append(name)
    return conv_layers

def get_convolutional_layers_modules(model: nn.Module) -> Dict[str, nn.Module]:
    conv_layers = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            conv_layers[name] = module
    return conv_layers

def predict_single_patient(model, patient, alpha=0.6):
    patient_img = patient["preMRI"].unsqueeze(0).to(model.device)
    with torch.no_grad():
        preds = model(patient_img)
        probs = torch.sigmoid(preds.squeeze())  
        pred_class = (probs >= alpha).int() 

    prob = probs.cpu().item()
    pred_class = pred_class.cpu().item()

    return prob, pred_class, determine_prediction_type(patient["class"], pred_class)

def predict_fn_generic(images, model, device, alpha = 0.6):
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    images = torch.tensor(np.array(images)).unsqueeze(1).float().to(device)
    with torch.no_grad():
        outputs = model(images)
        probs = torch.sigmoid(outputs).cpu().numpy()
    return np.hstack((1 - probs, probs))

def determine_prediction_type(true_label, pred_class):
    if true_label == 1 and pred_class == 1:
        return "TP"  # True Positive
    elif true_label == 0 and pred_class == 0:
        return "TN"  # True Negative
    elif true_label == 1 and pred_class == 0:
        return "FN"  # False Negative
    elif true_label == 0 and pred_class == 1:
        return "FP"  # False Positive

def calculate_deletion_auc(model, img_tensor, heatmap, target_class, device, num_steps=101):
    """
    Calcule la courbe de Deletion et retourne l'Aire Sous la Courbe (AUC).
    """
    model.eval()
    img_tensor = img_tensor.to(device)
    saliency_map_norm = normalize_minmax(np.abs(heatmap))
    flat_saliency = saliency_map_norm.flatten()
    sorted_indices = np.argsort(-flat_saliency) # Du plus important au moins important
    h, w = saliency_map_norm.shape

    # Définir les étapes de suppression
    deletion_steps = np.linspace(0, 1, num=num_steps, dtype=np.float32)
    confidences = []

    with torch.no_grad():
        for step_fraction in deletion_steps:
            n_pixels_to_delete = int(step_fraction * len(sorted_indices))
            
            # Créer le masque de suppression
            mask = np.ones(h * w, dtype=np.float32)
            if n_pixels_to_delete > 0:
                mask[sorted_indices[:n_pixels_to_delete]] = 0 # On met à 0 les pixels importants
            
            mask_tensor = torch.tensor(mask.reshape(1, 1, h, w), dtype=torch.float32, device=device)
            
            # Appliquer le masque
            masked_img = img_tensor.clone() * mask_tensor
            
            # Obtenir la nouvelle prédiction
            output = model(masked_img)
            # On mesure toujours la confiance pour la classe 1
            proba_class_1 = torch.sigmoid(output).item()         # <------ the confidence of class 1
            confidences.append(proba_class_1)
            
    # Calculer l'AUC. L'axe X est normalisé (0 à 1), l'axe Y aussi (0 à 1).
    auc_score = auc(deletion_steps, np.array(confidences))
    
    return auc_score

def calculate_insertion_auc(model, img_tensor, heatmap, target_class, device, num_steps=101):
    """
    Calcule la courbe d'Insertion et retourne l'Aire Sous la Courbe (AUC).
    Un score ÉLEVÉ est toujours meilleur.
    """
    model.eval()
    img_tensor = img_tensor.to(device)

    # --- 1. Préparation ---
    # Normaliser la heatmap pour obtenir un classement fiable des pixels
    saliency_map_norm = normalize_minmax(np.abs(heatmap))
    flat_saliency = saliency_map_norm.flatten()
    sorted_indices = np.argsort(-flat_saliency) # Du plus important au moins important
    h, w = saliency_map_norm.shape

    # Créer l'image de base floutée
    # Le sigma du flou doit être assez grand pour bien brouiller les pistes
    # Ici il y a un gros débat si on doit faire un bruit multiplicatif ou un bruit additif à discuter plus tard
    blurred_img_numpy = gaussian_filter(img_tensor.cpu().numpy().squeeze(), sigma=10)
    baseline_img = torch.tensor(blurred_img_numpy, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)

    # --- Boucle d'Insertion ---
    insertion_steps = np.linspace(0, 1, num=num_steps, dtype=np.float32)
    confidences = []

    with torch.no_grad():
        for step_fraction in insertion_steps:
            n_pixels_to_insert = int(step_fraction * len(sorted_indices))
            
            # On part de l'image floue
            restored_img = baseline_img.clone()
            
            if n_pixels_to_insert > 0:
                # On crée un masque pour les pixels à insérer
                indices_to_insert = sorted_indices[:n_pixels_to_insert]
                
                # On utilise un masque booléen pour copier les pixels de l'image originale
                # vers l'image floue, uniquement aux endroits les plus pertinents.
                insertion_mask = np.zeros(h * w, dtype=bool)
                insertion_mask[indices_to_insert] = True
                insertion_mask = insertion_mask.reshape(h, w)
                
                restored_img[0, 0, insertion_mask] = img_tensor[0, 0, insertion_mask]
            
            # Obtenir la nouvelle prédiction
            output = model(restored_img)
            proba_class_1 = torch.sigmoid(output).item()
            confidences.append(proba_class_1)
            
    # --- Calcul de l'AUC ---
    # Pour l'insertion, une courbe qui monte vite est meilleure -> AUC ÉLEVÉ = BON
    auc_score = auc(insertion_steps, np.array(confidences))
    
    return auc_score

def calculate_robustness_score(original_heatmap, perturbed_heatmap):
    """
    Calcule la robustesse d'une explication en mesurant la similarité
    entre la carte originale et une carte générée sur une image bruitée.
    Le score est la corrélation de Spearman. Un score proche de 1 est idéal.

    Parameters:
    - original_heatmap (np.array): La carte de chaleur de l'image de base.
    - perturbed_heatmap (np.array): La carte de chaleur de l'image bruitée.

    Returns:
    - float: Score de robustesse (entre -1 et 1).
    """
    if not np.any(original_heatmap) or not np.any(perturbed_heatmap):
        return 0.0 # Si l'une des cartes est vide, la corrélation n'a pas de sens

    # Aplatir les cartes pour la corrélation
    h1_flat = original_heatmap.flatten()
    h2_flat = perturbed_heatmap.flatten()

    # Calculer la corrélation de Spearman
    # Elle compare le classement des pixels, ce qui est robuste aux échelles de valeurs
    correlation, _ = spearmanr(h1_flat, h2_flat)

    # Gérer le cas où la corrélation est NaN (si les cartes sont plates)
    return correlation if not np.isnan(correlation) else 0.0


def run_comprehensive_evaluation(model, dataloader, save_dir="../outputs/4_ablation_study/", alpha=0.6):
    """
    Evaluates the model under different image ablation conditions, 
    saves sample visualizations, and generates comprehensive plots (ROC, CM, Distributions).
    """
    model.eval()
    device = next(model.parameters()).device

    # Define conditions (English keys)
    conditions = [
        "Image Full", 
        "Image No GTV", 
        "Image No Skull", 
        "Image No GTV & No Skull",
        "Image No Enhancement", 
        "Image No Necrosis", 
        "Image No 5% Brightest"
    ]
    
    results = {cond: {'labels': [], 'probs': []} for cond in conditions}
    first_patient_visualized_and_saved = False 

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Comprehensive Evaluation"):
            x_original = batch["preMRI"].to(device)
            y = batch["class"].to(device).float()
            y = torch.where(y == 2.0, 1.0, y)

            gtv_mask = batch.get('GTV', torch.zeros_like(x_original)).to(device).bool()
            brain_mask = batch.get('Brain', torch.ones_like(x_original)).to(device).bool()
            enh_mask = batch.get('Enhancement', torch.zeros_like(x_original)).to(device).bool()
            necro_mask = batch.get('Necrosis', torch.zeros_like(x_original)).to(device).bool()

            if not first_patient_visualized_and_saved and all(k in batch for k in ['GTV', 'Brain', 'Enhancement', 'Necrosis']):
                current_patient_id = batch.get('patient_id', ['unknown_patient'])[0]
                
                # Move first sample to CPU for visualization
                first_sample_in_batch_cpu = {
                    k: v[0].cpu() for k, v in batch.items() if isinstance(v, torch.Tensor)
                }
                first_sample_in_batch_cpu['patient_id'] = current_patient_id

                os.makedirs(save_dir + "patients_viz_debug", exist_ok=True)

                save_ablation_visualizations(
                    sample_data_cpu=first_sample_in_batch_cpu,
                    patient_id=current_patient_id,
                    save_dir=save_dir  + "patients_viz_debug"
                )
                first_patient_visualized_and_saved = True

            # Prepare Masks
            top_5_mask = get_top_5_percent_brightness_mask(x_original)
            image_no_skull = x_original * brain_mask.float()

            masked_images = {
                "Image Full": x_original,
                "Image No GTV": x_original * (1.0 - gtv_mask.float()),
                "Image No Skull": image_no_skull,
                "Image No GTV & No Skull": image_no_skull * (1.0 - gtv_mask.float()),
                "Image No Enhancement": x_original * (1.0 - enh_mask.float()),
                "Image No Necrosis": x_original * (1.0 - necro_mask.float()),
                "Image No 5% Brightest": x_original * (1.0 - top_5_mask.float()),
            }

            # Inference loop over conditions
            for cond_name, x_masked in masked_images.items():
                preds_logits = model(x_masked)
                probs = torch.sigmoid(preds_logits.squeeze(-1))
                results[cond_name]['labels'].extend(y.cpu().numpy())
                results[cond_name]['probs'].extend(probs.cpu().numpy())

    # --- Metrics Calculation & Sorting ---
    print("\n--- 🧮 Calculating AUC Scores ---")
    auc_scores = {}
    optimal_thresholds = {}

    for cond_name, data in results.items():
        labels = np.array(data['labels'])
        probs = np.array(data['probs'])

        if len(np.unique(labels)) < 2:
            auc_scores[cond_name] = 0.5
            optimal_thresholds[cond_name] = 0.5
        else:
            fpr, tpr, thresholds = roc_curve(labels, probs)
            auc_scores[cond_name] = auc(fpr, tpr)
            
            # Calculate Optimal Threshold (Youden's J)
            optimal_idx = np.argmax(tpr - fpr)
            optimal_thresholds[cond_name] = thresholds[optimal_idx]

    # Sort conditions by AUC (Descending)
    sorted_conditions = sorted(auc_scores.items(), key=lambda item: item[1], reverse=True)

    # --- Text Classification Reports ---
    print("\n" + "="*80)
    print("--- 📜 COMPARATIVE CLASSIFICATION REPORTS 📜 ---")
    print("="*80)
    
    for cond_name, auroc in sorted_conditions:
        print(f"\n\n--- Condition: {cond_name} (AUC = {auroc:.3f}) ---")
        labels = np.array(results[cond_name]['labels'])
        probs = np.array(results[cond_name]['probs'])
        optimal_thresh = optimal_thresholds[cond_name]

        print(f">>> With Fixed Threshold = {alpha:.2f}")
        preds_fixed = (probs >= alpha).astype(int)
        print(classification_report(labels, preds_fixed, zero_division=0))

        print(f">>> With Optimal Threshold = {optimal_thresh:.2f}")
        preds_optimal = (probs >= optimal_thresh).astype(int)
        print(classification_report(labels, preds_optimal, zero_division=0))
        print("-"*50)

    # --- Visualization: ROC Curves (Added Feature) ---
    print("\n--- 📊 Generating Comparative ROC Curves (Sorted) ---")
    plt.figure(figsize=(12, 10))
    colors = plt.get_cmap('tab10').colors
    
    for i, (cond_name, auroc) in enumerate(sorted_conditions):
        data = results[cond_name]
        labels = np.array(data['labels'])
        probs = np.array(data['probs'])
        
        if len(np.unique(labels)) < 2: continue 
        
        fpr, tpr, _ = roc_curve(labels, probs)
        plt.plot(fpr, tpr, color=colors[i % len(colors)], lw=2, 
                 label=f'{i+1}. {cond_name} (AUC = {auroc:.3f})', zorder=5)

    # Plot Random Chance line
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label="Random Chance (AUC = 0.5)", zorder=4)

    plt.xlabel("1 - Specificity (False Positive Rate)", fontsize=16)
    plt.ylabel("Sensitivity (True Positive Rate)", fontsize=16)
    plt.title("Performance Comparison (ROC Curves)", fontsize=18, weight='bold')
    plt.legend(loc="lower right", fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.6, zorder=1)


    os.makedirs(save_dir, exist_ok=True)
    file_path = os.path.join(save_dir, "ablation_roc_curves.svg")
    plt.savefig(file_path, bbox_inches='tight')
    plt.show()

    # --- Confusion Matrices ---
    print("\n--- 🔢 Generating Confusion Matrices (Sorted by AUC) ---")
    num_conditions = len(conditions)
    cols = 4
    rows = (num_conditions + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 5))
    axes = axes.flatten()
    fig.suptitle("Confusion Matrices by Ablation Condition (Ranked by AUC)", fontsize=20)

    for i, (cond_name, _) in enumerate(sorted_conditions):
        labels = np.array(results[cond_name]['labels'])
        preds = (np.array(results[cond_name]['probs']) >= alpha).astype(int)
        
        cm = confusion_matrix(labels, preds)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i], cbar=False)
        axes[i].set_title(f"{i+1}. {cond_name}")
        axes[i].set_xlabel('Predicted')
        axes[i].set_ylabel('True')

    # Hide unused subplots
    for i in range(num_conditions, len(axes)):
        axes[i].axis('off')
        
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

    # --- Score Distributions ---
    print("\n--- 📊 Generating Score Distributions ---")
    plot_score_distributions(
        results,
        sorted_conditions,
        optimal_thresholds,
        fixed_threshold=alpha,
        save_dir=os.path.join(save_dir, "score_distributions")
    )