import numpy as np 
from skimage.segmentation import chan_vese, watershed
from skimage.morphology import binary_dilation, binary_erosion, disk
from scipy.ndimage import binary_fill_holes
from tqdm import tqdm
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion as scipy_binary_erosion
from scipy.ndimage import label, gaussian_filter
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
import warnings
from typing import List, Tuple, Dict


def remove_skull_and_background(image, filled_mask, skull_mask, background_mask):
    """
    Removes the skull and background from the MRI image by setting their pixel values to zero.
    
    Parameters:
    - image: 2D numpy array representing the MRI image.
    - filled_mask: Binary mask of the brain region.
    - skull_mask: Binary mask of the skull.
    - background_mask: Binary mask of the background.
    
    Returns:
    - processed_image: MRI image with skull and background removed.
    """
    processed_image = image.copy()
    mask = np.logical_or(skull_mask, background_mask)  # Combine skull and background masks
    processed_image[mask] = 0  # Set skull and background pixels to zero
    return processed_image
    
def calculate_mask(image_numpy):
    """
    Calcule le masque de l'image à l'aide de l'algorithme de Chan-Vese
    """
    # normalise l'image
    normalized_image = image_numpy / np.max(image_numpy)
    #normalized_image = image_numpy
    # l'algorithme de Chan-Vese
    cv_result = chan_vese(
        normalized_image,
        mu=0.25,
        lambda1=1,
        lambda2=1,
        tol=1e-3,
        max_num_iter=200,
        dt=0.5,
        init_level_set="checkerboard"
    )

    # remplir les trous et dilater légèrement
    filled_mask = binary_fill_holes(cv_result)
    #filled_mask_dilated = binary_dilation(filled_mask, disk(10))

    return filled_mask, normalized_image

def calculate_eroded_mask(filled_mask, erosion_percentage=0.11):
    """
    Calcule un masque érodé basé sur un pourcentage donné.
    """
    erosion_radius = int(min(filled_mask.shape) * erosion_percentage / 2)
    eroded_mask = binary_erosion(filled_mask, disk(erosion_radius))
    return eroded_mask

def calculate_skull_mask(filled_mask, eroded_mask):
    """
    Calcule le masque du crâne en soustrayant le masque érodé du masque rempli.
    """
    skull_mask = filled_mask.astype(int) - eroded_mask.astype(int)
    return skull_mask

def calculate_background_mask(brain_mask, skull_mask, gtv_mask):
    """
    Calcule le masque du background (les zones qui ne font partie ni du cerveau, ni du crâne, ni de la tumeur).
    
    Parameters:
    - brain_mask : masque binaire du cerveau.
    - skull_mask : masque binaire du crâne.
    - gtv_mask : masque binaire de la tumeur (GTV).

    Returns:
    - background_mask : masque binaire du background.
    """
    brain_mask = brain_mask.astype(bool)
    skull_mask = skull_mask.astype(bool)
    gtv_mask = gtv_mask.astype(bool)

    background_mask = np.ones_like(brain_mask, dtype=bool)  # Commencer avec un masque plein
    background_mask &= ~brain_mask  # Exclure le cerveau
    background_mask &= ~skull_mask  # Exclure le crâne
    background_mask &= ~gtv_mask    # Exclure la tumeur (GTV)
    
    return background_mask

def display_mask(normalized_image, mask, title, cmap="jet", alpha=0.5):
    """
    Affiche un masque superposé sur l'image normalisée.
    """
    plt.imshow(normalized_image, cmap="gray")
    plt.imshow(mask, cmap=cmap, alpha=alpha)
    plt.title(title)
    plt.axis("off")

def display_results(normalized_image, filled_mask, eroded_mask, skull_mask, gtv_mask, background_mask, necrosoe_mask):
    """
    Affiche les différents masques et leur superposition sur l'image originale.
    """
    plt.figure(figsize=(18, 12))

    # masque Chan-Vese
    plt.subplot(2, 3, 1)
    display_mask(normalized_image, filled_mask, "Masque Chan-Vese")

    # masque érodé
    plt.subplot(2, 3, 2)
    display_mask(normalized_image, eroded_mask, "Masque érodé")

    # masque du crâne uniquement
    plt.subplot(2, 3, 3)
    display_mask(normalized_image, skull_mask, "Masque du crâne")

    # masque GTV
    plt.subplot(2, 3, 4)
    display_mask(normalized_image, gtv_mask, "Masque GTV")

    plt.subplot(2, 3, 5)
    display_mask(normalized_image, background_mask, "Background")

    plt.subplot(2, 3, 6)
    display_mask(normalized_image, necrosoe_mask, "Necrose")

    plt.tight_layout()
    plt.show()

def calculate_necrosis_mask(image_numpy, gtv_mask, adjustment_factor=0.10):
    gtv_region = image_numpy * gtv_mask
    gtv_region_flat = gtv_region[gtv_region > 0].flatten()
    
    # Calculer l'histogramme de la région GTV
    hist, bin_edges = np.histogram(gtv_region_flat, bins=256, range=(0, 1))
    
    # Trouver le seuil basé sur l'histogramme
    cumulative_hist = np.cumsum(hist)
    total_pixels = cumulative_hist[-1]
    threshold_index = np.searchsorted(cumulative_hist, total_pixels * adjustment_factor)
    threshold_value = bin_edges[threshold_index]
    
    # Appliquer le seuil pour créer le masque de nécrose
    not_necrosis_mask = gtv_region > threshold_value
    not_necrosis_mask = not_necrosis_mask.astype(bool)
    gtv_mask = gtv_mask.astype(bool)
    necrosis_mask = gtv_mask & ~not_necrosis_mask
    
    return necrosis_mask

def get_top_5_percent_brightness_mask(image_tensor):
    brain_voxels = image_tensor[image_tensor > image_tensor.min()]
    if len(brain_voxels) == 0:
        return torch.zeros_like(image_tensor, dtype=torch.bool)
    threshold = torch.quantile(brain_voxels, 0.95)
    return image_tensor > threshold

def get_top_5_percent_brightness_mask_2d(
    image_tensor: torch.Tensor
) -> torch.Tensor:
    """
    generates a mask for the top 5% brightest pixels in a 2d image batch.
    assumes input is [b, c, h, w].
    """
    # ensure it's a float tensor for percentile calculation
    image_tensor_float = image_tensor.float()
    
    original_shape = image_tensor.shape
    # flatten spatial dims [b, c, h*w]
    flat_image = image_tensor_float.view(
        original_shape[0], original_shape[1], -1
    ) 
    
    # calculate 95th percentile (threshold for top 5%)
    # we compute it per-channel, per-batch item
    thresholds = torch.quantile(flat_image, 0.95, dim=-1, keepdim=True) # [b, c, 1]

    # expand thresholds to original spatial dims for comparison
    thresholds = thresholds.view(
        original_shape[0], original_shape[1], 1, 1
    ) # [b, c, 1, 1]

    # create mask: true where pixel value is >= threshold
    mask = (image_tensor_float >= thresholds).bool()
    return mask

def auto_erode(mask, max_iter=10):
    """Ajuste automatiquement l'érosion en fonction de la taille tumorale"""
    orig_area = np.sum(mask)
    labeled_mask, num_features = label(mask)
    eroded_mask = np.zeros_like(mask)
    
    for feature in range(1, num_features + 1):
        component_mask = (labeled_mask == feature)
        for i in range(max_iter, 0, -1):
            eroded_component = scipy_binary_erosion(component_mask, iterations=i)
            if np.sum(eroded_component) >= 50:  # Minimum 50 pixels
                eroded_mask[eroded_component > 0] = 1
                break
        else:
            eroded_mask[component_mask > 0] = 1  # Fallback si trop petite
    
    return eroded_mask

def safe_kmeans(data, max_clusters=3):
    """Clustering adaptatif avec vérification des données"""
    if len(data) < 2:
        return np.zeros(len(data), dtype=int), [0]
    
    n_clusters = min(max_clusters, len(data))
    if n_clusters < 1:
        return np.zeros(len(data), dtype=int), [0]
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        kmeans = KMeans(n_clusters=n_clusters, n_init=10)
        labels = kmeans.fit_predict(data)
    return labels, kmeans.cluster_centers_

def calculate_necrosis_and_enhancement_V3(image_numpy, gtv_mask, sigma=1.0):
    # I recommand you to use a brats segmentator model nnUnet if you can. I had only T1Gado MRI modalities, so I had to approximate results (you need T1, T1gd, Flair, T2 in whole volume co-registred)
    # Prétraitement
    smoothed_image = gaussian_filter(image_numpy, sigma=sigma)
    
    # Érosion auto-ajustée
    eroded_gtv_mask = auto_erode(gtv_mask)
    
    # Extraction pixels avec vérification
    necrosis_pixels = smoothed_image[eroded_gtv_mask > 0].reshape(-1, 1)
    if necrosis_pixels.size == 0:
        necrosis_pixels = smoothed_image[gtv_mask > 0].reshape(-1, 1)
    
    # Clustering adaptatif
    labels_necrosis, centers_necrosis = safe_kmeans(necrosis_pixels)
    labels_enhancement, centers_enhancement = safe_kmeans(smoothed_image[gtv_mask > 0].reshape(-1, 1))
    
    # Création des masques
    necrosis_mask_before = np.zeros_like(gtv_mask, dtype=bool)
    if labels_necrosis.size > 0:
        necrosis_cluster = np.argmin(centers_necrosis)
        necrosis_mask_before[eroded_gtv_mask > 0] = (labels_necrosis == necrosis_cluster)
    
    enhancement_mask_before = np.zeros_like(gtv_mask, dtype=bool)
    if labels_enhancement.size > 0:
        enhancement_cluster = np.argmax(centers_enhancement)
        enhancement_mask_before[gtv_mask > 0] = (labels_enhancement == enhancement_cluster)
        
    # no overlaping sanity
    necrosis_mask_before = necrosis_mask_before & ~enhancement_mask_before

    # --- Watershed ---
    # On crée une image de "marqueurs" où la nécrose est 1 et le rehaussement est 2
    markers = np.zeros_like(gtv_mask, dtype=np.int32)
    markers[necrosis_mask_before] = 1  # Label pour la nécrose
    markers[enhancement_mask_before] = 2 # Label pour le rehaussement
    
    # L'algorithme va "inonder" le paysage de l'image lissée
    # en se limitant à l'intérieur de la GTV
    watershed_result = watershed(smoothed_image, markers, mask=gtv_mask, compactness=0.95)
    
    # --- Création des masques finaux ---
    necrosis_mask_after = (watershed_result == 1)
    enhancement_mask_after = (watershed_result == 2)
    
    # Retourner les masques avant et après pour la visualisation
    return necrosis_mask_before, enhancement_mask_before, necrosis_mask_after, enhancement_mask_after

def resize_mask(mask_tensor: torch.Tensor, 
                target_activation_shape: Tuple[int, ...]) -> torch.Tensor:
    """Resizes a 2D mask to the target spatial shape of an activation map."""
    # Ensure mask is [1, 1, H, W] and float for interpolation
    mask = mask_tensor.squeeze().unsqueeze(0).unsqueeze(0).float()
    target_spatial_shape = target_activation_shape[-2:]
    
    resized_mask = F.interpolate(
        mask, 
        size=target_spatial_shape, 
        mode='nearest'
    )
    # Return a boolean mask with shape [H_target, W_target]
    return resized_mask.squeeze().bool()