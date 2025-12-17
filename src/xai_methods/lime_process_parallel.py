import sys 
import os 
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), ('..'))))
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), ('../../'))))

from skimage.segmentation import slic
import numpy as np
import torch
from lime import lime_image
from src.utils.segmentation import calculate_mask
from src.utils.evaluating_model import predict_fn_generic
from functools import partial 
explainer = lime_image.LimeImageExplainer()

def generate_saliency_maps(iteration, preMRI_img, filled_mask, predict_fn, patient_class, model, device):
    """Joblib friendly (don't use it in a notebook directly)"""
    saliency_maps = []
    for n_segments in range(30, 277, 10):  # De 30 à 276 superpixels
        # print(f"iteration={iteration+1}, n_segments={n_segments}...")
        masked_image = preMRI_img.copy()
        masked_image[~filled_mask] = 0

        # Générer les superpixels
        segments = slic(
            masked_image, 
            n_segments=n_segments, 
            compactness=0.3, 
            start_label=1, 
            mask=filled_mask, 
            channel_axis=None
        )

        # Appliquer LIME
        predict_fn_lime = partial(predict_fn_generic, model=model, device=device)
        explanation = explainer.explain_instance(
            preMRI_img,
            predict_fn_lime,
            top_labels=2,
            hide_color=0,
            num_samples=100,
            segmentation_fn=lambda x: segments,
            random_seed=42
        )

        # Extraire le masque
        temp, mask = explanation.get_image_and_mask(
            label=patient_class,
            positive_only=True,
            num_features=10,
            hide_rest=False
        )

        saliency_maps.append(mask)
    
    return np.mean(saliency_maps, axis=0)