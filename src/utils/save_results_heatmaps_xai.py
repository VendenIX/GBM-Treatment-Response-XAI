import sys 
import os 
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), ('..'))))
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), ('../../'))))

from tqdm import tqdm
from src.xai_methods.xai_methods import gradcam_for_all_layers, LRP_DynamicTarget_SmoothedImage
import torch 
from src.utils.evaluating_model import get_convolutional_layers_modules
from matplotlib import colors
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.colorbar import ColorbarBase
import numpy as np 
from src.utils.segmentation import calculate_mask
from joblib import Parallel, delayed
from src.xai_methods.lime_process_parallel import generate_saliency_maps
from src.utils.evaluating_model import predict_fn_generic

def save_results_gradcam(outdir, technique, figAll, all_grayscale_cams, figLast, last_grayscale_cam, combined_cam, target_class):
    technique_dir = os.path.join(outdir, technique);
    os.makedirs(technique_dir, exist_ok=True);
    print(len(all_grayscale_cams)) # 57
    print(all_grayscale_cams[0].shape)
    np.savez_compressed(os.path.join(technique_dir, f'{technique}_all_layers_{target_class}.npz'), all_grayscale_cams);
    #figLast.savefig(os.path.join(technique_dir, f'{technique}_last_layer_altered_sigma_0_005_{target_class}.jpg'), format='jpg');
    #last_grayscale_cam_path_output = os.path.join(technique_dir, f'{technique}_last_layer_altered_sigma_0_005_{target_class}.npz')
    last_grayscale_cam_path_output = os.path.join(technique_dir, f'{technique}_last_layer_{target_class}.npz')
    np.savez_compressed(last_grayscale_cam_path_output, last_grayscale_cam);

def save_results_lrp(outdir, fig, raw_relevance, smooth_c0, smooth_c1):
    """
    Sauvegarde spécifique pour LRP : 
    - Raw relevance (brute)
    - Smoothed Evidence Class 0
    - Smoothed Evidence Class 1
    - Figure complète
    """
    technique_dir = os.path.join(outdir, "lrp-epsilonPlusFlat")
    os.makedirs(technique_dir, exist_ok=True)
    # save des données brutes (pour les métriques plus tard)
    np.savez_compressed(os.path.join(technique_dir, 'raw_relevance.npz'), raw_relevance)
    
    # save des données lissées (pour C0 et C1 séparément)
    np.savez_compressed(os.path.join(technique_dir, 'smooth_map_target_0.npz'), smooth_c0)
    np.savez_compressed(os.path.join(technique_dir, 'smooth_map_target_1.npz'), smooth_c1)
    
    # save de la figure de visualisation (Les 3 panneaux)
    if fig:
        fig.savefig(os.path.join(technique_dir, 'lrp_visualization_panel.jpg'), format='jpg', bbox_inches='tight')
        plt.close(fig) # Important de fermer la figure pour libérer la mémoire

def save_results_lime(outdir, combined_saliency_c0, combined_saliency_c1):
    """Sauvegarde les résultats LIME pour les deux classes"""
    technique_dir = os.path.join(outdir, "LIME")
    os.makedirs(technique_dir, exist_ok=True)
    
    # save numpy pur 
    np.savez_compressed(os.path.join(technique_dir, 'combined_saliency_0.npz'), combined_saliency_c0)
    np.savez_compressed(os.path.join(technique_dir, 'combined_saliency_1.npz'), combined_saliency_c1)

    # debug
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(combined_saliency_c0, cmap='jet')
    ax[0].set_title('LIME Class 0')
    ax[1].imshow(combined_saliency_c1, cmap='jet')
    ax[1].set_title('LIME Class 1')
    plt.tight_layout()
    fig.savefig(os.path.join(technique_dir, "lime_preview.jpg"))
    plt.close(fig)

def process_all_patients(test_dataset, outdir, model, device, methods=["GradCAM","LRP","LIME"]):
    results = []
    os.makedirs(outdir, exist_ok=True)
    print("Calculating : " , [str(method) for method in methods])
    for i in tqdm(range(len(test_dataset))):
        patient = test_dataset[i]
        
        patient_id = patient["patient"]
        slice_id = patient["slice"]
        
        patient_dir = os.path.join(outdir, str(patient_id))
        slice_dir = os.path.join(patient_dir, str(slice_id))
        os.makedirs(slice_dir, exist_ok=True)
        
        img_tensor = patient["preMRI"].clone().detach().unsqueeze(0).float().to(device)

        """
        # for the robutsness metric
        sigma = 0.005
        noise = torch.randn_like(img_tensor) * sigma
        perturbed_img = img_tensor + noise
        """

        image_numpy = patient["preMRI"].squeeze().cpu().numpy()
        #print(image_numpy.shape)
        #image_rgb = np.repeat(image_numpy[:, :, np.newaxis], 3, axis=2).astype(np.float32) / np.max(image_numpy)
        all_conv_layers = get_convolutional_layers_modules(model)
        target = None

        """
        prediction = patient["prediction"]
        if prediction == 0:
            target = [lambda x: -x]
        else:
            target = [lambda x: x]
        """

        #noise = torch.randn_like(img_tensor) * 0.15 
        #perturbed_img = torch.clamp(img_tensor + noise, 0, 1) # garder les valeurs dans [0, 1]


        # GradCAM
        if "GradCAM" in methods:
            # class 0 gradcam 
            print("Processing GradCAM Class 0")
            target = [lambda x: -x]
            target_class = 0

            figAll, all_grayscale_cams, figLast, last_grayscale_cam = gradcam_for_all_layers(model, img_tensor, image_numpy, all_conv_layers, target);
            save_results_gradcam(slice_dir, 'gradcam', None, all_grayscale_cams, figLast, last_grayscale_cam, None, target_class);
            # class 1 gradcam
            target = [lambda x: x]
            target_class = 1
            print("Processing GradCAM Class 1")
            figAll, all_grayscale_cams, figLast, last_grayscale_cam = gradcam_for_all_layers(model, img_tensor, image_numpy, all_conv_layers, target);
            save_results_gradcam(slice_dir, 'gradcam', None, all_grayscale_cams, figLast, last_grayscale_cam, None, target_class);
        # LRP 
        if "LRP" in methods:
            print("Processing LRP both classes")
            fig, raw_rel, smooth_c0, smooth_c1, img_viz, prob, pred_cl, pred_typ = LRP_DynamicTarget_SmoothedImage(
                patient, 
                image_numpy, 
                model, 
                device
            )
            save_results_lrp(slice_dir, fig, raw_rel, smooth_c0, smooth_c1)
                

        # LIME
        if "LIME" in methods:
            filled_mask, _ = calculate_mask(image_numpy)
            
            """
            sigma = 0.005
            noise = np.random.randn(*image_numpy.shape) * sigma
            perturbed_img = image_numpy + noise
            """
            # c. Calcul Parallèle pour Classe 0
            # Note : prefer="threads" est souvent mieux si le predict_fn utilise le GPU (via Torch)
            # car "processes" essaie de pickler le modèle entier ce qui est lent/impossible.
            print("Processing LIME class 0")
            maps_c0 = Parallel(n_jobs=32, prefer="threads")(
                delayed(generate_saliency_maps)(iter_idx, image_numpy, filled_mask, predict_fn_generic, 0, model, device) 
                for iter_idx in range(1)
            )
            combined_lime_c0 = np.mean(maps_c0, axis=0)
            combined_lime_c0[~filled_mask] = 0 # Clean background

            # d. Calcul Parallèle pour Classe 1
            print("Processing LIME class 1")
            maps_c1 = Parallel(n_jobs=32, prefer="threads")(
                delayed(generate_saliency_maps)(iter_idx, image_numpy, filled_mask, predict_fn_generic, 1, model, device) 
                for iter_idx in range(3)
            )
            combined_lime_c1 = np.mean(maps_c1, axis=0)
            combined_lime_c1[~filled_mask] = 0 # Clean background
            
            save_results_lime(slice_dir, combined_lime_c0, combined_lime_c1)

        #figAll, all_grayscale_cams, figLast, last_grayscale_cam = gradcamplusplus_for_all_layers(model, img_tensor, image_numpy, all_conv_layers, target);
        #save_results(slice_dir, 'gradcampp', figAll, all_grayscale_cams, figLast, last_grayscale_cam, combined_cam, target_class);
        
        # GradCAM++
        #figAll, all_grayscale_cams, figLast, last_grayscale_cam = gradcamplusplus_for_all_layers(model, img_tensor, image_numpy, all_conv_layers, target);
        #save_results(slice_dir, 'gradcampp', figAll, all_grayscale_cams, figLast, last_grayscale_cam, combined_cam);
        
        # GradCAM Element Wise
        #figAll, all_grayscale_cams, figLast, last_grayscale_cam = gradcamelementwise_for_all_layers(model, img_tensor, image_numpy, all_conv_layers, target);
        #save_results(slice_dir, 'gradcamelementwise', figAll, all_grayscale_cams, figLast, last_grayscale_cam, combined_cam);
        
        # XGradCAM
        #figAll, all_grayscale_cams, figLast, last_grayscale_cam = xgradcam_for_all_layers(model, img_tensor, image_numpy, all_conv_layers, target);
        #save_results(slice_dir, 'xgradcam', figAll, all_grayscale_cams, figLast, last_grayscale_cam, combined_cam);
        
        # HiResCAM
        #figAll, all_grayscale_cams, figLast, last_grayscale_cam = hirescam_for_all_layers(model, img_tensor, image_numpy, all_conv_layers, target);
        #save_results(slice_dir, 'hirescam', figAll, all_grayscale_cams, figLast, last_grayscale_cam, combined_cam);
        
        plt.close('all')  # Fermer toutes les figures pour libérer de la mémoire
    
    return results

"""
# Appeler la fonction pour traiter tous les patients du test_dataset
results = process_all_patients(test_dataset, outdir, model, device);
"""