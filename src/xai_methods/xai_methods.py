import numpy as np 
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from matplotlib import colors
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.colorbar import ColorbarBase
import torch 
from tqdm import tqdm
from src.utils.evaluating_model import predict_single_patient
from torchvision.models.resnet import Bottleneck as ResNetBottleneck, BasicBlock

from zennit.canonizers import SequentialMergeBatchNorm, AttributeCanonizer, CompositeCanonizer
from zennit.layer import Sum
from zennit.composites import EpsilonPlusFlat
from scipy.ndimage import gaussian_filter
from zennit.attribution import Gradient
from zennit.image import imgify
from src.xai_methods.lime_process_parallel import generate_saliency_maps

def gradcam_for_all_layers(model, img_tensor, image_numpy, conv_layers_dict, targets, cols=6):
    # Convertir l'image en niveaux de gris en RGB
    image_rgb = np.repeat(image_numpy[:, :, np.newaxis], 3, axis=2) # only for viz
    image_rgb = image_rgb.astype(np.float32) / np.max(image_rgb)
    
    # Initialiser la figure
    num_layers = len(conv_layers_dict)
    rows = (num_layers + cols - 1) // cols
    figAll, axes = plt.subplots(rows, cols, figsize=(20, 3 * rows))
    axes = axes.flatten()

    all_grayscale_cams = []
    last_grayscale_cam = None  # Pour stocker la dernière carte de saillance
    loop_iterator = tqdm(conv_layers_dict.items(), desc="Extracting GradCAM layers", unit="layer")
    #for i, (layer_name, layer_module) in tqdm(enumerate(conv_layers_dict.items())):
    for i, (layer_name, layer_module) in enumerate(loop_iterator):
        with GradCAM(model=model, target_layers=[layer_module]) as cam:
            grayscale_cam = cam(input_tensor=img_tensor, targets=targets)
            grayscale_cam = grayscale_cam[0, :]  # Sélectionner la première carte de chaleur
            last_grayscale_cam = grayscale_cam 
            all_grayscale_cams.append(grayscale_cam)
        visualization = show_cam_on_image(image_rgb, grayscale_cam, use_rgb=True)
        
        # Afficher la carte de chaleur
        axes[i].imshow(visualization)
        axes[i].set_title(f"Layer: {layer_name}")
        axes[i].axis('off')
        del cam
        torch.cuda.empty_cache()
    # Supprimer les axes vides
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    plt.tight_layout()
    plt.close()

    # Créer la figure pour la dernière carte de saillance
    figLast, axLast = plt.subplots(figsize=(5, 5))
    visualization_last = show_cam_on_image(image_rgb, last_grayscale_cam, use_rgb=True)
    axLast.imshow(visualization_last)
    axLast.set_title("Last Layer")
    axLast.axis('off')
    
    plt.tight_layout()
    
    plt.close()
    return figAll, all_grayscale_cams, figLast, last_grayscale_cam

class CustomResNetBottleneckCanonizer(AttributeCanonizer):
    '''Canonizer specifically for Bottlenecks of your custom ResNet model.'''
    def __init__(self):
        super().__init__(self._attribute_map)

    @classmethod
    def _attribute_map(cls, name, module):
        '''Create a forward function and a Sum module to overload as new attributes for module.

        Parameters
        ----------
        name : string
            Name by which the module is identified.
        module : obj:`torch.nn.Module`
            Instance of a module. If this is a Bottleneck layer, the appropriate attributes to overload are returned.

        Returns
        -------
        None or dict
            None if `module` is not an instance of Bottleneck, otherwise the appropriate attributes to overload onto
            the module instance.
        '''
        if isinstance(module, ResNetBottleneck):
            attributes = {
                'forward': cls.forward.__get__(module),
                'canonizer_sum': Sum(),
            }
            return attributes
        return None

    @staticmethod
    def forward(self, x):
        '''Modified Bottleneck forward for your custom ResNet.'''
        shortcut = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.drop_block(x)
        x = self.act2(x)
        x = self.aa(x)

        x = self.conv3(x)
        x = self.bn3(x)

        if self.se is not None:
            x = self.se(x)

        if self.drop_path is not None:
            x = self.drop_path(x)

        if self.downsample is not None:
            shortcut = self.downsample(shortcut)

        x = torch.stack([shortcut, x], dim=-1)
        x = self.canonizer_sum(x)

        x = self.act3(x)

        return x

class CustomResNetBasicBlockCanonizer(AttributeCanonizer):
    '''Canonizer specifically for BasicBlocks of your custom ResNet model.'''
    def __init__(self):
        super().__init__(self._attribute_map)

    @classmethod
    def _attribute_map(cls, name, module):
        '''Create a forward function and a Sum module to overload as new attributes for module.

        Parameters
        ----------
        name : string
            Name by which the module is identified.
        module : obj:`torch.nn.Module`
            Instance of a module. If this is a BasicBlock layer, the appropriate attributes to overload are returned.

        Returns
        -------
        None or dict
            None if `module` is not an instance of BasicBlock, otherwise the appropriate attributes to overload onto
            the module instance.
        '''
        if isinstance(module, BasicBlock):
            attributes = {
                'forward': cls.forward.__get__(module),
                'canonizer_sum': Sum(),
            }
            return attributes
        return None

    @staticmethod
    def forward(self, x):
        '''Modified BasicBlock forward for your custom ResNet.'''
        shortcut = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.drop_block(x)
        x = self.act1(x)
        x = self.aa(x)

        x = self.conv2(x)
        x = self.bn2(x)

        if self.se is not None:
            x = self.se(x)

        if self.drop_path is not None:
            x = self.drop_path(x)

        if self.downsample is not None:
            shortcut = self.downsample(shortcut)

        x = torch.stack([shortcut, x], dim=-1)
        x = self.canonizer_sum(x)

        x = self.act2(x)

        return x
        
class ResNetCanonizerCustom(CompositeCanonizer):
    '''Canonizer for torchvision.models.resnet* type models. This applies SequentialMergeBatchNorm, as well as
    add a Sum module to the Bottleneck modules and overload their forward method to use the Sum module instead of
    simply adding two tensors, such that forward and backward hooks may be applied.'''
    def __init__(self):
        super().__init__((
            SequentialMergeBatchNorm(),
            CustomResNetBottleneckCanonizer(),
            CustomResNetBasicBlockCanonizer(),
        ))

def LRP_DynamicTarget_SmoothedImage(patient, image_numpy, model, device):
    # 1. Préparation : Batch double [Image, Image]
    img_tensor = torch.tensor(image_numpy).float().to(device)
    if img_tensor.ndim == 2: img_tensor = img_tensor.unsqueeze(0)
    if img_tensor.ndim == 3: img_tensor = img_tensor.unsqueeze(0)
    
    batch_input = torch.cat([img_tensor, img_tensor], dim=0) # Shape (2, C, H, W)
    
    # 2. Config Zennit
    canonizer = ResNetCanonizerCustom()
    composite = EpsilonPlusFlat(canonizers=[canonizer], epsilon=1e-6)
    
    # 3. Définition de la cible dynamique (CORRECTION ICI)
    def gradient_target(output):
        # Image 0 : On veut expliquer la Classe 0 -> On minimise la sortie (Target = -1)
        # Image 1 : On veut expliquer la Classe 1 -> On maximise la sortie (Target = +1)
        return torch.tensor([[-1.0], [1.0]], device=output.device)


    # Calcul LRP
    model.eval()
    with Gradient(model=model, composite=composite) as attributor:
        # On passe la fonction corrigée
        output, attribution = attributor(batch_input, attr_output=gradient_target)
    
    # Récupération des résultats
    relevance_c0 = attribution[0].sum(0).cpu().numpy()
    relevance_c1 = attribution[1].sum(0).cpu().numpy()
    
    # Récupération de la prédiction (Adaptée 1 ou 2 sorties)
    output_np = output.detach().cpu().numpy()
    if output.shape[1] == 1:
        # Sigmoid
        prob_c1 = torch.sigmoid(output[0]).item()
        probs = [1 - prob_c1, prob_c1]
    else:
        # Softmax
        probs = torch.softmax(output[0], dim=0).cpu().numpy()
        
    pred_class = np.argmax(probs)
    prob_pred = probs[pred_class]
    
    # Lissage (Visualisation)
    def process_map(rel_map):
        # On garde les contributions positives (ce qui "vote" pour la cible)
        pos_part = np.maximum(0, rel_map) 
        sigma = 3
        smooth = gaussian_filter(pos_part, sigma=sigma)
        # Normalisation safe
        val_min, val_max = smooth.min(), smooth.max()
        if val_max - val_min > 1e-9:
            smooth = (smooth - val_min) / (val_max - val_min)
        return smooth

    smooth_c0_display = process_map(relevance_c0)
    smooth_c1_display = process_map(relevance_c1)

    raw_relevance_to_save = relevance_c1 if pred_class == 1 else relevance_c0

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    axes[0].imshow(image_numpy, cmap='gray')
    axes[0].set_title(f'MRI (Pred: C{pred_class} | {prob_pred:.2f})')
    axes[0].axis('off')
    
    axes[1].imshow(image_numpy, cmap='gray')
    axes[1].imshow(smooth_c0_display, cmap='jet', alpha=0.5)
    axes[1].set_title('Evidence FOR Class 0 (Control)')
    axes[1].axis('off')
    
    axes[2].imshow(image_numpy, cmap='gray')
    axes[2].imshow(smooth_c1_display, cmap='jet', alpha=0.5)
    axes[2].set_title('Evidence FOR Class 1 (Tumor)')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.close() 
    
    return fig, raw_relevance_to_save, smooth_c0_display, smooth_c1_display, None, prob_pred, pred_class, "LRP"
    # /!\ WE VISUALIZE THE GAUSSIAN VERSION  (smooth_c0_display & smooth_c1_display) BUT WE USE THE ORIGINAL FOR METRICS (raw_relevance_np)