import os
import random
from typing import Literal, Optional, Tuple

import lightning as L
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from imblearn.over_sampling import RandomOverSampler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms.v2 import (CenterCrop, Compose, ConvertImageDtype,
                                       Lambda, Resize, ToImage, ToDtype)
from torchvision.transforms.v2 import functional as F


class MRI_Dataset(Dataset):

    def __init__(self, dataset: pd.DataFrame, dataset_path,
                 task: Literal["autoencoder", "generation", "conditional_generation", "only_pre", "only_post"],
                 data_augmentation: bool = False,
                 process_transform: Optional[transforms.Compose] = None,
                 normalization_transform: Optional[dict] = None) -> None:
        self.data = dataset

        # assert that only one type of transformation is provided
        # either a specific transformation for each patient or the same transformation for all patient

        if task == 'classification':
            assert all(elem in self.data.columns for elem in ['preMRI'])
        else:
            print(f'task: {task} not supported')
            raise NotImplementedError

        self.dataset_path = dataset_path
        self.skull_masks_path = "skull_masks"           #"../../NOUVEAU MODELE Normalise/masks_rehaussement_necrosis_test"
        self.necrosis_rehaussement_masks_path = "../outputs/2_rois_segmentation/masks/"
        self.task = task
        self.data_augmentation = data_augmentation
        self.process_transform = process_transform
        self.normalization_transform = normalization_transform

    def __len__(self) -> int:
        return len(self.data)

    def __load_img(self, patient: str, slice_: str, img_column_name: str, idx: int):
        img_path = os.path.join(self.dataset_path, patient, slice_, self.data.iloc[idx][img_column_name] + '.gz')
        #print("self.dataset_path", self.dataset_path)
        #print("img_path", img_path)
        img = nib.load(img_path).get_fdata()
        return img
    
    def __load_gtv(self, patient: str, slice_: str):
        # Recherche du fichier GTV dans le répertoire du patient
        patient_dir = os.path.join(self.dataset_path, patient, slice_)
        gtv_files = [f for f in os.listdir(patient_dir) if "GTV" in f and f.endswith('.nii.gz')]

        if not gtv_files:
            return None  # Aucun fichier GTV trouvé

        # Charger le premier fichier GTV trouvé (si plusieurs fichiers existent)
        gtv_path = os.path.join(patient_dir, gtv_files[0])
        gtv_mask = nib.load(gtv_path).get_fdata()
        return gtv_mask

    def __load_brain(self, patient: str, slice_: str):
        # Recherche du fichier GTV dans le répertoire du patient
        patient_dir = os.path.join(self.dataset_path, patient, slice_)
        brain_files = [f for f in os.listdir(patient_dir) if "brain" in f and f.endswith('.nii.gz')]

        if not brain_files:
            return None  # Aucun fichier GTV trouvé

        # Charger le premier fichier GTV trouvé (si plusieurs fichiers existent)
        brain_path = os.path.join(patient_dir, brain_files[0])
        brain_mask = nib.load(brain_path).get_fdata()
        return brain_mask

    """
    def __load_skull(self, patient: str, slice_: str):
        # Charger le fichier de masque de crâne
        skull_mask_path = os.path.join(self.skull_masks_path, f"{patient}_{slice_}_skull.nii")
        if not os.path.exists(skull_mask_path):
            return None  # Aucun fichier de masque de crâne trouvé

        skull_mask = nib.load(skull_mask_path).get_fdata()
        return torch.from_numpy(skull_mask).float()
    """

    def __load_necrosis(self, patient: str, slice_: str):
        # Charger le fichier de masque de crâne
        necrosis_mask_path = os.path.join(self.necrosis_rehaussement_masks_path, f"{patient}",f"{slice_}","necrosis_mask.npz")
        if not os.path.exists(necrosis_mask_path):
            return None  # Aucun fichier de masque de crâne trouvé
        necrosis_mask = np.load(necrosis_mask_path)["mask"]
        return torch.from_numpy(necrosis_mask).float()        

    def __load_rehaussement(self, patient: str, slice_: str):
        # Charger le fichier de masque de crâne
        rehaussement_mask_path = os.path.join(self.necrosis_rehaussement_masks_path, f"{patient}",f"{slice_}","enhancement_mask.npz")
        if not os.path.exists(rehaussement_mask_path):
            return None  # Aucun fichier de masque de crâne trouvé
        rehaussement_mask = np.load(rehaussement_mask_path)["mask"]
        return torch.from_numpy(rehaussement_mask).float()            

    def __load_additional_info(self, idx: int):
        logit = float(self.data.iloc[idx]['logit'])
        prediction = int(self.data.iloc[idx]['prediction'])
        pred_type = str(self.data.iloc[idx]['pred_type'])
        local_accuracy = float(self.data.iloc[idx]['local_accuracy'])
        return logit, prediction, pred_type, local_accuracy


    def __getitem__(self, idx) -> dict:
        """
        return a tupple of our 3 images
        """
        patient = str(self.data.iloc[idx]['patient'])
        slice_ = str(self.data.iloc[idx]['slice'])
        class_ = int(self.data.iloc[idx]['class'])
        surgery_class_ = str(self.data.iloc[idx]['surgery_class'])
        oms_class_ = int(self.data.iloc[idx]['oms'])
        logit, prediction, pred_type, local_accuracy = self.__load_additional_info(idx)

        # sample if we operate a random data augmentation for this data sample
        # thus allowing us to apply the same data augmentation to all our modality
        sample_random_transform = random.random() > 0.5

        if self.task == 'classification':
            images_types = ['preMRI']
        elif self.task == 'conditional_generation':
            images_types = ['preMRI', 'treatment']
        else:
            raise NotImplementedError

        imgs = {}
        for images_type in images_types:
            imgs[images_type] = self.__load_img(patient, slice_, images_type, idx)
            if self.process_transform is not None:
                imgs[images_type] = self.process_transform(imgs[images_type])
            if self.normalization_transform is not None:
                imgs[images_type] = self.normalization_transform[str(images_type)][str(patient)](imgs[images_type])
            if self.data_augmentation and sample_random_transform:
                imgs[images_type] = F.vertical_flip(imgs[images_type])

                # Charger le masque GTV s'il existe
        gtv_mask = self.__load_gtv(patient, slice_)
        #skull_mask = self.__load_skull(patient, slice_)
        necrosis_mask = self.__load_necrosis(patient, slice_)
        rehaussement_mask = self.__load_rehaussement(patient, slice_)
        brain_mask = self.__load_brain(patient, slice_)
                                       
        if gtv_mask is not None and self.process_transform is not None:
            gtv_mask = self.process_transform(gtv_mask)

        #if skull_mask is not None and self.process_transform is not None:
        #    skull_mask = self.process_transform(skull_mask)

        if necrosis_mask is not None and self.process_transform is not None:
            necrosis_mask = self.process_transform(necrosis_mask)

        if rehaussement_mask is not None and self.process_transform is not None:
            rehaussement_mask = self.process_transform(rehaussement_mask)
        
        if brain_mask is not None and self.process_transform is not None:
            brain_mask = self.process_transform(brain_mask)

        # Ajouter la clé 'GTV' si le masque est disponible
        if gtv_mask is not None:
            imgs['GTV'] = gtv_mask
            
        #if skull_mask is not None:
        #    imgs['Skull'] = skull_mask

        if necrosis_mask is not None:
            imgs['Necrosis'] = necrosis_mask

        if rehaussement_mask is not None:
            imgs['Enhancement'] = rehaussement_mask

        if brain_mask is not None:
            imgs['Brain'] = brain_mask
        
        return {
            **imgs,
            'class': torch.tensor(class_),
            'surgery class': surgery_class_,
            'oms class': torch.tensor(oms_class_),
            'patient': patient,
            'slice': slice_,
            'logit': logit,
            'prediction': prediction,
            'pred_type': pred_type,
            'local_accuracy': local_accuracy
        }

class MRIDataModule(L.LightningDataModule):

    def __init__(self, dataset_path: str,
                 manifest_filename: Optional[str] = None,
                 manifest_train: Optional[str] = None,
                 manifest_val: Optional[str] = None,
                 manifest_test: Optional[str] = None,
                 batch_size: int = 9,
                 task: Literal["autoencoder", "generation", "conditional_generation", "only_pre", "only_post", "classification"] = "classification",
                 normalization: Optional[str] = None,
                 train_val_test_shuffle: Tuple[bool, bool, bool] = (True, False, False),
                 train_val_test_split: Tuple[float, float, float] = (0.8, 0.1, 0.1),
                 crop_size: Optional[int] = None,
                 resize_size: Optional[int] = None,
                 tanh_range: bool = False,
                 data_augmentation: bool = False,
                 weighted_sample: bool = False,
                 balance_test_classes: bool = False,  # Nouveau paramètre
                 seed: Optional[int] = None,
                 verbose: bool = False,
                 num_workers=None):
        super().__init__()
        self.balance_test_classes = balance_test_classes
        
        assert normalization is None or normalization in ["threshold", "max", "intensity"]
        assert task in ["autoencoder", "generation", "conditional_generation", "only_pre", "only_post", "classification"]

        self.__batch_size = batch_size
        self.__task = task
        self.__num_workers = num_workers if num_workers is not None else batch_size * 2
        self.__dataset_path = dataset_path
        
        # Gestion des manifests
        self.__manifest_filename = manifest_filename
        self.__manifest_train = manifest_train
        self.__manifest_val = manifest_val
        self.__manifest_test = manifest_test
        
        self.__crop_size = crop_size
        self.__resize_size = resize_size
        self.__normalization = normalization
        self.__tanh_range = tanh_range
        self.__data_augmentation = data_augmentation
        self.__train_val_test_shuffle = train_val_test_shuffle
        self.__train_val_test_split = train_val_test_split
        self.verbose = verbose
        self.__weighted_sample = weighted_sample
        
        self.__train_set, self.__val_set, self.__test_set = None, None, None
        self.__df_data = None
        self.__df_train_set = None
        self.__df_val_set = None 
        self.__df_test_set = None 

        if seed is not None:
            np.random.seed(seed)

    def prepare_data(self):
        pass

    def __get_threshold_set_values(self, images_type: str, margin: float = 0.002, ):
        """
        return the max value in which a specific % of all the images of the train set are include
        margin: % of value which are not include in the range returned
        """
        assert images_type in ['preMRI', 'treatment', 'postMRI']
        histo = torch.zeros((1, 2 ** 16))
        if self.__task == 'autoencoder':
            for i in range(len(self.__df_train_set)):
                if self.__df_train_set.iloc[i]['type'] == images_type:
                    mri_img = self.__train_set[i]
                    histo += torch.histc(mri_img, min=0, max=2 ** 16 - 1, bins=2 ** 16) / (512 * 512)
        elif self.__task == 'generation':
            for pre_mri, post_mri, _ in self.__train_set:
                if images_type == 'preMRI':
                    histo += torch.histc(pre_mri, min=0, max=2 ** 16 - 1, bins=2 ** 16) / (512 * 512)
                elif images_type == 'postMRI':
                    histo += torch.histc(post_mri, min=0, max=2 ** 16 - 1, bins=2 ** 16) / (512 * 512)
        elif self.__task == 'conditional_generation':
            for pre_mri, treatment, post_mri, _ in self.__train_set:
                if images_type == 'preMRI':
                    histo += torch.histc(pre_mri, min=0, max=2 ** 16 - 1, bins=2 ** 16) / (512 * 512)
                elif images_type == 'treatment':
                    histo += torch.histc(treatment, min=0, max=2 ** 16 - 1, bins=2 ** 16) / (512 * 512)
                elif images_type == 'postMRI':
                    histo += torch.histc(post_mri, min=0, max=2 ** 16 - 1, bins=2 ** 16) / (512 * 512)
        elif self.__task == 'only_pre':
            for pre_mri, _ in self.__train_set:
                histo += torch.histc(pre_mri, min=0, max=2 ** 16 - 1, bins=2 ** 16) / (512 * 512)
        elif self.__task == 'only_post':
            for post_mri, _ in self.__train_set:
                histo += torch.histc(post_mri, min=0, max=2 ** 16 - 1, bins=2 ** 16) / (512 * 512)

        elif self.__task == 'classification':
            for pre_mri in self.__train_set:
                histo += torch.histc(pre_mri[0], min=0, max=2 ** 16 - 1, bins=2 ** 16) / (512 * 512)
        histo /= len(self.__train_set)

        sum_proportion_level = .0
        level = 0
        for i, bin_ in enumerate(histo[0]):
            sum_proportion_level += bin_
            if sum_proportion_level > (histo.sum().item() - margin):
                level = i
                break
        print(f"{images_type}: {(1 - margin) * 100:.2f}% values are contain between [0, {level}]")
        return level

    def __get_patient_white_matter_peak(self, id_patient: int, images_type: str):
        """
        return the white matter peak of the patient
        this value is compute on all the dataset (train + val + test) as it only depends on the patient itself
        """
        bins = 2**16
        max_range_histogram = 2**16
        size_img = 512 * 512
        max_black_threshold_proportion = 0.02
        mean_histogram = np.zeros(bins)

        patient_images = self.__df_data[self.__df_data['patient'] == id_patient]

        # we check that we have images for the patient
        # if that not the case it means that our code as an issue
        # because the patient id we are using should come from df_data
        assert not patient_images.empty

        if self.__task == 'autoencoder':
            for i in range(len(patient_images)):
                if patient_images.iloc[i]['type'] == images_type:
                    mri_img, _ = self.__dataset[i]
                    histogram, _ = np.histogram(mri_img.ravel(), bins=bins, range=(0, max_range_histogram))
                    mean_histogram += histogram
        elif self.__task == 'generation':
            for i in range(len(patient_images)):
                pre_mri, post_mri, _ = self.__dataset[i]
                if images_type == 'preMRI':
                    histogram, _ = np.histogram(pre_mri.ravel(), bins=bins, range=(0, max_range_histogram))
                elif images_type == 'postMRI':
                    histogram, _ = np.histogram(post_mri.ravel(), bins=bins, range=(0, max_range_histogram))
                else:
                    continue
                mean_histogram += histogram
        elif self.__task == 'conditional_generation':
            for i in range(len(patient_images)):
                pre_mri, treatment, post_mri, _ = self.__dataset[i]
                if images_type == 'preMRI':
                    histogram, _ = np.histogram(pre_mri.ravel(), bins=bins, range=(0, max_range_histogram))
                elif images_type == 'treatment':
                    histogram, _ = np.histogram(treatment.ravel(), bins=bins, range=(0, max_range_histogram))
                elif images_type == 'postMRI':
                    histogram, _ = np.histogram(post_mri.ravel(), bins=bins, range=(0, max_range_histogram))
                else:
                    continue
                mean_histogram += histogram
        elif self.__task == 'only_pre':
            for i in range(len(patient_images)):
                pre_mri, _ = self.__dataset[i]
                histogram, _ = np.histogram(pre_mri.ravel(), bins=bins, range=(0, max_range_histogram))
                mean_histogram += histogram
        elif self.__task == 'only_post':
            for i in range(len(patient_images)):
                post_mri, _ = self.__dataset[i]
                histogram, _ = np.histogram(post_mri.ravel(), bins=bins, range=(0, max_range_histogram))
                mean_histogram += histogram
        elif self.__task == 'classification':
            for i in range(len(patient_images)):
                pre_mri, _ = self.__dataset[i]
                histogram, _ = np.histogram(pre_mri.ravel(), bins=bins, range=(0, max_range_histogram))
                mean_histogram += histogram
        mean_histogram /= len(self.__df_data[self.__df_data['patient'] == id_patient])

        # retrieve the maximum index which correspond to a black threshold determine
        black_peak_index = np.where(mean_histogram > (max_black_threshold_proportion * size_img))[0].max()
        after_black_peak_index = black_peak_index + (np.gradient(mean_histogram)[black_peak_index:] > 0)[1:].argmax()
        index_white_matter_peak = after_black_peak_index + mean_histogram[after_black_peak_index:].argmax()
        print(f'patient: {id_patient}, index_white_matter_peak: {index_white_matter_peak}')
        return index_white_matter_peak

    def __get_patient_max_value(self, id_patient: int, images_type: str):
        patient_images = self.__df_data[self.__df_data['patient'] == id_patient]

        dataset_patient = MRI_Dataset(dataset=patient_images,
                                      dataset_path=self.__dataset_path,
                                      task=self.__task,
                                      data_augmentation=False,
                                      process_transform=self.__get_process_transform(),
                                      normalization_transform=None)

        assert not patient_images.empty
        max_value = 0


        if self.__task == 'conditional_generation':
            for i in range(len(patient_images)):
                pre_mri = dataset_patient[i]['preMRI']
                treatment = dataset_patient[i]['treatment']
                if images_type == 'preMRI':
                    max_value = pre_mri.max() if pre_mri.max() > max_value else max_value
                elif images_type == 'treatment':
                    max_value = treatment.max() if treatment.max() > max_value else max_value
                else:
                    raise ValueError
        elif self.__task == 'classification':
            for i in range(len(patient_images)):
                pre_mri = dataset_patient[i]['preMRI']
                max_value = pre_mri.max() if pre_mri.max() > max_value else max_value
        else:
            raise NotImplementedError

        return max_value

    def __get_transform_threshold(self, threshold_value):
        return [
            Lambda(lambda x: x / threshold_value),  # [0, range] --> ~ [0, 1]
        ]

    def __get_transform_intensity_norm(self, patient_white_matter_peak, threshold_value):
        new_wm_peak_index = 300
        return [
            Lambda(lambda x: x * (new_wm_peak_index / patient_white_matter_peak)),
            # Lambda(lambda x: torch.where(x > threshold_value, torch.tensor(threshold_value, dtype=x.dtype), x)),
            Lambda(lambda x: x / threshold_value),  # [0, range] --> ~ [0, 1]
        ]

    def __get_transform_max_norm(self, max_value_patient: float):
        assert max_value_patient != 0
        return [Lambda(lambda x: x / max_value_patient)]

    def __get_no_normalization(self):
        return [Lambda(lambda x: x)]

    def __get_normalization_transform(self, normalization: list):
        return Compose([
            *normalization,
            Lambda(lambda x: x * 2 - 1) if self.__tanh_range else Lambda(lambda x: x)  # [0, 1] --> [-1, 1]
        ])

    def __get_process_transform(self):
        """
        process_transform: common operation apply to every type of data
        """
        return Compose([
            Compose([ToImage(), ToDtype(torch.float32, scale=True)]),
            CenterCrop(self.__crop_size) if self.__crop_size is not None else Lambda(lambda x: x),
            Resize(self.__resize_size) if self.__resize_size is not None else Lambda(lambda x: x),
            ConvertImageDtype(torch.float32),
            Lambda(lambda x: torch.where(x < 0, torch.tensor(0, dtype=x.dtype), x))
        ])

    
    def setup(self, stage: str):
        """
        Prépare les datasets. Supporte deux modes :
        1. Fichiers séparés (train/val/test) -> Chargement direct.
        2. Fichier unique -> Split aléatoire.
        """
        
        # MODE 1 : Fichiers séparés fournis
        if self.__manifest_train and self.__manifest_val and self.__manifest_test:
            if self.verbose: print("Loading explicit train/val/test manifests...")
            
            self.__df_train_set = pd.read_csv(os.path.join(self.__manifest_train), delimiter=';')
            self.__df_val_set = pd.read_csv(os.path.join(self.__manifest_val), delimiter=';')
            self.__df_test_set = pd.read_csv(os.path.join(self.__manifest_test), delimiter=';')
            
            # Important : On reconstruit df_data complet pour les fonctions de normalisation globales
            self.__df_data = pd.concat([self.__df_train_set, self.__df_val_set, self.__df_test_set], ignore_index=True)
            
            # On récupère tous les patients pour la boucle de normalisation
            patients = self.__df_data['patient'].unique()

        # MODE 2 : Fichier unique à splitter (Legacy)
        elif self.__manifest_filename:
            if self.verbose: print(f"Loading single manifest {self.__manifest_filename} and splitting...")
            
            self.__df_data = pd.read_csv(os.path.join(self.__manifest_filename), delimiter=';')
            patients = self.__df_data['patient'].unique()
        
            # Récupérer les proportions
            p_train, p_val, p_test = self.__train_val_test_split
            assert round(p_train + p_val + p_test, 2) == 1.0, "Proportions must sum to 1.0"
        
            # Split aléatoire par patient
            indices_split = np.random.rand(len(patients))
            train_mask = indices_split < p_train
            val_mask = (p_train < indices_split) & (indices_split < p_train + p_val)
            test_mask = (p_train + p_val < indices_split) & (indices_split < p_train + p_val + p_test)
        
            train_patients = patients[train_mask]
            val_patients = patients[val_mask]
            test_patients = patients[test_mask]
        
            self.__df_train_set = self.__df_data[self.__df_data['patient'].isin(train_patients)]
            self.__df_val_set = self.__df_data[self.__df_data['patient'].isin(val_patients)]
            self.__df_test_set = self.__df_data[self.__df_data['patient'].isin(test_patients)]
            
        else:
            raise ValueError("You must provide either 'manifest_filename' OR 'manifest_train', 'manifest_val', and 'manifest_test'.")


        # Équilibrage des classes test
        if self.balance_test_classes:
            self.__df_test_set = self.__balance_classes(self.__df_test_set)
    
        # Définir la transformation de base
        process_transform = Compose([
            Compose([ToImage(), ToDtype(torch.float32, scale=True)]),
            CenterCrop(self.__crop_size) if self.__crop_size is not None else Lambda(lambda x: x),
            Resize(self.__resize_size) if self.__resize_size is not None else Lambda(lambda x: x),
            ConvertImageDtype(torch.float32),
            Lambda(lambda x: torch.where(x < 0, torch.tensor(0, dtype=x.dtype), x))
        ])
    
        # Initialisation datasets (sans normalisation pour l'instant)
        self.__train_set = MRI_Dataset(dataset=self.__df_train_set, dataset_path=self.__dataset_path, task=self.__task, data_augmentation=self.__data_augmentation, process_transform=process_transform, normalization_transform=None)
        self.__val_set = MRI_Dataset(dataset=self.__df_val_set, dataset_path=self.__dataset_path, task=self.__task, data_augmentation=self.__data_augmentation, process_transform=process_transform, normalization_transform=None)
        self.__test_set = MRI_Dataset(dataset=self.__df_test_set, dataset_path=self.__dataset_path, task=self.__task, data_augmentation=self.__data_augmentation, process_transform=process_transform, normalization_transform=None)
    
        # Construction Normalisation
        normalization_transform = {}
        if self.__task == "conditional_generation":
            images_types = ['preMRI', 'treatment']
        elif self.__task == 'classification':
            images_types = ['preMRI']
        else:
            raise NotImplementedError("Task not supported.")
    
        threshold_images_types = {}
        for images_type in images_types:
            normalization_transform[str(images_type)] = {}
            
            # Calcul des seuils globaux (sur le train set, géré par __get_threshold_set_values qui utilise self.__train_set)
            if self.__normalization in ['threshold', 'intensity']:
                threshold_images_types[str(images_type)] = self.__get_threshold_set_values(images_type=images_type, margin=0.005)
    
            # Calcul des transformations par patient (utilise self.__df_data concaténé)
            for patient in patients:
                if self.__normalization == 'threshold':
                    normalization_transform[str(images_type)][str(patient)] = self.__get_normalization_transform(
                        self.__get_transform_threshold(threshold_images_types[str(images_type)])
                    )
                elif self.__normalization == 'max':
                    patient_max_value = self.__get_patient_max_value(patient, images_type=images_type)
                    normalization_transform[str(images_type)][str(patient)] = self.__get_normalization_transform(
                        self.__get_transform_max_norm(patient_max_value)
                    )
                elif self.__normalization == 'intensity':
                    normalization_transform[str(images_type)][str(patient)] = self.__get_normalization_transform(
                        self.__get_transform_intensity_norm(
                            patient_white_matter_peak=self.__get_patient_white_matter_peak(id_patient=patient, images_type=images_type),
                            threshold_value=threshold_images_types[str(images_type)]
                        )
                    )
                elif self.__normalization is None:
                    normalization_transform[str(images_type)][str(patient)] = self.__get_normalization_transform(
                        self.__get_no_normalization()
                    )
                else:
                    raise NotImplementedError("Normalization not supported.")
    
        # Mise à jour avec normalisation
        self.__train_set = MRI_Dataset(dataset=self.__df_train_set, dataset_path=self.__dataset_path, task=self.__task, data_augmentation=self.__data_augmentation, process_transform=process_transform, normalization_transform=normalization_transform)
        self.__val_set = MRI_Dataset(dataset=self.__df_val_set, dataset_path=self.__dataset_path, task=self.__task, data_augmentation=self.__data_augmentation, process_transform=process_transform, normalization_transform=normalization_transform)
        self.__test_set = MRI_Dataset(dataset=self.__df_test_set, dataset_path=self.__dataset_path, task=self.__task, data_augmentation=self.__data_augmentation, process_transform=process_transform, normalization_transform=normalization_transform)
    
        if self.verbose:
            print(f'trainset size: {len(self.__train_set)}')
            print(f'validation size: {len(self.__val_set)}')
            print(f'testset size: {len(self.__test_set)}')


    def __compute_sampler(self, split: str):
        target_val = self.__val_set.data['class'].to_numpy()
        target_test = self.__test_set.data['class'].to_numpy()
        target_train = self.__train_set.data['class'].to_numpy()

        if split == 'train':
            target = self.__train_set.data['class'].to_numpy()

        elif split == 'validation':
            target = self.__val_set.data['class'].to_numpy()

        elif split == 'test':
            target = self.__test_set.data['class'].to_numpy()

        class_sample_count = np.array([len(np.where(target == t)[0]) for t in np.unique(target)])
        print(f"test:{np.unique(target_test)}")
        print(f"val:{np.unique(target_val)}")
        print(f"train:{np.unique(target_train)}")
        print(class_sample_count)

        weight = 1. / class_sample_count
        # print(weight)
        samples_weight = np.array([weight[t] for t in target])
        print(samples_weight)

        samples_weight = torch.from_numpy(samples_weight)
        samples_weight = samples_weight.double()
        sampler = WeightedRandomSampler(samples_weight, len(samples_weight), replacement=True)
        return sampler

    def __balance_classes(self, df_subset):
        """
        Équilibre les classes en prenant la même quantité d'exemples pour chaque classe.
        """
        class_0 = df_subset[df_subset['class'] == 0]
        class_2 = df_subset[df_subset['class'] == 2]

        min_size = min(len(class_0), len(class_2))
        balanced_class_0 = class_0.sample(n=min_size, random_state=42)
        balanced_class_2 = class_2.sample(n=min_size, random_state=42)

        balanced_df = pd.concat([balanced_class_0, balanced_class_2]).sample(frac=1, random_state=42)
        print(f"Équilibrage des classes terminé : {len(balanced_class_0)} classe 0, {len(balanced_class_2)} classe 2")
        return balanced_df

    def get_patient_data(self) -> dict:
        """
        Constructs and returns the patient_data dictionary from the test dataset.
        Ensures setup('test') is called if dataset is not ready.
        """
        # Ensure test set is initialized
        if self.__test_set is None:
            if self.verbose:
                print("Test set not initialized. Running setup('test') automatically.")
            self.setup('test')

        dataset = self.__test_set
        patient_data = {}

        print(f"Generating patient_data from {len(dataset)} samples...")

        for i in range(len(dataset)):
            # We access the dataset item directly
            patient_slice = dataset[i]

            patient_id = patient_slice.get("patient", f"patient_inconnu_{i}")
            slice_id = patient_slice.get("slice", i)

            if patient_id not in patient_data:
                patient_data[patient_id] = {}

            patient_data[patient_id][slice_id] = {
                "preMRI": patient_slice.get("preMRI", None),
                "GTV": patient_slice.get("GTV", None),
                "Brain": patient_slice.get("Brain", None),
                "Necrosis": patient_slice.get("Necrosis", None),
                "Enhancement": patient_slice.get("Enhancement", None),
                "class": patient_slice.get("class", None),
                "surgery class": patient_slice.get("surgery class", None),
                "oms class": patient_slice.get("oms class", None),
                "logit": patient_slice.get("logit", None),
                "prediction": patient_slice.get("prediction", None),
                "pred_type": patient_slice.get("pred_type", None),
                "local_accuracy": patient_slice.get("local_accuracy", None)
            }
        
        return patient_data
#../outputs/0_heatmaps_calculation/all_saliency_maps_calculus
#"../../NOUVEAU MODELE Normalise/all_saliency_maps_calculus"
    def get_giant_dict(self, results_dir: str = "../../NOUVEAU MODELE Normalise/all_saliency_maps_calculus") -> dict:
        """
        Constructs and returns the giant_dict by parsing the results directory.
        Args:
            results_dir: Path to the directory containing saliency maps. 
                         Defaults to your hardcoded path (not recommended for production).
        """
        giant_dict = {}

        if not os.path.exists(results_dir):
            print(f"Warning: Results directory not found: {results_dir}")
            return {}

        # Parse patient folders
        for patient_id in tqdm(os.listdir(results_dir), desc=f"Parsing {results_dir}"):
            patient_dir = os.path.join(results_dir, patient_id)

            if os.path.isdir(patient_dir):
                giant_dict[patient_id] = {}

                # Parse slice folders
                for slice_dir in os.listdir(patient_dir):
                    slice_path = os.path.join(patient_dir, slice_dir)
                    slice_id = slice_dir

                    if os.path.isdir(slice_path):
                        giant_dict[patient_id][slice_id] = {}

                        # Parse gradcam / gradcampp
                        for method in ['gradcam', 'gradcampp']:
                            method_path = os.path.join(slice_path, method)
                            if os.path.isdir(method_path):
                                giant_dict[patient_id][slice_id][method] = {}

                                # Load npz files for class 0 and 1
                                for class_id in ['0', '1']:
                                    for file_name in ['all_layers', 'combined_layers', 'last_layer']:
                                        npz_path = os.path.join(method_path, f"{method}_{file_name}_{class_id}.npz")
                                        
                                        if os.path.isfile(npz_path):
                                            if file_name == 'all_layers':
                                                giant_dict[patient_id][slice_id][method][f"{file_name}_{class_id}"] = npz_path
                                            else:
                                                with np.load(npz_path) as data:
                                                    giant_dict[patient_id][slice_id][method][f"{file_name}_{class_id}"] = {key: data[key] for key in data}
                                    
                                    # Load altered Grad-CAM
                                    altered_gradcam_path = os.path.join(method_path, f"{method}_last_layer_altered_sigma_0_005_{class_id}.npz")
                                    if os.path.isfile(altered_gradcam_path):
                                        with np.load(altered_gradcam_path) as data:
                                            giant_dict[patient_id][slice_id][method][f"last_layer_altered_sigma_0_005_{class_id}"] = {key: data[key] for key in data}

                        # Parse LIME
                        lime_path = os.path.join(slice_path, 'lime')
                        if os.path.isdir(lime_path):
                            giant_dict[patient_id][slice_id]['lime'] = {}
                            for class_id in ['0', '1']:
                                # Original LIME
                                combined_saliency_path = os.path.join(lime_path, f'combined_saliency_{class_id}.npy') # replace .npz later too
                                if os.path.isfile(combined_saliency_path):
                                    giant_dict[patient_id][slice_id]['lime'][f'combined_saliency_{class_id}'] = np.load(combined_saliency_path)
                                
                                # Altered LIME
                                altered_lime_path = os.path.join(lime_path, f'combined_saliency_altered_sigma0_005_{class_id}.npy')
                                if os.path.isfile(altered_lime_path):
                                     giant_dict[patient_id][slice_id]['lime'][f'combined_saliency_altered_sigma0_005_{class_id}'] = np.load(altered_lime_path)

                        # Parse LRP
                        lrp_gamma_path = os.path.join(slice_path, 'lrp-epsilonPlusFlat')
                        if os.path.isdir(lrp_gamma_path):
                            giant_dict[patient_id][slice_id]['lrp-epsilonPlusFlat'] = {}
                            
                            # Original LRP
                            raw_relevance_path = os.path.join(lrp_gamma_path, 'raw_relevance.npy') # npz to replace
                            if os.path.isfile(raw_relevance_path):
                                giant_dict[patient_id][slice_id]['lrp-epsilonPlusFlat']['raw_relevance'] = np.load(raw_relevance_path)
                            
                            # Altered LRP
                            altered_lrp_path = os.path.join(lrp_gamma_path, 'raw_relevance_altered_sigma_0_005.npz')
                            if os.path.isfile(altered_lrp_path):
                                giant_dict[patient_id][slice_id]['lrp-epsilonPlusFlat']['raw_relevance_altered_sigma_0_005'] = np.load(altered_lrp_path)

                            for class_id in ['0', '1']:
                                smooth_map_target_path = os.path.join(lrp_gamma_path, f'smooth_map_target_{class_id}.npy') # .npz later
                                if os.path.isfile(smooth_map_target_path):
                                    giant_dict[patient_id][slice_id]['lrp-epsilonPlusFlat'][f'smooth_map_target_{class_id}'] = np.load(smooth_map_target_path)

        print("Giant dict updated successfully.")
        return giant_dict

    def train_dataloader(self):
        return DataLoader(
            dataset=self.__train_set,
            batch_size=self.__batch_size,
            #shuffle=self.__train_val_test_shuffle[0],
            # num_workers=self.num_workers,
            # persistent_workers=True,
            sampler=self.__compute_sampler('train') if self.__weighted_sample else None,
            pin_memory=True)

    def val_dataloader(self):
        return DataLoader(
            dataset=self.__val_set,
            batch_size=self.__batch_size,
            #shuffle=self.__train_val_test_shuffle[1],
            # num_workers=self.num_workers,
            # persistent_workers=True,
            sampler=self.__compute_sampler('validation') if self.__weighted_sample else None,
            pin_memory=True)

    def test_dataloader(self):
        return DataLoader(
            dataset=self.__test_set,
            batch_size=self.__batch_size,
            #shuffle=self.__train_val_test_shuffle[2],
            # num_workers=self.num_workers,
            # persistent_workers=True,
            sampler=self.__compute_sampler('test') if self.__weighted_sample else None,
            pin_memory=True)

if __name__ == '__main__':
    print("C'est juste un fichier qui défini des classes pour charger des données en train val test.")