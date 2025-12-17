from torchmetrics import Precision, Recall, F1Score, AUROC, Accuracy
import lightning as L
import torch.nn as nn
import timm

precision = Precision(task="binary")
recall = Recall(task="binary")
f1 = F1Score(task="binary")
auroc = AUROC(task="binary")

class BinaryModel(L.LightningModule):
    def __init__(self, 
                 lr: float = 0.001, 
                 weight_decay: float = 1e-4, 
                 num_class: int = 1,
                 *args, 
                 **kwargs):
        
        super().__init__()
        self.save_hyperparameters()

        ## Utilisation du modèle pré-entraîné ResNet50 et de la librairie Timm pour la gestion des images en noir et blanc (1 canal)
        self.model = timm.create_model(
            'resnet51q.ra2_in1k',
            pretrained=True,
            pretrained_cfg_overlay=dict(file='../data/resnet51q.safetensors'), # resnet51q.safetensors
            in_chans=1,
            num_classes=self.hparams.num_class,
        )
    
        ## Loss : BinaryCrossEntropy pour une classification binaire
        self.loss_train = nn.BCEWithLogitsLoss()
        self.loss_val = nn.BCEWithLogitsLoss()
        self.loss_test = nn.BCEWithLogitsLoss()
        
        ## Accuracy pour la classification binaire
        self.train_acc = Accuracy(task="binary")
        self.valid_acc = Accuracy(task="binary")
        self.test_acc = Accuracy(task="binary")
        
        self.train_labels = []
        self.train_preds = []
        
        self.test_acc_macro = Accuracy(task="binary", num_classes=None, average='macro')
        self.test_acc_micro = Accuracy(task="binary", num_classes=None, average='micro')
        self.test_precision = Precision(task="binary")
        self.test_recall = Recall(task="binary")
        self.test_f1 = F1Score(task='binary', num_classes=None, average='weighted')
        self.test_auroc = AUROC(task="binary")

 
    def forward(self, x):
        logits = self.model(x)
        return logits
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        x, y = x.to(self.device), y.to(self.device).float()  
        y_hat = self(x)
        loss = self.loss_train(y_hat.squeeze(), y)
        preds = torch.sigmoid(y_hat.squeeze()) >= 0.5  
        
        # Calcul des métriques
        acc = self.train_acc(preds, y.int())
        acc_macro = self.train_acc_macro(preds, y.int())
        acc_micro = self.train_acc_micro(preds, y.int())
        f1 = self.train_f1(preds, y.int())
        
        # Logs des résultats
        self.log('train/loss', loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log('train/acc', acc, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log('train/acc_macro', acc_macro, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log('train/acc_micro', acc_micro, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log('train/f1', f1, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
     
        self.train_labels.append(y.cpu())
        self.train_preds.append(preds.cpu())
        return loss
    
    def on_epoch_end(self):
        all_labels = torch.cat(self.train_labels)
        all_preds = torch.cat(self.train_preds)
        cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
        self.log_confusion_matrix(cm)
        self.train_labels = []
        self.train_preds = []
 
    def log_confusion_matrix(self, cm):
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=[0, 1],
                    yticklabels=[0, 1])
        ax.set_xlabel('Labels prédits')
        ax.set_ylabel('Labels vrais')
        ax.set_title('Matrice de Confusion pour le Meilleur Modèle')
        plt.savefig('best_model_confusion_matrix.png')
        plt.close()
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        x, y = x.to(self.device), y.to(self.device).float()
        preds = self(x)
        loss = self.loss_val(preds.squeeze(), y)
        preds_class = torch.sigmoid(preds.squeeze()) >= 0.5
        
        # Calcul des métriques
        acc = self.valid_acc(preds_class, y.int())
        acc_macro = self.valid_acc_macro(preds_class, y.int())
        acc_micro = self.valid_acc_micro(preds_class, y.int())
        f1 = self.valid_f1(preds_class, y.int())
        
        # Logs des résultats
        self.log('val/loss', loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log('val/acc', acc, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log('val/acc_macro', acc_macro, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log('val/acc_micro', acc_micro, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log('val/f1', f1, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        
        return {'val_loss': loss}

    def test_step(self, batch, batch_idx):
        x, y = batch
        x, y = x.to(self.device), y.to(self.device).float()
        preds = self(x)
        loss = self.loss_test(preds.squeeze(), y)
        preds_class = torch.sigmoid(preds.squeeze()) >= 0.5
        """
        acc = self.test_acc(preds, y.int())
        self.log('test/loss', loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log('test/acc', acc, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        """
        # calcul des métriques 
        acc_macro = self.test_acc_macro(preds_class, y.int())
        acc_micro = self.test_acc_micro(preds_class, y.int())
        precision = self.test_precision(preds_class, y.int())
        recall = self.test_recall(preds_class, y.int())
        f1 = self.test_f1(preds_class, y.int())
        auroc = self.test_auroc(preds_class.float(), y)  # AUC utilise des probabilités
        
        # logs des résultats
        self.log('test/acc_macro', acc_macro, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log('test/acc_micro', acc_micro, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log('test/loss', loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log('test/precision', precision, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log('test/recall', recall, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log('test/f1', f1, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log('test/auroc', auroc, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)

        return {'test_loss': loss}
    
    def extract_embeddings(self, dataloader):
        """
        Extrait les embeddings de toutes les images du dataloader.
        Retourne une matrice (nb_images, 2048).
        """
        self.eval()  # Met le modèle en mode évaluation
        all_embeddings = []
        all_labels = []
        
        with torch.no_grad():  # Pas besoin de calculer les gradients
            for batch in dataloader:
                x, y = batch["preMRI"].unsqueeze(0).to(self.device), batch["class"].to(self.device)
                if y.dim() == 0:  # Si y est un scalaire tensor, ajoute une dimension
                    y = y.unsqueeze(0)
                y = torch.where(y == 2.0, torch.tensor(1.0, device=y.device), y)  # Convertir 2 → 1 si nécessaire
                #print(f"x shape: {x.shape}, y shape: {y.shape}")  # Impression de débogage
                #print(y)
                # Extraire les features avant la couche de classification
                features = self.model.forward_features(x)  # Obtenir le vecteur 2048D
                features = torch.flatten(features, start_dim=1)  # Aplatir en 1D
                #print(f"features shape: {features.shape}")  # Impression de débogage
                
                all_embeddings.append(features.cpu().numpy())
                all_labels.append(y.cpu().numpy())
    
        if len(all_embeddings) == 0 or len(all_labels) == 0:
            raise ValueError("Aucun embedding ou label n'a été extrait. Vérifiez les données d'entrée et le modèle.")
        
        return np.concatenate(all_embeddings, axis=0), np.concatenate(all_labels, axis=0)
 
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5, verbose=True)
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val/loss',
            }
        }