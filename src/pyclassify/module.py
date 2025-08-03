import torch
import torchmetrics
import lightning.pytorch as pl
import torch.nn as nn


class Classifier(pl.LightningModule):
    def __init__(self, model: nn.Module):
        super(Classifier, self).__init__()
        self.model = model
        self.criterion = nn.CrossEntropyLoss()

        # Metrics
        self.train_accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=self.model.num_classes)
        self.val_accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=self.model.num_classes)
        self.test_accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=self.model.num_classes)

    def forward(self, x):
        return self.model(x)

    def _classifier_step(self, batch):
        features, true_labels = batch # batch is a tuple like (features, true_labels)
        features, true_labels = features.to(self.device), true_labels.to(self.device)  # Move to correct device
        logits = self(features)
        loss = self.criterion(logits, true_labels)
        preds = torch.argmax(logits, dim=1)
        return preds, true_labels, loss

    def training_step(self, batch, batch_idx):
        preds, true_labels, loss = self._classifier_step(batch)
        self.train_accuracy(preds, true_labels)
        self.log('train_loss', loss, on_step=True, on_epoch=True)
        self.log('train_accuracy', self.train_accuracy, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        preds, true_labels, loss = self._classifier_step(batch)
        self.val_accuracy(preds, true_labels)
        self.log('val_loss', loss, on_step=False, on_epoch=True)
        self.log('val_accuracy', self.val_accuracy, on_step=False, on_epoch=True)

    def test_step(self, batch, batch_idx):
        preds, true_labels, loss = self._classifier_step(batch)
        self.test_accuracy(preds, true_labels)
        self.log('test_loss', loss, on_step=False, on_epoch=True)
        self.log('test_accuracy', self.test_accuracy, on_step=False, on_epoch=True)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=0.0001)
        return optimizer