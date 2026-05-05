import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from imports import * # This now imports all metrics
from model import ReBert, bert, xlnet, wav2vec2
from data import train_dataloader, valid_dataloader, device

# --- Function Definitions ---

def train_one_epoch(model, dataloader, criterion, optimizer, scheduler):
    """
    Trains the model for one epoch.
    """
    model.train()
    train_loss = 0
    correct = 0
    total = 0

    loop = tqdm(dataloader, total=len(dataloader), desc='Train')
    for batch_data in loop:
        if not batch_data or len(batch_data[0]) == 0:
            continue
            
        ids0, mask0, ids1, mask1, images, waveforms, labels = batch_data
        
        ids0, mask0, ids1, mask1, images, waveforms, labels = \
            ids0.to(device), mask0.to(device), ids1.to(device), \
            mask1.to(device), images.to(device), waveforms.to(device), labels.to(device)

        optimizer.zero_grad()
        
        out = model(ids0, mask0, ids1, mask1, images, waveforms)
        
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        preds = out.argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    scheduler.step()
    if total == 0:
        return 0.0, 0.0
    return train_loss / len(dataloader), correct / total

def valid_one_epoch(model, dataloader, criterion):
    """
    Validates the model and calculates all requested metrics.
    """
    model.eval()
    val_loss = 0
    
    # --- Lists to store all predictions and labels ---
    all_labels = []
    all_preds = []
    all_probs = [] # For AUROC

    with torch.no_grad():
        loop = tqdm(dataloader, total=len(dataloader), desc='Valid')
        for batch_data in loop:
            if not batch_data or len(batch_data[0]) == 0:
                continue

            ids0, mask0, ids1, mask1, images, waveforms, labels = batch_data

            ids0, mask0, ids1, mask1, images, waveforms, labels = \
                ids0.to(device), mask0.to(device), ids1.to(device), \
                mask1.to(device), images.to(device), waveforms.to(device), labels.to(device)

            out = model(ids0, mask0, ids1, mask1, images, waveforms)
            
            loss = criterion(out, labels)
            val_loss += loss.item()

            # --- Store outputs for metrics calculation ---
            # Get probabilities for AUROC (score for the "Hateful" class, which is 1)
            probs = F.softmax(out, dim=1)[:, 1]
            # Get final 0/1 predictions
            preds = out.argmax(1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    if not all_labels: # Check if validation set was empty
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.zeros((2,2))

    # --- Calculate all metrics at the end of the epoch ---
    val_loss_avg = val_loss / len(dataloader)
    
    # Accuracy (overall)
    val_acc = accuracy_score(all_labels, all_preds)
    
    # Precision, Recall, F1 for the "Hateful" class (pos_label=1)
    # zero_division=0 prevents warnings if a class has no predictions
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='binary', pos_label=1, zero_division=0
    )
    
    # AUROC
    try:
        val_auroc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        # This happens if validation set only contains one class
        val_auroc = 0.5 
    
    # Confusion Matrix
    # We specify labels=[0, 1] to ensure the matrix order is correct
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])

    return val_loss_avg, val_acc, precision, recall, f1, val_auroc, cm

# --- Main Execution Block ---
if __name__ == '__main__':

    if train_dataloader is None or valid_dataloader is None:
        print("DataLoaders are not available. Exiting.")
        print("Please check for errors in 'data.py'.")
    else:
        print("Model and data loaded. Starting training...")
        
        # --- Model Initialization ---
        model = ReBert(bert, xlnet, wav2vec2).to(device)
        criterion = nn.CrossEntropyLoss()
        
        trainable_params = filter(lambda p: p.requires_grad, model.parameters())
        # --- Adjusted Optimizer ---
        optimizer = torch.optim.Adam(trainable_params, lr=2e-4, weight_decay=1e-4) # Slightly lower LR and WD
        
        # --- Adjusted Scheduler ---
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5) # Step earlier
        
        NUM_EPOCHS = 3# <--- REDUCED EPOCHS!
        # --- Updated history dictionary ---
        history = {
            'train_loss': [], 'train_acc': [], 
            'val_loss': [], 'val_acc': [], 
            'val_precision': [], 'val_recall': [], 
            'val_f1': [], 'val_auroc': []
        }
        best_f1 = 0.0 # Save based on F1-score

        # --- Training Loop ---
        for epoch in range(NUM_EPOCHS):
            # Pass components to training function
            train_loss, train_acc = train_one_epoch(
                model, train_dataloader, criterion, optimizer, scheduler
            )
            
            # Pass components to validation function
            val_loss, val_acc, precision, recall, f1, auroc, cm = valid_one_epoch(
                model, valid_dataloader, criterion
            )

            # --- Updated Print Statement ---
            print(f"--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
            print(f"  Train -> Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
            print(f"  Valid -> Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, AUROC: {auroc:.4f}")
            print(f"  Valid (Hateful Class) -> P: {precision:.4f}, R: {recall:.4f}, F1: {f1:.4f}")

            # --- Update history with all metrics ---
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            history['val_precision'].append(precision)
            history['val_recall'].append(recall)
            history['val_f1'].append(f1)
            history['val_auroc'].append(auroc)

            # --- Save model based on best F1-Score ---
            if f1 > best_f1:
                print(f"New best F1-Score: {f1:.4f}. Saving model...")
                torch.save(model.state_dict(), 'best_model.pth')
                best_f1 = f1
                
                # --- Print Confusion Matrix for the best epoch ---
                print("Validation Confusion Matrix (Best Epoch):")
                print("          Pred_Not_Hateful   Pred_Hateful")
                print(f"Actual_0: {cm[0][0]:<19} {cm[0][1]:<15}")
                print(f"Actual_1: {cm[1][0]:<19} {cm[1][1]:<15}")
        
        # --- Save Report ---
        try:
            pd.DataFrame(history).to_csv('report.csv', index=False)
            print("Training completed successfully. 'report.csv' saved.")
        except Exception as e:
            print(f"Could not save report.csv: {e}")