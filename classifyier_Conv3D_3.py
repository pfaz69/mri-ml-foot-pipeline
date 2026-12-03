import os
import nibabel as nib
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import warnings
import time
warnings.filterwarnings('ignore')

class NIfTIDataset:
    """Class to store and manage NIfTI data"""
    def __init__(self):
        self.subjects = []
        self.subject_data = {}  # Store both T1 and T2 for each subject
        
    def add_subject(self, subject_id, label, file_name, data):
        subject = {
            'id': subject_id,
            'label': label,
            'file_name': file_name,
            'data': data,
            'shape': data.shape
        }
        self.subjects.append(subject)
        
        # Also store in dictionary for easy pairing
        if subject_id not in self.subject_data:
            self.subject_data[subject_id] = {'label': label, 't1': None, 't2': None}
        
        if 'fse_t1' in file_name.lower():
            self.subject_data[subject_id]['t1'] = data
        elif 'fse_t2' in file_name.lower():
            self.subject_data[subject_id]['t2'] = data
        
    def print_summary(self):
        labels = [s['label'] for s in self.subjects]
        unique_ids = set([s['id'] for s in self.subjects])
        
        print("\n" + "="*70)
        print("DATASET SUMMARY")
        print("="*70)
        print(f"Total files loaded: {len(self.subjects)}")
        print(f"Total subjects: {len(unique_ids)}")
        print(f"Healthy (H) files: {labels.count('H')}")
        print(f"Osteoporosis (O) files: {labels.count('O')}")
        shapes = list(set([s['shape'] for s in self.subjects]))
        print(f"\nUnique data shapes:")
        for shape in shapes:
            count = sum(1 for s in self.subjects if s['shape'] == shape)
            print(f"  {shape}: {count} files")

def load_data_from_directory(base_dir='Data'):
    """Scan and load all NIfTI files"""
    dataset = NIfTIDataset()
    print(f"Scanning directory: {base_dir}")
    
    if not os.path.exists(base_dir):
        print(f"Error: Directory {base_dir} does not exist!")
        return dataset
    
    for condition in ['Healthy', 'Osteoporosis']:
        condition_path = os.path.join(base_dir, condition)
        if not os.path.exists(condition_path):
            continue
        
        label = 'H' if condition == 'Healthy' else 'O'
        subject_folders = sorted([d for d in os.listdir(condition_path) 
                                 if os.path.isdir(os.path.join(condition_path, d))])
        
        for subject_folder in subject_folders:
            subject_id = f"{label}_{subject_folder}"
            dwi_path = os.path.join(condition_path, subject_folder, 'dwi')
            
            if not os.path.exists(dwi_path):
                continue
            
            nii_files = [f for f in os.listdir(dwi_path) 
                        if f.endswith('.nii') or f.endswith('.nii.gz')]
            
            for nii_file in nii_files:
                file_path = os.path.join(dwi_path, nii_file)
                try:
                    print(f"Loading: {condition}/{subject_folder}/dwi/{nii_file}")
                    img = nib.load(file_path)
                    data = img.get_fdata()
                    dataset.add_subject(subject_id, label, nii_file, data)
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
    
    return dataset

def extract_grid_square(image_2d, grid_row=2, grid_col=1, grid_size=4):
    """
    Extract a 128x128 square from a 512x512 image using a 4x4 grid
    
    Args:
        image_2d: 2D image of shape (512, 512)
        grid_row: Row index (0-3)
        grid_col: Column index (0-3)
        grid_size: Grid size (default 4 for 4x4)
    
    Returns:
        128x128 extracted square
    """
    square_size = image_2d.shape[0] // grid_size  # 512 / 4 = 128
    
    start_row = grid_row * square_size
    end_row = start_row + square_size
    start_col = grid_col * square_size
    end_col = start_col + square_size
    
    return image_2d[start_row:end_row, start_col:end_col]

def pad_or_crop_slices(volume, target_slices=9):
    """
    Pad or crop volume to have exactly target_slices in z-dimension
    
    Args:
        volume: 3D volume (z, x, y)
        target_slices: Target number of slices
    
    Returns:
        Volume with shape (target_slices, x, y)
    """
    current_slices = volume.shape[0]
    
    if current_slices == target_slices:
        return volume
    elif current_slices < target_slices:
        # Pad with zeros
        pad_amount = target_slices - current_slices
        # Pad symmetrically (top and bottom)
        pad_top = pad_amount // 2
        pad_bottom = pad_amount - pad_top
        padded = np.pad(volume, ((pad_top, pad_bottom), (0, 0), (0, 0)), mode='constant')
        return padded
    else:
        # Crop to center slices
        start = (current_slices - target_slices) // 2
        end = start + target_slices
        return volume[start:end, :, :]

def preprocess_and_concatenate(t1_data, t2_data, grid_row=2, grid_col=1, target_slices=9):
    """
    Preprocess T1 and T2 data using ALL slices and concatenate them temporally
    
    Args:
        t1_data: T1 data with shape (1, 512, 512, 10)
        t2_data: T2 data with shape (z, 512, 512, 9) where z is 6-9
        grid_row: Grid row for extraction (default 2)
        grid_col: Grid column for extraction (default 1)
        target_slices: Target number of slices (default 9)
    
    Returns:
        Combined volume of shape (128, 128, 9, 19) where 19 is channels (not a spatial dim)
    """
    # Process T2: pad or crop to target_slices
    t2_processed_slices = pad_or_crop_slices(t2_data[:, :, :, 0], target_slices)  # Get shape
    
    # Initialize arrays for all timepoints
    t1_processed = np.zeros((target_slices, 128, 128, 10))
    t2_processed = np.zeros((target_slices, 128, 128, 9))
    
    # Process T1: replicate single slice to match target_slices
    t1_slice = t1_data[0, :, :, :]  # Shape: (512, 512, 10)
    
    for t in range(10):
        square = extract_grid_square(t1_slice[:, :, t], grid_row, grid_col)
        # Normalize to [0, 1]
        vol_min = square.min()
        vol_max = square.max()
        vol_range = vol_max - vol_min
        if vol_range > 1e-10:
            square = (square - vol_min) / vol_range
        
        # Replicate this slice across all z positions
        for z in range(target_slices):
            t1_processed[z, :, :, t] = square
    
    # Process T2: use all slices (pad/crop as needed)
    for t in range(9):
        # Extract all slices for this timepoint
        t2_volume_t = t2_data[:, :, :, t]  # Shape: (z, 512, 512)
        
        # Pad or crop to target slices
        t2_volume_t = pad_or_crop_slices(t2_volume_t, target_slices)
        
        # Extract grid square from each slice
        for z in range(target_slices):
            square = extract_grid_square(t2_volume_t[z, :, :], grid_row, grid_col)
            # Normalize to [0, 1]
            vol_min = square.min()
            vol_max = square.max()
            vol_range = vol_max - vol_min
            if vol_range > 1e-10:
                square = (square - vol_min) / vol_range
            
            t2_processed[z, :, :, t] = square
    
    # Transpose to (128, 128, 9, time) where time becomes channels
    t1_transposed = np.transpose(t1_processed, (1, 2, 0, 3))  # (128, 128, 9, 10)
    t2_transposed = np.transpose(t2_processed, (1, 2, 0, 3))  # (128, 128, 9, 9)
    
    # Concatenate along time dimension to create multi-channel input
    combined = np.concatenate([t1_transposed, t2_transposed], axis=3)  # (128, 128, 9, 19)
    
    return combined

def prepare_data(dataset, target_slices=9):
    """Prepare data for CNN"""
    X = []
    y = []
    
    print("\nPreprocessing volumes with ALL slices...")
    for i, (subject_id, subject_data) in enumerate(dataset.subject_data.items()):
        if subject_data['t1'] is None or subject_data['t2'] is None:
            print(f"Skipping {subject_id}: Missing T1 or T2")
            continue
        
        if (i + 1) % 10 == 0:
            print(f"Processing {i+1}/{len(dataset.subject_data)}...")
        
        try:
            volume = preprocess_and_concatenate(
                subject_data['t1'], 
                subject_data['t2'],
                target_slices=target_slices
            )
            X.append(volume)
            y.append(1 if subject_data['label'] == 'O' else 0)
        except Exception as e:
            print(f"Error processing {subject_id}: {e}")
    
    X = np.array(X)
    y = np.array(y)
    
    # X is already (batch, 128, 128, 9, 19)
    # No need to add extra channel dimension - the 19 timepoints ARE the channels
    
    print(f"Final data shape: {X.shape}")
    print(f"  - Spatial X: 128")
    print(f"  - Spatial Y: 128")
    print(f"  - Slices (Z): {target_slices}")
    print(f"  - Channels: 19 (10 T1 + 9 T2 timepoints)")
    
    return X, y

def create_cnn_3d(input_shape=(128, 128, 9, 19), num_classes=2):
    """
    Create 3D CNN model for multi-slice, multi-channel data
    Input: (128, 128, 9, 19) where 19 are the channels (timepoints)
    """
    model = models.Sequential([
        # First convolutional block
        layers.Conv3D(32, kernel_size=(3, 3, 3), activation='relu', padding='same', 
                     input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling3D(pool_size=(2, 2, 2)),
        layers.Dropout(0.2),
        
        # Second convolutional block
        layers.Conv3D(64, kernel_size=(3, 3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling3D(pool_size=(2, 2, 2)),
        layers.Dropout(0.3),
        
        # Third convolutional block
        layers.Conv3D(128, kernel_size=(3, 3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling3D(pool_size=(2, 2, 2)),
        layers.Dropout(0.3),
        
        # Fourth convolutional block
        layers.Conv3D(256, kernel_size=(3, 3, 2), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling3D(),
        layers.Dropout(0.4),
        
        # Fully connected layers
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


def train_and_evaluate_cnn(dataset, n_splits=5, epochs=100, batch_size=4, target_slices=9):
    """Train 3D CNN with k-fold cross-validation"""
    print("\n" + "="*70)
    print(f"TRAINING 3D CNN WITH {n_splits}-FOLD CROSS-VALIDATION")
    print(f"Using ALL {target_slices} slices")
    print("="*70)
    
    # Prepare data
    X, y = prepare_data(dataset, target_slices=target_slices)
    
    print(f"\nData shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Healthy samples (0): {np.sum(y == 0)}")
    print(f"Osteoporosis samples (1): {np.sum(y == 1)}")
    
    if len(X) < n_splits:
        print(f"\nError: Not enough samples ({len(X)}) for {n_splits}-fold CV")
        print("Reducing to 3-fold CV")
        n_splits = min(3, len(X))
    
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_accuracies = []
    all_predictions = []
    all_true_labels = []
    
    fold_start_time = time.time()
    
    for fold, (train_idx, test_idx) in enumerate(kfold.split(X), 1):
        print(f"\n{'='*50}")
        print(f"Fold {fold}/{n_splits}")
        print(f"{'='*50}")
        
        # Split data
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Calculate class weights for imbalanced data
        class_weights_array = compute_class_weight(
            'balanced', 
            classes=np.unique(y_train), 
            y=y_train
        )
        class_weights = {i: class_weights_array[i] for i in range(len(class_weights_array))}
        
        print(f"Class weights: {class_weights}")
        print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
        
        # Create model
        model = create_cnn_3d(input_shape=X_train.shape[1:])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=0
        )
        
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=7,
            min_lr=1e-7,
            verbose=0
        )
        
        # Train model
        history = model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_split=0.2,
            class_weight=class_weights,
            callbacks=[early_stopping, reduce_lr],
            verbose=0
        )
        
        # Print training progress
        final_train_acc = history.history['accuracy'][-1]
        final_val_acc = history.history['val_accuracy'][-1]
        print(f"Final training accuracy: {final_train_acc:.4f}")
        print(f"Final validation accuracy: {final_val_acc:.4f}")
        
        # Evaluate on test set
        y_pred_probs = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)
        
        accuracy = accuracy_score(y_test, y_pred)
        fold_accuracies.append(accuracy)
        
        all_predictions.extend(y_pred)
        all_true_labels.extend(y_test)
        
        print(f"Test Accuracy: {accuracy:.4f}")
    
    fold_end_time = time.time()
    total_training_time = fold_end_time - fold_start_time
    
    # Overall results
    print("\n" + "="*70)
    print("OVERALL RESULTS")
    print("="*70)
    print(f"Mean accuracy: {np.mean(fold_accuracies):.4f} ± {np.std(fold_accuracies):.4f}")
    print(f"Min accuracy: {np.min(fold_accuracies):.4f}")
    print(f"Max accuracy: {np.max(fold_accuracies):.4f}")
    print(f"Total training time: {total_training_time:.2f} seconds ({total_training_time/60:.2f} minutes)")
    print(f"Average time per fold: {total_training_time/n_splits:.2f} seconds")
    
    print("\nConfusion Matrix (aggregated):")
    cm = confusion_matrix(all_true_labels, all_predictions)
    print(cm)
    print("\nClassification Report:")
    print(classification_report(all_true_labels, all_predictions, 
                                target_names=['Healthy', 'Osteoporosis']))
    
    return fold_accuracies

def main():
    """Main execution"""
    overall_start_time = time.time()
    
    print("="*70)
    print("3D CNN CLASSIFIER - USING ALL SLICES")
    print("="*70)
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Set TensorFlow to use less verbose output
    tf.get_logger().setLevel('ERROR')
    
    # Load data
    load_start_time = time.time()
    #dataset = load_data_from_directory('Data')
    dataset = load_data_from_directory('Data_Synthetic')
    load_end_time = time.time()
    
    dataset.print_summary()
    print(f"\nData loading time: {load_end_time - load_start_time:.2f} seconds")
    
    if len(dataset.subjects) < 10:
        print("\nWarning: Very few samples. Results may not be reliable.")
    
    # Train and evaluate
    accuracies = train_and_evaluate_cnn(dataset, n_splits=5, epochs=100, batch_size=4, target_slices=9)
    
    overall_end_time = time.time()
    total_runtime = overall_end_time - overall_start_time
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total runtime: {total_runtime:.2f} seconds ({total_runtime/60:.2f} minutes)")
    print(f"  - Data loading: {load_end_time - load_start_time:.2f} seconds")
    print(f"  - Training: {accuracies}")

if __name__ == "__main__":
    main()