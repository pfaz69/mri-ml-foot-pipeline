import os
import nibabel as nib
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

class NIfTIDataset:
    """Class to store and manage NIfTI data"""
    def __init__(self):
        self.subjects = []
        
    def add_subject(self, subject_id, label, file_name, data):
        subject = {
            'id': subject_id,
            'label': label,
            'file_name': file_name,
            'data': data,
            'shape': data.shape
        }
        self.subjects.append(subject)
        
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

def extract_features(data):
    """Extract fixed-length feature vector from 4D data"""
    features = []
    
    if data.ndim == 4:
        # Global statistics
        features.extend([
            np.mean(data),
            np.std(data),
            np.median(data),
            np.max(data),
            np.min(data),
            np.percentile(data, 25),
            np.percentile(data, 75),
            np.percentile(data, 10),
            np.percentile(data, 90)
        ])
        
        # Time-averaged volume statistics
        if data.shape[0] == 1:
            avg_volume = np.mean(data[0, :, :, :], axis=-1)
        else:
            avg_volume = np.mean(data, axis=-1)
        
        features.extend([
            np.mean(avg_volume),
            np.std(avg_volume),
            np.median(avg_volume),
            np.max(avg_volume),
            np.min(avg_volume)
        ])
        
        # Statistics per time point (sample 10 time points)
        n_timepoints = data.shape[-1]
        time_indices = np.linspace(0, n_timepoints-1, min(10, n_timepoints), dtype=int)
        
        for t_idx in time_indices:
            if data.shape[0] == 1:
                volume = data[0, :, :, t_idx]
            else:
                volume = data[:, :, :, t_idx]
            
            features.extend([
                np.mean(volume),
                np.std(volume),
                np.max(volume)
            ])
        
        # Pad if fewer than 10 time points
        if len(time_indices) < 10:
            features.extend([0, 0, 0] * (10 - len(time_indices)))
        
        # Shape information
        features.extend([
            data.shape[0],
            data.shape[-1]
        ])
    
    return np.array(features)

def prepare_ml_data(dataset):
    """Prepare data for machine learning"""
    print("\n" + "="*70)
    print("PREPARING DATA FOR MACHINE LEARNING")
    print("="*70)
    
    X = []
    y = []
    
    for subject in dataset.subjects:
        try:
            features = extract_features(subject['data'])
            X.append(features)
            y.append(1 if subject['label'] == 'O' else 0)
        except Exception as e:
            print(f"Error extracting features from {subject['id']}: {e}")
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Healthy samples (0): {np.sum(y == 0)}")
    print(f"Osteoporosis samples (1): {np.sum(y == 1)}")
    
    return X, y

def smooth_labels(y, label_accuracy=0.65):
    """
    Apply label smoothing based on estimated label accuracy
    
    If label_accuracy = 0.65, then:
    - True label 0 → [0.825, 0.175] (confident in H, but 17.5% uncertainty)
    - True label 1 → [0.175, 0.825] (confident in O, but 17.5% uncertainty)
    
    Formula: 
    - Correct class: label_accuracy + (1 - label_accuracy) / 2
    - Wrong class: (1 - label_accuracy) / 2
    """
    n_samples = len(y)
    n_classes = 2
    
    # Calculate smoothing amounts
    correct_prob = label_accuracy + (1 - label_accuracy) / 2
    wrong_prob = (1 - label_accuracy) / 2
    
    # Create smoothed labels
    y_smooth = np.zeros((n_samples, n_classes))
    for i in range(n_samples):
        if y[i] == 0:  # Healthy
            y_smooth[i] = [correct_prob, wrong_prob]
        else:  # Osteoporosis
            y_smooth[i] = [wrong_prob, correct_prob]
    
    print(f"\nLabel smoothing applied with accuracy={label_accuracy}")
    print(f"  Correct class probability: {correct_prob:.3f}")
    print(f"  Wrong class probability: {wrong_prob:.3f}")
    
    return y_smooth

def create_ann_model(input_dim, use_label_smoothing=True):
    """Create ANN model"""
    model = keras.Sequential([
        layers.Dense(128, activation='relu', input_dim=input_dim),
        layers.Dropout(0.4),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(2, activation='softmax')
    ])
    
    return model

def train_and_evaluate_with_label_smoothing(X, y, label_accuracy=0.65, n_splits=5, epochs=100):
    """
    Train ANN with label smoothing and k-fold cross-validation
    """
    print("\n" + "="*70)
    print(f"TRAINING ANN WITH LABEL SMOOTHING (accuracy={label_accuracy})")
    print(f"{n_splits}-FOLD CROSS-VALIDATION")
    print("="*70)
    
    # Smooth labels based on estimated accuracy
    y_smooth = smooth_labels(y, label_accuracy)
    
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_accuracies = []
    all_predictions = []
    all_true_labels = []
    
    for fold, (train_idx, test_idx) in enumerate(kfold.split(X), 1):
        print(f"\n--- Fold {fold}/{n_splits} ---")
        
        # Split data
        X_train, X_test = X[train_idx], X[test_idx]
        y_train_smooth, y_test_smooth = y_smooth[train_idx], y_smooth[test_idx]
        y_train_hard, y_test_hard = y[train_idx], y[test_idx]
        
        # Standardize features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Create and compile model
        model = create_ann_model(X_train.shape[1])
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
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
            min_lr=1e-6,
            verbose=0
        )
        
        # Train with smoothed labels
        history = model.fit(
            X_train_scaled, y_train_smooth,
            epochs=epochs,
            batch_size=8,
            validation_split=0.2,
            callbacks=[early_stopping, reduce_lr],
            verbose=0
        )
        
        # Predict (convert probabilities to hard labels)
        y_pred_probs = model.predict(X_test_scaled, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)
        
        # Evaluate using hard labels
        accuracy = accuracy_score(y_test_hard, y_pred)
        fold_accuracies.append(accuracy)
        
        all_predictions.extend(y_pred)
        all_true_labels.extend(y_test_hard)
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Overall results
    print("\n" + "="*70)
    print("OVERALL RESULTS")
    print("="*70)
    print(f"Mean accuracy: {np.mean(fold_accuracies):.4f} ± {np.std(fold_accuracies):.4f}")
    print(f"Min accuracy: {np.min(fold_accuracies):.4f}")
    print(f"Max accuracy: {np.max(fold_accuracies):.4f}")
    
    print("\nConfusion Matrix (aggregated):")
    cm = confusion_matrix(all_true_labels, all_predictions)
    print(cm)
    print("\nClassification Report:")
    print(classification_report(all_true_labels, all_predictions, 
                                target_names=['Healthy', 'Osteoporosis']))
    
    return fold_accuracies

def main():
    """Main execution"""
    print("="*70)
    print("ANN CLASSIFIER WITH LABEL SMOOTHING")
    print("="*70)
    
    # Set TensorFlow to use less verbose output
    tf.get_logger().setLevel('ERROR')
    
    # Load data
    dataset = load_data_from_directory('Data_Synthetic')#'Data')#
    dataset.print_summary()
    
    # Prepare data
    X, y = prepare_ml_data(dataset)
    
    # Train with label smoothing
    # label_accuracy = 0.65 means 65% of labels are correct
    accuracies = train_and_evaluate_with_label_smoothing(
        X, y, 
        label_accuracy=0.65,  # Adjust this based on your estimate
        n_splits=5,
        epochs=100
    )
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print("\nNote: With 65% label accuracy, the theoretical maximum")
    print("achievable accuracy is approximately 65%.")

if __name__ == "__main__":
    main()