# Image Classification with CNN

Binary and multi-class image classification using custom CNN 
architectures, trained and evaluated on Cats vs Dogs and CIFAR-10.

## Datasets
- **Cats vs Dogs**: 25,000 images (binary classification)
- **CIFAR-10**: 10,000 test images across 10 classes

## Results

### CIFAR-10 (10-class)
| Class      | Precision | Recall | F1    |
|------------|-----------|--------|-------|
| Automobile | 0.663     | 0.729  | 0.694 |
| Frog       | 0.575     | 0.686  | 0.626 |
| Airplane   | 0.514     | 0.736  | 0.605 |
| Cat        | 0.449     | 0.210  | 0.286 |
| **Overall**| —         | —      | **0.559 accuracy** |

### Cats vs Dogs
- Hyperparameter sweep across learning rates, batch sizes, and dropout
- 6 augmentation techniques applied: rotation, shift, shear, zoom, 
  flip, fill

## Pipeline
1. Data loading and EDA (25,500 images analyzed)
2. Preprocessing: resize to 224×224, normalize to [0, 1]
3. Data augmentation (2x dataset expansion)
4. CNN architecture with Conv2D, MaxPooling, Dropout layers
5. Hyperparameter sweep with EarlyStopping and ReduceLROnPlateau
6. Evaluation: accuracy, confusion matrix, ROC curve, 
   classification report

## Tech Stack
Python, TensorFlow/Keras, Scikit-learn, NumPy, OpenCV, 
Matplotlib, Seaborn

## How to Run
Open `Data_Mining.ipynb` in Google Colab and run all cells sequentially.
Dataset paths may need to be updated to match your Google Drive structure.
