================================================================================
            MNIST Handwritten Digit Classification using ANN
   A deep learning project that classifies handwritten digits (0–9)
   using a Keras Sequential ANN, achieving ~99.6% training accuracy,
   with support for real-world custom image prediction using OpenCV.
================================================================================

--------------------------------------------------------------------------------
DATASET
--------------------------------------------------------------------------------

File    : MNIST (loaded directly via tensorflow.keras.datasets.mnist)
Shape   : 70,000 grayscale images of size 28 x 28 pixels
Target  : Digit label (0 to 9 — 10 classes)

Split:
  Training Set : 60,000 images  →  shape: (60000, 28, 28)
  Test Set     : 10,000 images  →  shape: (10000, 28, 28)
  Labels Shape : (60000,)

--------------------------------------------------------------------------------
FEATURES
--------------------------------------------------------------------------------

Input  : 28 x 28 grayscale pixel values normalized to [0, 1]
         Each image is 28 pixels (height) x 28 pixels (width) = 784 features
Target : Integer digit label (0–9)

Preprocessing:
  - Pixel values divided by 255.0 to normalize to [0, 1] range
  - Grayscale normalization improves model convergence and prediction quality
  - No label encoding needed (sparse_categorical_crossentropy handles integers)

--------------------------------------------------------------------------------
WORKFLOW
--------------------------------------------------------------------------------

1. Data Loading
   * Loaded MNIST via keras.datasets.mnist
   * Split into (xtrain, ytrain) and (xtest, ytest)
   * Normalized: xtrain, xtest = xtrain / 255.0, xtest / 255.0

2. Data Visualization
   * Displayed sample training images using plt.imshow()
   * Samples viewed: index 1, 112, 45781, 59999

3. Model Building (Sequential API)
   * Flatten layer  : Converts 28x28x1 image into a 784-length vector
   * Dense(128, ReLU): Hidden layer with 128 neurons (2^7)
   * Dense(10, Softmax): Output layer for 10 digit classes

4. Model Compilation
   * Optimizer : Adam
   * Loss      : Sparse Categorical Crossentropy
   * Metric    : Accuracy

5. Model Training
   * Epochs          : 15 (training interrupted mid-epoch 12)
   * Validation Split: 10% of training data (6,000 images)

6. Evaluation and Prediction
   * model.predict(xtest) — generates probability arrays
   * np.argmax(ypred, axis=1) — converts probability arrays to digit labels
   * Sample predictions visualized with plt.imshow() and cmap='gray'

7. Custom Image Prediction (Real-World Testing)
   * Images loaded using cv2.imread()
   * Converted to grayscale using cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
   * Resized to 28x28 using cv2.resize()
   * Normalized and reshaped to (1, 28, 28)
   * Predicted digit extracted using np.argmax(model.predict(img))
   * Custom images tested: img8.jpg, imgff.png, img1.png

--------------------------------------------------------------------------------
MODEL ARCHITECTURE
--------------------------------------------------------------------------------

Layer (Type)                  Output Shape          Parameters
--------------------------------------------------------------
Flatten (input_shape=28,28,1) (None, 784)           0
Dense (128 units, ReLU)       (None, 128)           100,480
Dense (10 units, Softmax)     (None, 10)            1,290
--------------------------------------------------------------
Total Parameters              : 101,770

--------------------------------------------------------------------------------
RESULTS
--------------------------------------------------------------------------------

Epoch   Train Accuracy   Train Loss   Val Accuracy   Val Loss
--------------------------------------------------------------
1       92.19%           0.2759       96.28%         0.1301
3       97.48%           0.0834       97.68%         0.0772
5       98.56%           0.0468       97.48%         0.0854
9       99.41%           0.0191       98.12%         0.0728
12      99.71%           0.0106       (interrupted)  --

Key Observations:
  - Training accuracy improved steadily, reaching ~99.6% by epoch 12.
  - Validation accuracy peaked at ~98.12% around epoch 9.
  - Slight divergence between training and validation accuracy from epoch 5
    onwards suggests mild overfitting beginning.
  - Training was interrupted mid-epoch 12.

--------------------------------------------------------------------------------
VISUALIZATIONS
--------------------------------------------------------------------------------

1. Accuracy Plot (matplotlib)
   - X-axis : Epochs
   - Y-axis : Accuracy
   - Lines  : Training data vs. Validation (testing) data
   - Legend : lower right

2. Loss Plot (matplotlib)
   - X-axis : Epochs
   - Y-axis : Loss
   - Lines  : Training data vs. Validation (testing) data
   - Legend : upper right

3. Sample Prediction Plots
   - plt.imshow(xtest[index], cmap='gray') with predicted label as title
   - Samples shown: xtest[5999], xtest[6781]

4. Custom Image Prediction Plots
   - Original image, grayscale converted, and resized views shown

--------------------------------------------------------------------------------
REQUIREMENTS
--------------------------------------------------------------------------------

  - Python 3.x
  - TensorFlow >= 2.x (Keras included)
  - NumPy
  - Matplotlib
  - OpenCV (cv2)

Install with:
  pip install tensorflow numpy matplotlib opencv-python

--------------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------------

1. Run the main script for MNIST training and evaluation:
     python mnist_ann.py

2. For custom image prediction, place your image files in the project
   directory and update the filename in cv2.imread():
     img = cv2.imread('your_image.jpg')

   Ensure the image contains a single handwritten digit on a plain background
   for best results.

--------------------------------------------------------------------------------
NOTES
--------------------------------------------------------------------------------

  * Training was interrupted at epoch 12 — rerunning will complete all 15
    epochs and may push validation accuracy slightly higher.

  * The model uses input_shape=(28,28,1) in Flatten, treating images as
    having 1 channel (grayscale). This is correct for MNIST.

  * For custom image prediction, best results are achieved when:
      - The digit is centered in the image
      - Background is plain white / light colored
      - Image is high contrast (dark digit on white background)
      - Handwriting style is similar to MNIST training samples

  * np.argmax(ypred, axis=1) converts the softmax probability output
    array into the predicted class index (digit 0–9).

  * GPU not supported on native Windows for TensorFlow >= 2.11.
    Use WSL2 or TensorFlow-DirectML for GPU acceleration.

  * To improve validation accuracy further, consider:
      - Adding Dropout(0.2) after the Dense(128) layer
      - Using a CNN instead of a flat ANN for spatial feature learning
      - Applying data augmentation (rotations, shifts) during training

================================================================================
