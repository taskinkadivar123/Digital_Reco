# Step 1: Import libraries
from sklearn.datasets import fetch_openml
import matplotlib
import matplotlib.pyplot as plt

# Step 2: Load the MNIST dataset
# fetch_openml downloads datasets from OpenML.
# 'mnist_784' is the MNIST dataset (70,000 images of handwritten digits, 28x28 each).
# version=1 → use the latest version.
# as_frame=False → return NumPy arrays directly (instead of pandas DataFrames).
mnist = fetch_openml('mnist_784', version=1, as_frame=False)

# mnist is a dictionary-like object with keys 'data' and 'target'
x, y = mnist['data'], mnist['target']

# x → images (70,000 rows, each row has 784 pixels = 28*28)
# y → labels (the digit 0–9 for each image)
# print("Shape of x:", x.shape)   # (70000, 784)
# print("Shape of y:", y.shape)   # (70000,)

# Step 3: Pick one digit from the dataset
# Select the 36,000th image (index 36000).
# Indexing in Python starts at 0, so this is actually the 36,001st image.
someDigit = x[3601]   # shape (784,) → one row of 784 pixel values
label = y[3601]       # the true digit label

# Step 4: Reshape to 2D image
# Each row is a flattened 28x28 image → we need to reshape it back.
someDigitImage = someDigit.reshape(28, 28)

# Step 5: Display the digit
# plt.imshow → shows the image
# cmap=matplotlib.cm.binary → use "binary" colormap (black-and-white image)
# interpolation="nearest" → each pixel is drawn as a sharp square (no blurring)
plt.imshow(someDigitImage, cmap=matplotlib.cm.binary, interpolation="nearest")
# Hide axis ticks (not needed for images)
plt.axis("off")
# Show the image
plt.show()
# Print the label (true digit)
print("Label for this digit:", label)

x_train , x_test = x[:6000] , x[6000:7000]
y_train , y_test = y[:6000] , y[6000:7000]

import numpy as np
# 1. What is np.random.permutation(6000)?
# np.random.permutation(n) generates a random permutation of integers 0 to n-1.
# Example:
# np.random.permutation(5) # Output (example): [3 1 4 0 2]
# Here 60000 = number of training images in MNIST.
# So suffle_index becomes an array of all indices (0 to 59999) in random order.
suffle_index = np.random.permutation(6000)
x_train , y_train = x_train[suffle_index], y_train[suffle_index]

# Creating 2 detector
# astype(np.int8) → converts the datatype of the array to 8-bit integers.
# "5" (string) → 5 (integer).
# "9" (string) → 9 (integer).
y_train = y_train.astype(np.int8) # '5','6','7' = 5,6,7
y_test = y_test.astype(np.int8)
y_train_2 = (y_train==2)
y_test_2 = (y_test==2)
print(y_train_2)
print(y_test_2)

from sklearn.linear_model import LogisticRegression
# tol = tolerance for stopping criteria
# Logistic regression is an iterative optimization algorithm (it tries to minimize the cost function).
# It stops when the improvement in the loss function between iterations is smaller than tol.
clf = LogisticRegression(tol=0.1)
# If we want the model to classify all digits (0,1,…,9), then we fit like this:
# clf.fit(x_train, y_train)
# Here y_train has all labels (0–9).
# Logistic regression (in scikit-learn) automatically handles multi-class classification (using “one-vs-rest” or “multinomial”).
# The model only learns to say “Yes, it’s a 2” or “No, it’s not a 2.”
# Normally we use y_train.
# But here, y_train_2 was used because the example was trying to detect only digit “2” (binary classification) instead of classifying all dig
clf.fit(x_train,y_train_2)
a = clf.predict([someDigit])
print(a)

# What is cross_val_score?
# It performs cross-validation: splits your training data into cv folds (here 3), trains the model on some folds, tests on the remaining fold, and repeats.
# The result is a list of evaluation scores (one per fold).
from sklearn.model_selection import cross_val_score
# Why scoring="accuracy"?
# scoring tells scikit-learn which metric to use for evaluation.
# Since you are doing classification (detect if a digit = 2 or not), the simplest and most common metric is accuracy:
# Accuracy=Total Predictions / Correct Predictions
# Example: if the model predicts correctly 90 times out of 100 → accuracy = 0.90 (90%).
a = cross_val_score(clf, x_train,y_train_2,cv = 3 , scoring = "accuracy")
print(a)
b = a.mean()
print(b)


# Quiz
# Create A classification which willl classify a digit always as "not 2"
# 90% --> not 2