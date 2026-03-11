# Image To Number — Neural Network From Scratch

A handwritten digit recognizer built with **pure NumPy** — no TensorFlow, no PyTorch.
Upload an image or draw a digit, and the model predicts what number it is.

**Live Demo:** [img2num.onrender.com](https://img2num.onrender.com)

> **Note:** The app may take a few seconds to load initially, as it is hosted on a free tier.

![Demo](Img2Num.gif)

---

## How It Works

### 1. Loading Data

The model trains on three datasets combined:

- **MNIST** — 60,000 handwritten digit images (28x28 pixels each)
- **Handwritten** — extra handwritten digit dataset
- **My Data** — custom images added manually

Every image is:
- Converted to grayscale (black & white)
- Resized to 28x28 pixels
- Flattened from a 2D grid (28x28) into a 1D array (784 numbers)
- Normalized between 0 and 1 (pixel values go from 0-255 to 0-1)

Labels are converted to **one-hot encoding**:
For example, digit `3` becomes `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]`

### 2. Network Structure

```
Input (784 neurons) → Hidden Layer (128 neurons) → Output (10 neurons)
```

- **Input**: 784 values = one value per pixel in the 28x28 image
- **Hidden Layer**: 128 neurons that learn patterns (edges, curves, shapes)
- **Output**: 10 neurons = one for each digit (0-9)

Each connection between neurons has a **weight** (how important it is) and each neuron has a **bias** (a small offset).

### 3. Forward Pass (Prediction)

The network predicts a digit in two steps:

**Step 1 — Input to Hidden Layer:**
```
h = sigmoid(weights × input + bias)
```
Multiply input by weights, add bias, then squeeze through the **sigmoid function** (outputs between 0 and 1).

**Step 2 — Hidden to Output Layer:**
```
output = softmax(weights × hidden + bias)
```
Multiply hidden values by weights, add bias, then apply **softmax** (converts raw numbers into probabilities that add up to 1).

The neuron with the highest probability is the predicted digit.

### 4. Backward Pass (Learning)

After each prediction, the network learns from its mistakes:

1. **Calculate error** — How far off was the prediction from the actual answer? (Mean Squared Error)
2. **Output layer fix** — Adjust weights and biases between hidden and output layer based on the error
3. **Hidden layer fix** — Pass the error backwards and adjust weights and biases between input and hidden layer

This is called **backpropagation** — the network works backwards from the error to fix itself.

The **learning rate** (0.01) controls how big each adjustment is. Too big = overshoots, too small = learns too slowly.

### 5. Training Loop

```
For each epoch (30 total):
    Shuffle all images randomly
    For each image:
        1. Forward pass → get prediction
        2. Calculate error
        3. Backward pass → fix weights & biases
    Print accuracy and error
```

The network sees every image 30 times (30 epochs), getting slightly better each time.

### 6. Image Processing

When you upload or draw a new image, it goes through the same pipeline:

1. Convert to grayscale
2. Resize to 28x28 pixels
3. Normalize pixel values to 0-1
4. Check if background is light → invert (MNIST has black background, white digit)
5. Flatten to 784 values
6. Run forward pass → get prediction

---

## Project Structure

```
├── Main.py              # Training code (data loading, model, training loop)
├── App.py               # FastAPI server (API + serves frontend)
├── static/
│   ├── index.html       # Frontend UI
│   ├── style.css        # Styling
│   ├── script.js        # Canvas drawing + API calls
│   └── samples/         # Sample digit images
├── Weights/             # Saved model weights (.npz files)
├── Training_Data/
│   ├── MNIST_Data/      # MNIST dataset
│   ├── Handwritten_Digits/  # Extra handwritten data
│   └── My Data/         # Custom training images
└── requirements.txt
```

## Run Locally

```bash
pip install -r requirements.txt
python App.py
```

Open `http://localhost:5000` in your browser.

## Tech Stack

Python | NumPy | FastAPI | HTML/CSS/JS | Canvas API
