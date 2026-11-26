# AirCanvas – Touchless Drawing and AI-Based Shape Recognition

AirCanvas is a Python-based touchless drawing application that allows users to draw on a virtual canvas using hand gestures in front of a webcam.

The system uses **OpenCV and MediaPipe** for real-time hand tracking and gesture recognition. It combines a **Convolutional Neural Network (CNN) with geometric shape analysis** to identify hand-drawn shapes and automatically convert irregular drawings into clean geometric shapes.

The application recognizes four basic geometric shapes: Circle, Square, Triangle, and Hexagon.

## Features

- **Touchless Drawing:** Draw on a virtual canvas using finger gestures.
- **Real-Time Hand Tracking:** Detects hand landmarks using MediaPipe.
- **Gesture Recognition:** Supports drawing, erasing, and selection gestures.
- **Color Selection:** Select different drawing colors using hand gestures.
- **AI-Based Shape Recognition:** Identifies hand-drawn shapes using a hybrid CNN and geometric approach.
- **Automatic Shape Correction:** Converts irregular hand-drawn shapes into geometrically corrected shapes.
- **Confidence-Based Prediction:** Uses a confidence threshold to reject uncertain predictions.
- **Debug Visualization:** Displays the CNN input, bounding box, and classification information.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image processing and virtual canvas |
| MediaPipe | Hand landmark detection |
| PyTorch | CNN model development and inference |
| NumPy | Numerical operations and image processing |

## System Architecture

The project consists of two major components:

### 1. Hand Gesture Recognition and Drawing

- Captures live video through a webcam.
- Detects hand landmarks using MediaPipe.
- Identifies gestures based on finger positions.
- Performs drawing, erasing, and color selection.
- Tracks finger movement with exponential smoothing.

### 2. Hybrid CNN and Geometric Shape Recognition

When the user selects the Modify Shape option:

1. Extracts the hand-drawn shape from the canvas.
2. Identifies the main drawing contour.
3. Preprocesses the shape into a 28 × 28 grayscale image.
4. Extracts geometric features using convex hull analysis.
5. Predicts the shape using a trained CNN.
6. Combines CNN predictions and geometric probabilities.
7. Generates a clean geometric representation of the recognized shape.

The hybrid approach combines learned image features with geometric characteristics to improve shape recognition.

## Supported Hand Gestures

| Hand Gesture | Function |
|---|---|
| Pinch (Thumb + Index Finger) | Draw |
| Open Palm | Erase |
| Index Finger Pointing | Select color or Modify Shape |

## Supported Shapes

- Circle
- Square
- Triangle
- Hexagon

## Dataset

The CNN model is trained using the **Google Quick, Draw! Dataset**.

Dataset source: https://quickdraw.withgoogle.com/data

The training program downloads the NumPy bitmap files for the following four categories:

- Circle
- Hexagon
- Square
- Triangle

### Dataset Configuration

- Classes: 4
- Samples per class: 15,000
- Total samples: Up to 60,000
- Image dimensions: 28 × 28 pixels
- Training split: 80%
- Validation split: 10%
- Testing split: 10%

### Data Augmentation

The training pipeline applies:
- Random rotation (up to 10 degrees)
- Translation (up to 10%)
- Zoom (0.9 to 1.1 scale)

## CNN Architecture

The shape classification model uses the following architecture:

1. Convolutional Layer (32 filters)
2. Batch Normalization
3. ReLU Activation
4. Max Pooling
5. Convolutional Layer (64 filters)
6. Batch Normalization
7. ReLU Activation
8. Max Pooling
9. Flatten Layer
10. Fully Connected Layer (128 neurons)
11. Dropout (0.3)
12. Output Layer (4 classes)

The CNN is trained using the Adam optimizer and Cross-Entropy Loss.

## Hybrid Classification Method

The system combines two prediction approaches:

- **CNN Prediction:** Learns visual patterns from the Quick, Draw! dataset.
- **Geometric Prediction:** Calculates shape characteristics using convex hull, minimum enclosing rectangle, minimum enclosing triangle, and minimum enclosing circle.

The final prediction combines both probability distributions using weighted geometric and CNN probabilities.

This allows the system to use both visual learning and geometric information when recognizing hand-drawn shapes.

## Project Structure

```text
AirCanvas/
│
├── aircanvas.py
│
├── train_shape_cnn.py
│
├── shape_cnn.pt
│
├── data/
│   ├── circle.npy
│   ├── hexagon.npy
│   ├── square.npy
│   └── triangle.npy
│
├── debug_last.png
│
├── requirements.txt
│
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/AirCanvas.git
cd AirCanvas
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the CNN Model

```bash
python train_shape_cnn.py
```

The training script automatically downloads the required Quick, Draw! dataset files and saves the best validation model as `shape_cnn.pt`.

If you already have the trained model, place `shape_cnn.pt` in the project root directory.

### 5. Run AirCanvas

```bash
python aircanvas.py
```

Make sure your webcam is connected and accessible.

## Controls

| Control | Action |
|---|---|
| Pinch gesture | Draw |
| Open palm | Erase |
| Pointing gesture | Select |
| Hover over Modify Shape | Recognize and correct the drawing |
| Q key | Quit application |
| C key | Clear canvas |

## Expected Output

The application displays:
- Live webcam feed
- Hand gesture status
- Virtual drawing canvas
- Color selection panel
- Modify Shape button
- Corrected geometric shape
- Shape classification confidence

## Future Enhancements

- Support for additional geometric shapes.
- Improve recognition accuracy for irregular and incomplete drawings.
- Introduce temporal gesture recognition.
- Add customizable drawing tools and canvas options.
- Improve robustness under different lighting conditions.
- Extend the system to support more complex hand gestures.
