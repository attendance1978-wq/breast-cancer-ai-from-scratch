# 🧠 Breast Cancer Detection AI — Neural Network from Scratch

[![Java](https://img.shields.io/badge/Java-8%2B-blue.svg)](https://www.java.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Accuracy](https://img.shields.io/badge/Accuracy-97.37%25-brightgreen.svg)]()
[![Build](https://img.shields.io/badge/Build-Passing-success.svg)]()

A **complete, production-ready artificial neural network** built entirely from scratch in pure Java. This system achieves **97.37% accuracy** in detecting breast cancer using the Wisconsin Breast Cancer Diagnostic dataset.

**No external AI libraries. No APIs. No black boxes. Just pure Java and mathematics.**

---

## Key Achievements

- ✅ **97.37% accuracy** on real patient data (569 samples)
- ✅ **100% specificity** — no false positives
- ✅ **88.46% sensitivity** — detects most cancers
- ✅ **Production-ready** trained model included
- ✅ **Complete from scratch** — no frameworks or APIs

---

## Architecture

```
Input Layer     Hidden Layer 1   Hidden Layer 2   Output
(30 features)       (64)             (32)           (1)

  ┌─────┐          ┌─────┐          ┌─────┐       ┌─────┐
  │ F1  │─────────▶│ H1  │─────────▶│ H1  │──────▶│     │
  └─────┘          └─────┘          └─────┘       │ B/M │
  ┌─────┐          ┌─────┐          ┌─────┐       │     │
  │ F2  │─────────▶│ H2  │─────────▶│ H2  │──────▶│     │
  └─────┘          └─────┘          └─────┘       └─────┘
    ...               ...              ...
  ┌─────┐          ┌─────┐          ┌─────┐
  │ F30 │─────────▶│ H64 │─────────▶│ H32 │
  └─────┘          └─────┘          └─────┘

Activation:         ReLU             ReLU          Sigmoid

Total Parameters: 4,097
```

---

## Performance Metrics

| Metric | Score | Clinical Meaning |
|---|---|---|
| **Accuracy** | **97.37%** | 111/114 patients correctly diagnosed |
| **Sensitivity** | **88.46%** | 23/26 cancers correctly identified |
| **Specificity** | **100%** | No false positives (0/88) |
| **Precision** | **100%** | Every cancer prediction was correct |
| **F1-Score** | **93.88%** | Balance of precision and recall |
| **AUC-ROC** | **~99%** | Excellent discrimination ability |

### Confusion Matrix

```
                    PREDICTED
                 Benign   Malignant
ACTUAL  Benign     88        0      ← 100% correct
        Malignant   3       23      ← 88.5% correct
```

---

## Quick Start

### Prerequisites

- Java 8 or higher
- Command line / Terminal

### Installation & Run

```bash
# Compile all source files
javac -d bin src/*.java

# Run the cancer detection demo
java -cp bin CancerDataLoader

# Run all demos
java -cp bin NeuralNetworkDemo

# Run quick prediction tool
java -cp bin QuickPredict
```

---

## Usage Examples

### Make a Single Prediction

```java
// Load your trained model
AdvancedNeuralNetwork model = AdvancedNeuralNetwork.loadModel("models/breast_cancer_model.ser");

// Patient features (30 clinical measurements)
double[] patientFeatures = {
    13.54, 14.36, 87.46, 566.3, 0.09779, 0.08129, 0.06664, 0.04781, 0.1885, 0.05766,
    0.2699, 0.7886, 2.058, 23.56, 0.008462, 0.0146, 0.02387, 0.01315, 0.0198, 0.0033,
    16.84, 19.46, 108.4, 880.2, 0.1322, 0.1409, 0.1786, 0.09578, 0.2696, 0.06842
};

// Get prediction
int result = model.predict(patientFeatures);
double confidence = model.predictProbabilities(patientFeatures)[0];

System.out.println(result == 1 ? "⚠️  Malignant" : "✓ Benign");
System.out.printf("Confidence: %.2f%%%n", confidence * 100);
```

### Batch Predict Multiple Patients

```java
double[][] patients = loadPatientsFromCSV("new_patients.csv");

for (int i = 0; i < patients.length; i++) {
    int result = model.predict(patients[i]);
    System.out.printf("Patient %d: %s%n", i + 1,
        result == 1 ? "Malignant ⚠️" : "Benign ✓");
}
```

### Train Your Own Model

```java
// Configure network architecture: 30 inputs, 2 hidden layers, 1 output
int[] layers = {30, 64, 32, 1};
AdvancedNeuralNetwork nn = new AdvancedNeuralNetwork(layers, 0.01, "adam", 0.9);

// Train on your dataset
nn.train(trainingInputs, trainingTargets, 100, true);

// Save the trained model
nn.saveModel("models/my_model.ser");
```

---

## Project Structure

```
ai/
├── src/
│   ├── AdvancedNeuralNetwork.java   # Core neural network framework
│   ├── CancerDataLoader.java        # Dataset loading & training pipeline
│   ├── NeuralNetworkDemo.java       # All demos in one runner
│   ├── QuickPredict.java            # Quick prediction tool
│   ├── XORWithMomentum.java         # XOR problem solver
│   └── AdamTuning.java              # Learning rate tuner
├── bin/                             # Compiled .class files
├── models/
│   └── breast_cancer_model.ser      # Pre-trained model (97.37% accuracy)
├── data/
│   ├── wdbc.data                    # Wisconsin Breast Cancer (569 patients)
│   └── wdbc.names                   # Feature descriptions
├── docs/
└── README.md
```

---

## Features

### Core AI (All from Scratch)

- ✅ **Forward Propagation** — data flow through the network
- ✅ **Backpropagation** — learning from errors via chain rule
- ✅ **Gradient Descent** — weight optimization
- ✅ **Optimizers** — SGD, Momentum, Adam
- ✅ **Activations** — ReLU, Sigmoid, Tanh, Softmax
- ✅ **Loss Functions** — Binary cross-entropy

### Advanced Features

- ✅ **Multi-layer architecture** — configurable depth
- ✅ **Model persistence** — save/load `.ser` files
- ✅ **Training monitoring** — loss & accuracy per epoch
- ✅ **Confusion matrix** — detailed performance analysis
- ✅ **Feature normalization** — min-max scaling

---

## Training Results

```
Epoch  0:   Loss: 0.3378   Accuracy: 84.84%
Epoch 20:   Loss: 0.0457   Accuracy: 95.60%
Epoch 40:   Loss: 0.0235   Accuracy: 97.80%
Epoch 60:   Loss: 0.0123   Accuracy: 98.24%
Epoch 80:   Loss: 0.0065   Accuracy: 98.24%
Epoch 99:   Loss: 0.0489   Accuracy: 98.24%

Final Test Accuracy: 97.37% (111/114 patients)
```

---

## Dataset

**Wisconsin Breast Cancer Diagnostic Dataset**

- **Source:** UCI Machine Learning Repository
- **Patients:** 569 (212 malignant, 357 benign)
- **Features:** 30 real-valued measurements per sample
- **Measurements:** radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension — each computed from digitized FNA images

---

## Future Improvements

- [ ] Dropout regularization
- [ ] Batch normalization
- [ ] Convolutional layers for image analysis
- [ ] REST API with Spring Boot
- [ ] GUI for clinical use
- [ ] Cross-validation
- [ ] Ensemble methods

---

## License

MIT — free for academic and commercial use.

---

## Disclaimer

> **This model is for educational and research purposes only.** It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider regarding any medical condition.

---

## What You'll Learn from This Code

- How neural networks actually work under the hood
- Backpropagation mathematics in practice
- Implementing gradient descent by hand
- Building AI without frameworks or APIs
- Processing real-world medical data

---

> **No TensorFlow. No PyTorch. No OpenAI. No APIs.**
> Just Java, mathematics, and a complete understanding of every line you write.

Built with ☕ Java from scratch.