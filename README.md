# 🧠 Breast Cancer Detection AI — Neural Network from Scratch

[![Java](https://img.shields.io/badge/Java-8%2B-blue.svg)](https://www.java.com/)
[![Maven](https://img.shields.io/badge/Maven-3.9.16-red.svg)](https://maven.apache.org/)
[![Accuracy](https://img.shields.io/badge/Accuracy-97.37%25-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A **complete neural network** built entirely in pure Java that detects breast cancer with **97.37% accuracy** on real patient data.

**No TensorFlow. No PyTorch. No OpenAI. Just pure Java and mathematics.**

---

## Key Achievements

- ✅ **97.37% accuracy** on real patient data (569 samples)
- ✅ **100% specificity** — no false positives
- ✅ **88.46% sensitivity** — detects most cancers
- ✅ **Production-ready** trained model included
- ✅ **Executable JAR** — one-command deployment
- ✅ **Fully offline** — no data leaves your machine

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

## Quick Start

### Prerequisites

- Java 8 or higher
- Maven (optional)

### Run the AI

```bash
# Using the pre-built JAR
java -jar target/breast-cancer-ai-1.0.0.jar

# Using Maven
mvn clean compile exec:java -Dexec.mainClass="CancerDataLoader"

# Compile manually
javac -d bin src/main/java/*.java
java -cp bin CancerDataLoader
```

---

## Usage Examples

### Make a Single Prediction

```java
// Load your trained model
AdvancedNeuralNetwork model = AdvancedNeuralNetwork.loadModel("models/breast_cancer_model.ser");

// Patient features (30 clinical measurements)
double[] patient = { /* 30 values */ };

// Get prediction
int result = model.predict(patient);
double confidence = model.predictProbabilities(patient)[0];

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
// Configure network: 30 inputs → 64 → 32 → 1 output
int[] layers = {30, 64, 32, 1};
AdvancedNeuralNetwork nn = new AdvancedNeuralNetwork(layers, 0.01, "adam", 0.9);

// Train
nn.train(trainingInputs, trainingTargets, 100, true);

// Save
nn.saveModel("models/my_model.ser");
```

---

## Project Structure

```
ai/
├── src/main/java/               # Complete source code
│   ├── AdvancedNeuralNetwork.java   # Core neural network framework
│   ├── CancerDataLoader.java        # Dataset loading & training pipeline
│   ├── NeuralNetworkDemo.java       # All demos in one runner
│   ├── QuickPredict.java            # Quick prediction tool
│   ├── XORWithMomentum.java         # XOR problem solver
│   └── AdamTuning.java              # Learning rate tuner
├── target/
│   └── breast-cancer-ai-1.0.0.jar  # Executable JAR
├── models/
│   └── breast_cancer_model.ser      # Pre-trained model (97.37% accuracy)
├── data/
│   ├── wdbc.data                    # Wisconsin Breast Cancer (569 patients)
│   └── wdbc.names                   # Feature descriptions
├── pom.xml                          # Maven config
├── run.bat                          # Windows launcher
├── run.ps1                          # PowerShell launcher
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

- ✅ **Multi-layer architecture** — configurable depth and width
- ✅ **Model persistence** — save/load `.ser` files
- ✅ **Training monitoring** — loss & accuracy per epoch
- ✅ **Confusion matrix** — detailed performance analysis
- ✅ **Feature normalization** — min-max scaling
- ✅ **Maven build** — professional project structure
- ✅ **Executable JAR** — one-command deployment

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

## Development Commands

```bash
# Build with Maven
mvn clean package -DskipTests

# Run tests
mvn test

# Run the AI
java -jar target/breast-cancer-ai-1.0.0.jar
```

```powershell
# Create desktop shortcut (Windows PowerShell)
$ws = New-Object -ComObject WScript.Shell
$sc = $ws.CreateShortcut("$env:USERPROFILE\Desktop\BreastCancerAI.lnk")
$sc.TargetPath = "java"
$sc.Arguments = "-jar C:\Users\USER\ai\target\breast-cancer-ai-1.0.0.jar"
$sc.WorkingDirectory = "C:\Users\USER\ai"
$sc.Save()
```

```powershell
# Commit and push to GitHub
git add README.md
git commit -m "Update README with comprehensive documentation"
git push origin main
```

---

## Why This Matters

Unlike using TensorFlow, PyTorch, or a cloud API:

- **You understand every line** — no black boxes
- **Fully offline** — no patient data leaves your machine
- **No API costs** — runs anywhere Java 8+ runs
- **Complete ownership** — modify anything you want
- **HIPAA-friendly** — self-contained, no external calls

---

## Future Improvements

- [ ] GUI interface for clinical use
- [ ] REST API with Spring Boot
- [ ] Dropout regularization
- [ ] Batch normalization
- [ ] Docker container for easy deployment
- [ ] Support for additional medical datasets
- [ ] K-fold cross-validation
- [ ] Ensemble methods

---

## License

MIT — free for academic and commercial use.

---

## Disclaimer

> **This model is for educational and research purposes only.** It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider regarding any medical condition.

---

> **No TensorFlow. No PyTorch. No OpenAI. No APIs.**
> Just Java, mathematics, and a complete understanding of every line you write.

Built with ☕ Java from scratch.