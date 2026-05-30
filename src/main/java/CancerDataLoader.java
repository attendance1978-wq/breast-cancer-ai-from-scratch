import java.io.*;
import java.util.*;

public class CancerDataLoader {
    
    public static class CancerDataset {
        public double[][] inputs;
        public double[][] targets;
        public String[] diagnoses;
        
        public CancerDataset(double[][] inputs, double[][] targets, String[] diagnoses) {
            this.inputs = inputs;
            this.targets = targets;
            this.diagnoses = diagnoses;
        }
    }
    
    public static CancerDataset loadWisconsinDataset(String filename) throws IOException {
        List<double[]> inputList = new ArrayList<>();
        List<Double> targetList = new ArrayList<>();
        List<String> diagnosisList = new ArrayList<>();
        
        BufferedReader br = new BufferedReader(new FileReader(filename));
        String line;
        int lineCount = 0;
        
        while ((line = br.readLine()) != null) {
            if (line.trim().isEmpty()) continue;
            
            String[] parts = line.split(",");
            
            // Format: ID, Diagnosis (M/B), Feature1, Feature2, ..., Feature30
            String diagnosis = parts[1];
            double[] features = new double[30];  // 30 features
            
            for (int i = 2; i < parts.length && i < 32; i++) {
                features[i-2] = Double.parseDouble(parts[i]);
            }
            
            inputList.add(features);
            targetList.add(diagnosis.equals("M") ? 1.0 : 0.0);
            diagnosisList.add(diagnosis);
            lineCount++;
        }
        br.close();
        
        System.out.printf("Loaded %d samples from dataset%n", lineCount);
        System.out.printf("  - Malignant (M): %d%n", diagnosisList.stream().filter(d -> d.equals("M")).count());
        System.out.printf("  - Benign (B): %d%n", diagnosisList.stream().filter(d -> d.equals("B")).count());
        
        // Normalize features
        double[][] inputs = normalizeFeatures(inputList);
        
        // Create targets array
        double[][] targets = new double[inputList.size()][1];
        for (int i = 0; i < inputList.size(); i++) {
            targets[i][0] = targetList.get(i);
        }
        
        return new CancerDataset(inputs, targets, diagnosisList.toArray(new String[0]));
    }
    
    private static double[][] normalizeFeatures(List<double[]> inputList) {
        int numSamples = inputList.size();
        int numFeatures = inputList.get(0).length;
        double[][] normalized = new double[numSamples][numFeatures];
        
        // Find min and max for each feature
        double[] min = new double[numFeatures];
        double[] max = new double[numFeatures];
        Arrays.fill(min, Double.MAX_VALUE);
        Arrays.fill(max, Double.MIN_VALUE);
        
        for (double[] sample : inputList) {
            for (int i = 0; i < numFeatures; i++) {
                min[i] = Math.min(min[i], sample[i]);
                max[i] = Math.max(max[i], sample[i]);
            }
        }
        
        // Apply min-max scaling
        for (int i = 0; i < numSamples; i++) {
            for (int j = 0; j < numFeatures; j++) {
                if (max[j] - min[j] > 0) {
                    normalized[i][j] = (inputList.get(i)[j] - min[j]) / (max[j] - min[j]);
                } else {
                    normalized[i][j] = 0;
                }
            }
        }
        
        return normalized;
    }
    
    public static AdvancedNeuralNetwork trainModel(CancerDataset dataset, double trainRatio, int epochs, boolean saveModel) throws Exception {
        int trainSize = (int)(dataset.inputs.length * trainRatio);
        
        double[][] trainInputs = Arrays.copyOfRange(dataset.inputs, 0, trainSize);
        double[][] trainTargets = Arrays.copyOfRange(dataset.targets, 0, trainSize);
        double[][] testInputs = Arrays.copyOfRange(dataset.inputs, trainSize, dataset.inputs.length);
        double[][] testTargets = Arrays.copyOfRange(dataset.targets, trainSize, dataset.inputs.length);
        String[] testDiagnoses = Arrays.copyOfRange(dataset.diagnoses, trainSize, dataset.inputs.length);
        
        System.out.printf("%nSplit: %d training, %d test samples%n", trainSize, testInputs.length);
        
        // Train network
        int[] layers = {30, 64, 32, 1};  // 30 inputs, 2 hidden layers, 1 output
        AdvancedNeuralNetwork nn = new AdvancedNeuralNetwork(layers, 0.01, "adam", 0.9);
        nn.printArchitecture();
        
        System.out.println("Training on real cancer dataset...");
        nn.train(trainInputs, trainTargets, epochs, true);
        
        // Evaluate on test set
        System.out.println("\n=== Test Results ===");
        int correct = 0;
        int tp = 0, tn = 0, fp = 0, fn = 0;
        
        for (int i = 0; i < testInputs.length; i++) {
            double prob = nn.predictProbabilities(testInputs[i])[0];
            int pred = nn.predict(testInputs[i]);
            int actual = (int)testTargets[i][0];
            String actualName = actual == 1 ? "Malignant" : "Benign";
            String predName = pred == 1 ? "Malignant" : "Benign";
            boolean isCorrect = (pred == actual);
            if (isCorrect) correct++;
            
            // Calculate confusion matrix
            if (actual == 1 && pred == 1) tp++;
            else if (actual == 1 && pred == 0) fn++;
            else if (actual == 0 && pred == 1) fp++;
            else if (actual == 0 && pred == 0) tn++;
            
            // Only show first 20 results to avoid clutter
            if (i < 20) {
                System.out.printf("Patient %d: Actual=%s, Predicted=%s (confidence: %.2f%%) %s%n",
                    i+1, actualName, predName, (pred == 1 ? prob : 1-prob) * 100, isCorrect ? "✓" : "✗");
            }
        }
        
        if (testInputs.length > 20) {
            System.out.printf("... and %d more patients%n", testInputs.length - 20);
        }
        
        double accuracy = (double)correct / testInputs.length * 100;
        double sensitivity = (double)tp / (tp + fn) * 100;
        double specificity = (double)tn / (tn + fp) * 100;
        double precision = (double)tp / (tp + fp) * 100;
        double f1Score = 2 * (precision * sensitivity) / (precision + sensitivity);
        
        System.out.println("\n" + "=".repeat(60));
        System.out.println("📊 PERFORMANCE METRICS");
        System.out.println("=".repeat(60));
        System.out.printf("Overall Accuracy:  %.2f%% (%d/%d)%n", accuracy, correct, testInputs.length);
        System.out.printf("Sensitivity (Recall): %.2f%%%n", sensitivity);
        System.out.printf("Specificity:       %.2f%%%n", specificity);
        System.out.printf("Precision:         %.2f%%%n", precision);
        System.out.printf("F1-Score:          %.2f%%%n", f1Score);
        
        System.out.println("\n📈 CONFUSION MATRIX:");
        System.out.println("                 Predicted");
        System.out.println("                 Benign  Malignant");
        System.out.printf("Actual   Benign    %5d   %5d%n", tn, fp);
        System.out.printf("         Malignant %5d   %5d%n", fn, tp);
        
        // Save model if requested
        if (saveModel) {
            String modelPath = "models/breast_cancer_model.ser";
            File modelDir = new File("models");
            if (!modelDir.exists()) {
                modelDir.mkdir();
            }
            nn.saveModel(modelPath);
            System.out.println("\n💾 Model saved to: " + modelPath);
        }
        
        // Plot loss curve
        nn.plotLoss();
        
        return nn;
    }
    
    public static void predictPatient(AdvancedNeuralNetwork model, double[] features, String patientId) {
        double prob = model.predictProbabilities(features)[0];
        int prediction = model.predict(features);
        String diagnosis = prediction == 1 ? "Malignant ⚠️" : "Benign ✓";
        double confidence = prediction == 1 ? prob * 100 : (1 - prob) * 100;
        
        System.out.printf("Patient %s: %s (Confidence: %.2f%%)%n", patientId, diagnosis, confidence);
        
        if (confidence < 70) {
            System.out.println("  ⚠️ Low confidence - recommend additional screening");
        } else if (confidence > 95) {
            System.out.println("  ✅ High confidence prediction");
        }
    }
    
    public static void main(String[] args) throws Exception {
        System.out.println("╔══════════════════════════════════════════════════════════════╗");
        System.out.println("║     Real Breast Cancer Dataset - Neural Network Training    ║");
        System.out.println("╚══════════════════════════════════════════════════════════════╝");
        
        // Look for the extracted data file
        String filename = "data/wdbc.data";
        File dataFile = new File(filename);
        
        if (!dataFile.exists()) {
            filename = "wdbc.data";
            dataFile = new File(filename);
        }
        
        if (!dataFile.exists()) {
            // Try to find in current directory
            File currentDir = new File(".");
            String[] files = currentDir.list();
            if (files != null) {
                for (String f : files) {
                    if (f.endsWith(".data") && f.contains("wdbc")) {
                        filename = f;
                        dataFile = new File(filename);
                        break;
                    }
                }
            }
        }
        
        if (!dataFile.exists()) {
            System.out.println("\n❌ Dataset not found!");
            System.out.println("Please place wdbc.data file in the current directory or data/ folder");
            System.out.println("\nDownload from: https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data");
            return;
        }
        
        System.out.println("\n📊 Loading Wisconsin Breast Cancer Dataset...");
        System.out.println("File: " + dataFile.getAbsolutePath());
        
        CancerDataset dataset = CancerDataLoader.loadWisconsinDataset(filename);
        
        System.out.println("\n📋 Feature statistics:");
        System.out.printf("  - Number of features: %d%n", dataset.inputs[0].length);
        System.out.printf("  - Feature range: [0, 1] (normalized)%n");
        System.out.printf("  - Input shape: [%d, %d]%n", dataset.inputs.length, dataset.inputs[0].length);
        System.out.printf("  - Output shape: [%d, 1]%n", dataset.targets.length);
        
        // Train model
        AdvancedNeuralNetwork model = trainModel(dataset, 0.8, 100, true);
        
        // Example predictions on first few test patients
        System.out.println("\n" + "=".repeat(60));
        System.out.println("🔬 SAMPLE PREDICTIONS ON TRAINING DATA");
        System.out.println("=".repeat(60));
        
        int trainSize = (int)(dataset.inputs.length * 0.8);
        for (int i = 0; i < Math.min(5, trainSize); i++) {
            System.out.printf("Training Sample %d: ", i+1);
            predictPatient(model, dataset.inputs[i], "Train-" + (i+1));
        }
        
        System.out.println("\n✅ Training and evaluation complete!");
        System.out.println("\n💡 To use the saved model for new predictions:");
        System.out.println("   AdvancedNeuralNetwork model = AdvancedNeuralNetwork.loadModel(\"models/breast_cancer_model.ser\");");
        System.out.println("   int result = model.predict(patientFeatures);");
    }
}