import java.io.*;

public class NeuralNetworkDemo {
    
    private static double[][] oneHotEncode(int[] labels, int numClasses) {
        double[][] encoded = new double[labels.length][numClasses];
        for (int i = 0; i < labels.length; i++) {
            encoded[i][labels[i]] = 1.0;
        }
        return encoded;
    }
    
    public static void testIRISDataset() throws Exception {
        System.out.println("\n🌸 IRIS Flower Classification (3 classes)");
        System.out.println("========================================");
        
        double[][] irisInputs = {
            {5.1, 3.5, 1.4, 0.2}, {4.9, 3.0, 1.4, 0.2}, {6.7, 3.1, 4.4, 1.4},
            {6.0, 2.9, 4.5, 1.5}, {6.3, 3.3, 6.0, 2.5}, {7.1, 3.0, 5.9, 2.1}
        };
        int[] irisLabels = {0, 0, 1, 1, 2, 2};
        
        double[][] irisTargets = oneHotEncode(irisLabels, 3);
        
        int[] layers = {4, 8, 3};
        AdvancedNeuralNetwork nn = new AdvancedNeuralNetwork(layers, 0.01, "adam", 0.9);
        nn.printArchitecture();
        
        nn.train(irisInputs, irisTargets, 500, true);
        nn.plotLoss();
        
        System.out.println("\n=== IRIS Predictions ===");
        String[] irisNames = {"Setosa", "Versicolor", "Virginica"};
        for (int i = 0; i < irisInputs.length; i++) {
            int pred = nn.predict(irisInputs[i]);
            System.out.printf("Sample %d: Actual=%s, Predicted=%s %s%n", 
                i+1, irisNames[irisLabels[i]], irisNames[pred],
                pred == irisLabels[i] ? "✓" : "✗");
        }
    }
    
    public static void testBreastCancerDataset() throws Exception {
        System.out.println("\n🩺 Breast Cancer Wisconsin Dataset (Binary Classification)");
        System.out.println("=========================================================");
        
        double[][] cancerInputs = {
            {5, 1, 1}, {6, 8, 1}, {3, 1, 1}, {8, 10, 5}, {1, 1, 1},
            {2, 1, 1}, {4, 2, 1}, {10, 10, 10}, {7, 8, 4}, {3, 3, 2}
        };
        double[][] cancerTargets = {
            {0}, {1}, {0}, {1}, {0},
            {0}, {0}, {1}, {1}, {1}
        };
        
        int[] layers = {3, 6, 1};
        AdvancedNeuralNetwork nn = new AdvancedNeuralNetwork(layers, 0.1, "momentum", 0.9);
        nn.printArchitecture();
        
        nn.train(cancerInputs, cancerTargets, 1000, true);
        nn.plotLoss();
        
        System.out.println("\n=== Cancer Predictions ===");
        String[] cancerTypes = {"Benign", "Malignant"};
        for (int i = 0; i < cancerInputs.length; i++) {
            int pred = nn.predict(cancerInputs[i]);
            System.out.printf("Patient %d: Actual=%s, Predicted=%s %s%n", 
                i+1, cancerTypes[(int)cancerTargets[i][0]], cancerTypes[pred],
                pred == cancerTargets[i][0] ? "✓" : "✗");
        }
    }
    
    // FIXED VERSION - Uses SGD with more neurons for reliable XOR learning
    public static void testSaveLoad() throws Exception {
        System.out.println("\n💾 Save/Load Model Test");
        System.out.println("=======================");
        
        double[][] xorInputs = {{0,0}, {0,1}, {1,0}, {1,1}};
        double[][] xorTargets = {{0}, {1}, {1}, {0}};
        
        // Key changes: More hidden neurons (16), lower learning rate (0.3), SGD optimizer
        int[] layers = {2, 16, 1};
        AdvancedNeuralNetwork nn = new AdvancedNeuralNetwork(layers, 0.3, "sgd", 0.9);
        
        System.out.println("Training XOR network (this may take a moment)...");
        nn.train(xorInputs, xorTargets, 8000, true);
        
        String filename = "xor_model.ser";
        nn.saveModel(filename);
        
        AdvancedNeuralNetwork loadedNN = AdvancedNeuralNetwork.loadModel(filename);
        
        System.out.println("\n=== Testing loaded model on XOR ===");
        int correct = 0;
        for (int i = 0; i < xorInputs.length; i++) {
            double prob = loadedNN.predictProbabilities(xorInputs[i])[0];
            int pred = loadedNN.predict(xorInputs[i]);
            int expected = (int)xorInputs[i][0] ^ (int)xorInputs[i][1];
            boolean isCorrect = (pred == expected);
            if (isCorrect) correct++;
            String status = isCorrect ? "✓" : "✗";
            System.out.printf("%d XOR %d = %d (predicted: %.4f, class: %d) %s%n",
                (int)xorInputs[i][0], (int)xorInputs[i][1], expected,
                prob, pred, status);
        }
        System.out.printf("\nAccuracy: %d/4 (%.0f%%)%n", correct, (correct/4.0)*100);
        
        if (correct == 4) {
            System.out.println("🎉 Perfect! The model successfully learned XOR!");
        } else {
            System.out.println("⚠️ Try running again - sometimes random initialization affects results");
        }
    }
    
    public static void compareOptimizers() throws Exception {
        System.out.println("\n⚡ Optimizer Comparison: SGD vs Momentum vs Adam");
        System.out.println("=================================================");
        
        double[][] xorInputs = {{0,0}, {0,1}, {1,0}, {1,1}};
        double[][] xorTargets = {{0}, {1}, {1}, {0}};
        int[] layers = {2, 8, 1};
        
        String[] optimizers = {"sgd", "momentum", "adam"};
        double[] learningRates = {0.5, 0.5, 0.3};  // Different LRs for different optimizers
        
        for (int idx = 0; idx < optimizers.length; idx++) {
            String opt = optimizers[idx];
            double lr = learningRates[idx];
            System.out.println("\n--- Testing " + opt.toUpperCase() + " (LR=" + lr + ") ---");
            AdvancedNeuralNetwork nn = new AdvancedNeuralNetwork(layers, lr, opt, 0.9);
            long startTime = System.currentTimeMillis();
            nn.train(xorInputs, xorTargets, 2000, false);
            long endTime = System.currentTimeMillis();
            
            int correct = 0;
            for (int i = 0; i < xorInputs.length; i++) {
                if (nn.predict(xorInputs[i]) == xorTargets[i][0]) correct++;
            }
            System.out.printf("Accuracy: %d/4 (%.0f%%)%n", correct, (correct/4.0)*100);
            System.out.printf("Training time: %d ms%n", endTime - startTime);
            System.out.printf("Final loss: %.6f%n", nn.lossHistory.get(nn.lossHistory.size()-1));
        }
    }
    
    public static void main(String[] args) throws Exception {
        System.out.println("╔══════════════════════════════════════════════════════════╗");
        System.out.println("║     Advanced Neural Network - Complete Implementation    ║");
        System.out.println("╚══════════════════════════════════════════════════════════╝");
        
        System.out.println("\nSelect a demo to run:");
        System.out.println("1. Save & Load Model Demo (XOR with save/load)");
        System.out.println("2. IRIS Dataset (Multi-class Classification)");
        System.out.println("3. Breast Cancer Dataset (Binary Classification)");
        System.out.println("4. Optimizer Comparison (SGD vs Momentum vs Adam)");
        System.out.println("5. Run All Demos");
        System.out.print("\nEnter choice (1-5): ");
        
        java.util.Scanner scanner = new java.util.Scanner(System.in);
        int choice = scanner.nextInt();
        
        switch (choice) {
            case 1:
                testSaveLoad();
                break;
            case 2:
                testIRISDataset();
                break;
            case 3:
                testBreastCancerDataset();
                break;
            case 4:
                compareOptimizers();
                break;
            case 5:
                System.out.println("\n🔄 Running all demos...\n");
                testSaveLoad();
                System.out.println("\n" + "=".repeat(60) + "\n");
                Thread.sleep(2000);
                testIRISDataset();
                System.out.println("\n" + "=".repeat(60) + "\n");
                Thread.sleep(2000);
                testBreastCancerDataset();
                System.out.println("\n" + "=".repeat(60) + "\n");
                Thread.sleep(2000);
                compareOptimizers();
                break;
            default:
                System.out.println("Invalid choice!");
        }
        
        System.out.println("\n✅ Demo completed!");
    }
}