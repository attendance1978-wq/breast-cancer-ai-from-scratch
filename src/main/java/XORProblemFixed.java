public class XORProblemFixed {
    public static void main(String[] args) {
        System.out.println("=== XOR Problem: Fixed Version ===\n");
        
        // XOR truth table
        double[][] inputs = {
            {0, 0},
            {0, 1},
            {1, 0},
            {1, 1}
        };
        
        double[][] targets = {
            {0},  // 0 XOR 0 = 0
            {1},  // 0 XOR 1 = 1
            {1},  // 1 XOR 0 = 1
            {0}   // 1 XOR 1 = 0
        };
        
        // Key changes for XOR:
        // 1. Larger hidden layer (8 neurons instead of 4)
        // 2. Higher learning rate (1.2 instead of 0.8)
        // 3. Tanh activation for hidden layer (better for XOR)
        ImprovedNeuralNetwork nn = new ImprovedNeuralNetwork(2, 8, 1, 1.2);
        
        System.out.println("Training XOR problem with improved network...");
        nn.train(inputs, targets, 20000, true);
        
        System.out.println("\n=== Final XOR Results ===");
        for (int i = 0; i < inputs.length; i++) {
            double[] prediction = nn.predictProbabilities(inputs[i]);
            int predicted = nn.predict(inputs[i]);
            System.out.printf("%d XOR %d = %.0f (predicted: %.4f, class: %d)%n", 
                (int)inputs[i][0], (int)inputs[i][1], targets[i][0], prediction[0], predicted);
        }
        
        // Additional test: Show confidence
        System.out.println("\n=== Confidence Analysis ===");
        for (int i = 0; i < inputs.length; i++) {
            double[] pred = nn.predictProbabilities(inputs[i]);
            double confidence = pred[0] > 0.5 ? pred[0] : 1 - pred[0];
            System.out.printf("Input [%d,%d]: %.0f → %.4f (confidence: %.1f%%)%n",
                (int)inputs[i][0], (int)inputs[i][1], targets[i][0], pred[0], confidence * 100);
        }
    }
}

// Improved neural network with tanh activation for XOR
class ImprovedNeuralNetwork {
    private int inputSize;
    private int hiddenSize;
    private int outputSize;
    private double learningRate;
    
    private double[][] W1;
    private double[] b1;
    private double[][] W2;
    private double[] b2;
    
    private double[] z1;
    private double[] a1;
    private double[] z2;
    private double[] a2;
    
    private java.util.Random random;
    
    public ImprovedNeuralNetwork(int inputSize, int hiddenSize, int outputSize, double learningRate) {
        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        this.outputSize = outputSize;
        this.learningRate = learningRate;
        this.random = new java.util.Random(42);
        
        initializeWeights();
    }
    
    private void initializeWeights() {
        W1 = new double[inputSize][hiddenSize];
        b1 = new double[hiddenSize];
        W2 = new double[hiddenSize][outputSize];
        b2 = new double[outputSize];
        
        // Xavier initialization for tanh
        double limit1 = Math.sqrt(6.0 / (inputSize + hiddenSize));
        double limit2 = Math.sqrt(6.0 / (hiddenSize + outputSize));
        
        for (int i = 0; i < inputSize; i++) {
            for (int j = 0; j < hiddenSize; j++) {
                W1[i][j] = (random.nextDouble() * 2 - 1) * limit1;
            }
        }
        
        for (int i = 0; i < hiddenSize; i++) {
            for (int j = 0; j < outputSize; j++) {
                W2[i][j] = (random.nextDouble() * 2 - 1) * limit2;
            }
        }
    }
    
    private double tanh(double x) {
        return Math.tanh(x);
    }
    
    private double tanhDerivative(double x) {
        return 1 - x * x;
    }
    
    private double sigmoid(double x) {
        x = Math.max(-500, Math.min(500, x));
        return 1.0 / (1.0 + Math.exp(-x));
    }
    
    public double[] forward(double[] input) {
        // Hidden layer with tanh (better for XOR)
        z1 = new double[hiddenSize];
        a1 = new double[hiddenSize];
        
        for (int j = 0; j < hiddenSize; j++) {
            double sum = 0;
            for (int i = 0; i < inputSize; i++) {
                sum += input[i] * W1[i][j];
            }
            z1[j] = sum + b1[j];
            a1[j] = tanh(z1[j]);
        }
        
        // Output layer with sigmoid
        z2 = new double[outputSize];
        a2 = new double[outputSize];
        
        for (int k = 0; k < outputSize; k++) {
            double sum = 0;
            for (int j = 0; j < hiddenSize; j++) {
                sum += a1[j] * W2[j][k];
            }
            z2[k] = sum + b2[k];
            a2[k] = sigmoid(z2[k]);
        }
        
        return a2;
    }
    
    public void backward(double[] input, double[] target) {
        // Output layer gradients
        double[] dz2 = new double[outputSize];
        for (int i = 0; i < outputSize; i++) {
            dz2[i] = a2[i] - target[i];
        }
        
        // Hidden layer gradients
        double[] dz1 = new double[hiddenSize];
        for (int j = 0; j < hiddenSize; j++) {
            double error = 0;
            for (int k = 0; k < outputSize; k++) {
                error += dz2[k] * W2[j][k];
            }
            dz1[j] = error * tanhDerivative(a1[j]);
        }
        
        // Update weights and biases
        for (int j = 0; j < hiddenSize; j++) {
            for (int k = 0; k < outputSize; k++) {
                W2[j][k] -= learningRate * dz2[k] * a1[j];
            }
        }
        
        for (int k = 0; k < outputSize; k++) {
            b2[k] -= learningRate * dz2[k];
        }
        
        for (int i = 0; i < inputSize; i++) {
            for (int j = 0; j < hiddenSize; j++) {
                W1[i][j] -= learningRate * dz1[j] * input[i];
            }
        }
        
        for (int j = 0; j < hiddenSize; j++) {
            b1[j] -= learningRate * dz1[j];
        }
    }
    
    public void train(double[][] inputs, double[][] targets, int epochs, boolean verbose) {
        double bestLoss = Double.MAX_VALUE;
        int noImprovementCount = 0;
        
        for (int epoch = 0; epoch < epochs; epoch++) {
            double totalLoss = 0;
            
            // Shuffle training data each epoch
            int[] indices = new int[inputs.length];
            for (int i = 0; i < indices.length; i++) indices[i] = i;
            for (int i = indices.length - 1; i > 0; i--) {
                int j = random.nextInt(i + 1);
                int temp = indices[i];
                indices[i] = indices[j];
                indices[j] = temp;
            }
            
            for (int idx : indices) {
                double[] output = forward(inputs[idx]);
                backward(inputs[idx], targets[idx]);
                
                // Binary cross-entropy loss
                double eps = 1e-7;
                double pred = Math.max(eps, Math.min(1 - eps, output[0]));
                double loss = -targets[idx][0] * Math.log(pred) - (1 - targets[idx][0]) * Math.log(1 - pred);
                totalLoss += loss;
            }
            
            double avgLoss = totalLoss / inputs.length;
            
            // Check for improvement
            if (avgLoss < bestLoss - 0.001) {
                bestLoss = avgLoss;
                noImprovementCount = 0;
            } else {
                noImprovementCount++;
            }
            
            // Learning rate decay if stuck
            if (noImprovementCount > 2000 && learningRate > 0.1) {
                learningRate *= 0.95;
                if (verbose && epoch % 1000 == 0) {
                    System.out.printf("Epoch %d, Loss: %.6f (reducing learning rate to %.4f)%n", 
                        epoch, avgLoss, learningRate);
                }
            }
            
            if (verbose && epoch % 1000 == 0) {
                System.out.printf("Epoch %d, Average Loss: %.6f, LR: %.4f%n", epoch, avgLoss, learningRate);
            }
        }
    }
    
    public int predict(double[] input) {
        double[] output = forward(input);
        return output[0] > 0.5 ? 1 : 0;
    }
    
    public double[] predictProbabilities(double[] input) {
        return forward(input);
    }
}