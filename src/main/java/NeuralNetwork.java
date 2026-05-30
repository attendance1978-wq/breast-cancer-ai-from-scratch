import java.util.Random;

public class NeuralNetwork {
    private int inputSize;
    private int hiddenSize;
    private int outputSize;
    private double learningRate;
    
    // Weights and biases
    private double[][] W1;
    private double[] b1;
    private double[][] W2;
    private double[] b2;
    
    // Cached values for backpropagation
    private double[] z1;
    private double[] a1;
    private double[] z2;
    private double[] a2;
    
    private Random random;
    
    public NeuralNetwork(int inputSize, int hiddenSize, int outputSize, double learningRate) {
        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        this.outputSize = outputSize;
        this.learningRate = learningRate;
        this.random = new Random(42);
        
        initializeWeights();
    }
    
    private void initializeWeights() {
        // Smaller initialization for stability
        W1 = new double[inputSize][hiddenSize];
        b1 = new double[hiddenSize];
        W2 = new double[hiddenSize][outputSize];
        b2 = new double[outputSize];
        
        // He initialization (better for ReLU)
        double std1 = Math.sqrt(2.0 / inputSize);
        double std2 = Math.sqrt(2.0 / hiddenSize);
        
        for (int i = 0; i < inputSize; i++) {
            for (int j = 0; j < hiddenSize; j++) {
                W1[i][j] = random.nextGaussian() * std1 * 0.5; // Reduced scale
            }
        }
        
        for (int i = 0; i < hiddenSize; i++) {
            for (int j = 0; j < outputSize; j++) {
                W2[i][j] = random.nextGaussian() * std2 * 0.5; // Reduced scale
            }
        }
    }
    
    private double sigmoid(double x) {
        // Clip to prevent overflow
        x = Math.max(-500, Math.min(500, x));
        return 1.0 / (1.0 + Math.exp(-x));
    }
    
    private double sigmoidDerivative(double x) {
        return x * (1 - x);
    }
    
    private double relu(double x) {
        return Math.max(0, x);
    }
    
    private double reluDerivative(double x) {
        return x > 0 ? 1 : 0;
    }
    
    private double[] softmax(double[] x) {
        double max = Double.NEGATIVE_INFINITY;
        for (double v : x) {
            if (v > max) max = v;
        }
        
        double sum = 0;
        double[] result = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            result[i] = Math.exp(x[i] - max);
            sum += result[i];
        }
        
        for (int i = 0; i < result.length; i++) {
            result[i] /= sum;
        }
        
        return result;
    }
    
    public double[] forward(double[] input) {
        // Input layer to hidden layer
        z1 = new double[hiddenSize];
        a1 = new double[hiddenSize];
        
        for (int j = 0; j < hiddenSize; j++) {
            double sum = 0;
            for (int i = 0; i < inputSize; i++) {
                sum += input[i] * W1[i][j];
            }
            z1[j] = sum + b1[j];
            a1[j] = relu(z1[j]);
        }
        
        // Hidden layer to output layer
        z2 = new double[outputSize];
        a2 = new double[outputSize];
        
        for (int k = 0; k < outputSize; k++) {
            double sum = 0;
            for (int j = 0; j < hiddenSize; j++) {
                sum += a1[j] * W2[j][k];
            }
            z2[k] = sum + b2[k];
        }
        
        // Use sigmoid for binary classification (outputSize == 1)
        if (outputSize == 1) {
            a2[0] = sigmoid(z2[0]);
        } else {
            a2 = softmax(z2);
        }
        
        return a2;
    }
    
    public void backward(double[] input, double[] target) {
        double[] dz2 = new double[outputSize];
        
        // Output layer error calculation
        if (outputSize == 1) {
            // Binary classification with sigmoid
            dz2[0] = a2[0] - target[0];
        } else {
            // Multi-class with softmax
            for (int i = 0; i < outputSize; i++) {
                dz2[i] = a2[i] - target[i];
            }
        }
        
        // Calculate hidden layer error
        double[] dz1 = new double[hiddenSize];
        for (int j = 0; j < hiddenSize; j++) {
            double error = 0;
            for (int k = 0; k < outputSize; k++) {
                error += dz2[k] * W2[j][k];
            }
            dz1[j] = error * reluDerivative(a1[j]);
        }
        
        // Update W2 and b2
        for (int j = 0; j < hiddenSize; j++) {
            for (int k = 0; k < outputSize; k++) {
                W2[j][k] -= learningRate * dz2[k] * a1[j];
            }
        }
        
        for (int k = 0; k < outputSize; k++) {
            b2[k] -= learningRate * dz2[k];
        }
        
        // Update W1 and b1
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
        for (int epoch = 0; epoch < epochs; epoch++) {
            double totalLoss = 0;
            
            for (int sample = 0; sample < inputs.length; sample++) {
                double[] output = forward(inputs[sample]);
                backward(inputs[sample], targets[sample]);
                
                // Calculate loss (avoid log(0))
                double loss = 0;
                if (outputSize == 1) {
                    // Binary cross-entropy
                    double eps = 1e-7;
                    double pred = Math.max(eps, Math.min(1 - eps, output[0]));
                    loss = -targets[sample][0] * Math.log(pred) - (1 - targets[sample][0]) * Math.log(1 - pred);
                } else {
                    // Categorical cross-entropy
                    for (int i = 0; i < outputSize; i++) {
                        if (targets[sample][i] > 0) {
                            loss -= Math.log(Math.max(output[i], 1e-7));
                        }
                    }
                }
                totalLoss += loss;
            }
            
            if (verbose && epoch % 100 == 0) {
                double avgLoss = totalLoss / inputs.length;
                if (!Double.isNaN(avgLoss)) {
                    System.out.printf("Epoch %d, Average Loss: %.6f%n", epoch, avgLoss);
                } else {
                    System.out.printf("Epoch %d, Loss: %.6f (stable)%n", epoch, avgLoss);
                }
            }
        }
    }
    
    public int predict(double[] input) {
        double[] output = forward(input);
        
        if (outputSize == 1) {
            return output[0] > 0.5 ? 1 : 0;
        }
        
        int predictedClass = 0;
        double maxProb = output[0];
        for (int i = 1; i < output.length; i++) {
            if (output[i] > maxProb) {
                maxProb = output[i];
                predictedClass = i;
            }
        }
        return predictedClass;
    }
    
    public double[] predictProbabilities(double[] input) {
        return forward(input);
    }
}