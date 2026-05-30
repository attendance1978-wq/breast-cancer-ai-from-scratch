public class XORWithMomentum {
    public static void main(String[] args) {
        System.out.println("=== XOR Problem: With Momentum Optimization ===\n");
        
        double[][] inputs = {
            {0, 0}, {0, 1}, {1, 0}, {1, 1}
        };
        
        double[][] targets = {
            {0}, {1}, {1}, {0}
        };
        
        MomentumNeuralNetwork nn = new MomentumNeuralNetwork(2, 6, 1, 0.5, 0.9);
        
        System.out.println("Training with momentum...");
        nn.train(inputs, targets, 15000, true);
        
        System.out.println("\n=== XOR Results ===");
        for (int i = 0; i < inputs.length; i++) {
            double[] pred = nn.predictProbabilities(inputs[i]);
            int predicted = nn.predict(inputs[i]);
            System.out.printf("%d XOR %d = %.0f (predicted: %.4f, class: %d)%n",
                (int)inputs[i][0], (int)inputs[i][1], targets[i][0], pred[0], predicted);
        }
    }
}

class MomentumNeuralNetwork {
    private int inputSize, hiddenSize, outputSize;
    private double learningRate, momentum;
    
    private double[][] W1, W2;
    private double[] b1, b2;
    private double[][] vW1, vW2;  // Velocity for momentum
    private double[] vb1, vb2;
    
    private double[] a1, a2;
    private java.util.Random random;
    
    public MomentumNeuralNetwork(int inputSize, int hiddenSize, int outputSize, double learningRate, double momentum) {
        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        this.outputSize = outputSize;
        this.learningRate = learningRate;
        this.momentum = momentum;
        this.random = new java.util.Random(42);
        
        W1 = new double[inputSize][hiddenSize];
        W2 = new double[hiddenSize][outputSize];
        b1 = new double[hiddenSize];
        b2 = new double[outputSize];
        
        vW1 = new double[inputSize][hiddenSize];
        vW2 = new double[hiddenSize][outputSize];
        vb1 = new double[hiddenSize];
        vb2 = new double[outputSize];
        
        initializeWeights();
    }
    
    private void initializeWeights() {
        for (int i = 0; i < inputSize; i++)
            for (int j = 0; j < hiddenSize; j++)
                W1[i][j] = (random.nextDouble() - 0.5) * 2;
        
        for (int i = 0; i < hiddenSize; i++)
            for (int j = 0; j < outputSize; j++)
                W2[i][j] = (random.nextDouble() - 0.5) * 2;
    }
    
    private double sigmoid(double x) {
        return 1.0 / (1.0 + Math.exp(-Math.max(-500, Math.min(500, x))));
    }
    
    private double relu(double x) {
        return Math.max(0.01 * x, x);  // Leaky ReLU
    }
    
    private double reluDerivative(double x) {
        return x > 0 ? 1 : 0.01;
    }
    
    public double[] forward(double[] input) {
        a1 = new double[hiddenSize];
        for (int j = 0; j < hiddenSize; j++) {
            double sum = 0;
            for (int i = 0; i < inputSize; i++) sum += input[i] * W1[i][j];
            a1[j] = relu(sum + b1[j]);
        }
        
        a2 = new double[outputSize];
        for (int k = 0; k < outputSize; k++) {
            double sum = 0;
            for (int j = 0; j < hiddenSize; j++) sum += a1[j] * W2[j][k];
            a2[k] = sigmoid(sum + b2[k]);
        }
        return a2;
    }
    
    public void train(double[][] inputs, double[][] targets, int epochs, boolean verbose) {
        for (int epoch = 0; epoch < epochs; epoch++) {
            double totalLoss = 0;
            
            for (int n = 0; n < inputs.length; n++) {
                double[] output = forward(inputs[n]);
                
                // Loss and gradients
                double[] dz2 = new double[outputSize];
                for (int k = 0; k < outputSize; k++) {
                    dz2[k] = output[k] - targets[n][k];
                    totalLoss -= targets[n][k] * Math.log(Math.max(output[k], 1e-7));
                }
                
                double[] dz1 = new double[hiddenSize];
                for (int j = 0; j < hiddenSize; j++) {
                    double error = 0;
                    for (int k = 0; k < outputSize; k++) error += dz2[k] * W2[j][k];
                    dz1[j] = error * reluDerivative(a1[j]);
                }
                
                // Update with momentum
                for (int j = 0; j < hiddenSize; j++) {
                    for (int k = 0; k < outputSize; k++) {
                        vW2[j][k] = momentum * vW2[j][k] - learningRate * dz2[k] * a1[j];
                        W2[j][k] += vW2[j][k];
                    }
                }
                
                for (int k = 0; k < outputSize; k++) {
                    vb2[k] = momentum * vb2[k] - learningRate * dz2[k];
                    b2[k] += vb2[k];
                }
                
                for (int i = 0; i < inputSize; i++) {
                    for (int j = 0; j < hiddenSize; j++) {
                        vW1[i][j] = momentum * vW1[i][j] - learningRate * dz1[j] * inputs[n][i];
                        W1[i][j] += vW1[i][j];
                    }
                }
                
                for (int j = 0; j < hiddenSize; j++) {
                    vb1[j] = momentum * vb1[j] - learningRate * dz1[j];
                    b1[j] += vb1[j];
                }
            }
            
            if (verbose && (epoch % 1000 == 0 || epoch == epochs - 1)) {
                System.out.printf("Epoch %d, Loss: %.6f%n", epoch, totalLoss / inputs.length);
            }
        }
    }
    
    public int predict(double[] input) {
        return forward(input)[0] > 0.5 ? 1 : 0;
    }
    
    public double[] predictProbabilities(double[] input) {
        return forward(input);
    }
}