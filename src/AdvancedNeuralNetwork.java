import java.io.*;
import java.util.*;
import javax.swing.*;
import java.awt.*;

public class AdvancedNeuralNetwork implements Serializable {
    private static final long serialVersionUID = 1L;
    
    // Network architecture
    private int[] layers;
    private double learningRate;
    private String optimizer;
    private double momentum;
    
    // Weights and biases for multiple layers
    private ArrayList<double[][]> weights;
    private ArrayList<double[]> biases;
    
    // For momentum
    private ArrayList<double[][]> velocityWeights;
    private ArrayList<double[]> velocityBiases;
    
    // For Adam optimizer
    private ArrayList<double[][]> mWeights, vWeights;
    private ArrayList<double[]> mBiases, vBiases;
    private int timestep;
    
    // Tracking (made public for demo access)
    public ArrayList<Double> lossHistory;
    public ArrayList<Double> accuracyHistory;
    
    // Cached values for backprop
    private transient ArrayList<double[]> zValues;
    private transient ArrayList<double[]> aValues;
    
    private Random random;
    
    public AdvancedNeuralNetwork(int[] layers, double learningRate, String optimizer, double momentum) {
        this.layers = layers;
        this.learningRate = learningRate;
        this.optimizer = optimizer;
        this.momentum = momentum;
        this.random = new Random(42);
        this.lossHistory = new ArrayList<>();
        this.accuracyHistory = new ArrayList<>();
        this.timestep = 0;
        
        initializeWeights();
        initializeOptimizers();
    }
    
    private void initializeWeights() {
        weights = new ArrayList<>();
        biases = new ArrayList<>();
        
        for (int i = 0; i < layers.length - 1; i++) {
            int inputSize = layers[i];
            int outputSize = layers[i + 1];
            
            double[][] w = new double[inputSize][outputSize];
            double[] b = new double[outputSize];
            
            // Xavier/Glorot initialization
            double limit = Math.sqrt(6.0 / (inputSize + outputSize));
            for (int j = 0; j < inputSize; j++) {
                for (int k = 0; k < outputSize; k++) {
                    w[j][k] = (random.nextDouble() * 2 - 1) * limit;
                }
            }
            
            weights.add(w);
            biases.add(b);
        }
    }
    
    private void initializeOptimizers() {
        switch (optimizer.toLowerCase()) {
            case "momentum":
                velocityWeights = new ArrayList<>();
                velocityBiases = new ArrayList<>();
                for (int i = 0; i < layers.length - 1; i++) {
                    double[][] vw = new double[layers[i]][layers[i + 1]];
                    double[] vb = new double[layers[i + 1]];
                    velocityWeights.add(vw);
                    velocityBiases.add(vb);
                }
                break;
                
            case "adam":
                mWeights = new ArrayList<>();
                vWeights = new ArrayList<>();
                mBiases = new ArrayList<>();
                vBiases = new ArrayList<>();
                for (int i = 0; i < layers.length - 1; i++) {
                    mWeights.add(new double[layers[i]][layers[i + 1]]);
                    vWeights.add(new double[layers[i]][layers[i + 1]]);
                    mBiases.add(new double[layers[i + 1]]);
                    vBiases.add(new double[layers[i + 1]]);
                }
                break;
        }
    }
    
    private double relu(double x) {
        return Math.max(0, x);
    }
    
    private double reluDerivative(double x) {
        return x > 0 ? 1 : 0;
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
    
    private double[] softmax(double[] x) {
        double max = Double.NEGATIVE_INFINITY;
        for (double v : x) max = Math.max(max, v);
        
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
    
    private String getActivationForLayer(int layerIndex) {
        if (layerIndex == layers.length - 2) {
            if (layers[layerIndex + 1] == 1) return "sigmoid";
            return "softmax";
        }
        return "relu";
    }
    
    public double[] forward(double[] input) {
        zValues = new ArrayList<>();
        aValues = new ArrayList<>();
        
        double[] current = input.clone();
        aValues.add(current);
        
        for (int layer = 0; layer < weights.size(); layer++) {
            double[][] w = weights.get(layer);
            double[] b = biases.get(layer);
            int outputSize = layers[layer + 1];
            
            double[] z = new double[outputSize];
            double[] a = new double[outputSize];
            
            for (int j = 0; j < outputSize; j++) {
                double sum = 0;
                for (int i = 0; i < current.length; i++) {
                    sum += current[i] * w[i][j];
                }
                z[j] = sum + b[j];
            }
            
            String activation = getActivationForLayer(layer);
            for (int j = 0; j < outputSize; j++) {
                switch (activation) {
                    case "relu":
                        a[j] = relu(z[j]);
                        break;
                    case "tanh":
                        a[j] = tanh(z[j]);
                        break;
                    case "sigmoid":
                        a[j] = sigmoid(z[j]);
                        break;
                }
            }
            
            if (activation.equals("softmax")) {
                a = softmax(z);
            }
            
            zValues.add(z);
            aValues.add(a);
            current = a;
        }
        
        return current;
    }
    
    public void backward(double[] input, double[] target) {
        int numLayers = weights.size();
        
        double[] output = aValues.get(aValues.size() - 1);
        double[] dz = new double[output.length];
        
        String lastActivation = getActivationForLayer(numLayers - 1);
        if (lastActivation.equals("softmax") || lastActivation.equals("sigmoid")) {
            for (int i = 0; i < output.length; i++) {
                dz[i] = output[i] - target[i];
            }
        }
        
        ArrayList<double[]> deltas = new ArrayList<>();
        deltas.add(dz);
        
        for (int layer = numLayers - 2; layer >= 0; layer--) {
            double[] prevDelta = deltas.get(deltas.size() - 1);
            double[][] w = weights.get(layer + 1);
            double[] z = zValues.get(layer);
            String activation = getActivationForLayer(layer);
            
            double[] newDelta = new double[layers[layer + 1]];
            for (int j = 0; j < newDelta.length; j++) {
                double sum = 0;
                for (int k = 0; k < prevDelta.length; k++) {
                    sum += prevDelta[k] * w[j][k];
                }
                
                double derivative;
                switch (activation) {
                    case "relu":
                        derivative = reluDerivative(aValues.get(layer + 1)[j]);
                        break;
                    case "tanh":
                        derivative = tanhDerivative(aValues.get(layer + 1)[j]);
                        break;
                    default:
                        derivative = 1;
                }
                newDelta[j] = sum * derivative;
            }
            deltas.add(newDelta);
        }
        
        Collections.reverse(deltas);
        
        for (int layer = 0; layer < numLayers; layer++) {
            double[] prevActivation = aValues.get(layer);
            double[] delta = deltas.get(layer);
            double[][] w = weights.get(layer);
            double[] b = biases.get(layer);
            
            double[][] dw = new double[prevActivation.length][delta.length];
            double[] db = delta.clone();
            
            for (int i = 0; i < prevActivation.length; i++) {
                for (int j = 0; j < delta.length; j++) {
                    dw[i][j] = prevActivation[i] * delta[j];
                }
            }
            
            updateParameters(layer, dw, db);
        }
    }
    
    private void updateParameters(int layer, double[][] dw, double[] db) {
        double lr = learningRate;
        
        switch (optimizer.toLowerCase()) {
            case "momentum":
                double[][] vw = velocityWeights.get(layer);
                double[] vb = velocityBiases.get(layer);
                
                for (int i = 0; i < dw.length; i++) {
                    for (int j = 0; j < dw[0].length; j++) {
                        vw[i][j] = momentum * vw[i][j] - lr * dw[i][j];
                        weights.get(layer)[i][j] += vw[i][j];
                    }
                }
                for (int j = 0; j < db.length; j++) {
                    vb[j] = momentum * vb[j] - lr * db[j];
                    biases.get(layer)[j] += vb[j];
                }
                break;
                
            case "adam":
                timestep++;
                double beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8;
                
                double[][] mw = mWeights.get(layer);
                double[][] vwAdam = vWeights.get(layer);
                double[] mb = mBiases.get(layer);
                double[] vbAdam = vBiases.get(layer);
                
                for (int i = 0; i < dw.length; i++) {
                    for (int j = 0; j < dw[0].length; j++) {
                        mw[i][j] = beta1 * mw[i][j] + (1 - beta1) * dw[i][j];
                        vwAdam[i][j] = beta2 * vwAdam[i][j] + (1 - beta2) * dw[i][j] * dw[i][j];
                        
                        double mHat = mw[i][j] / (1 - Math.pow(beta1, timestep));
                        double vHat = vwAdam[i][j] / (1 - Math.pow(beta2, timestep));
                        
                        weights.get(layer)[i][j] -= lr * mHat / (Math.sqrt(vHat) + epsilon);
                    }
                }
                
                for (int j = 0; j < db.length; j++) {
                    mb[j] = beta1 * mb[j] + (1 - beta1) * db[j];
                    vbAdam[j] = beta2 * vbAdam[j] + (1 - beta2) * db[j] * db[j];
                    
                    double mHat = mb[j] / (1 - Math.pow(beta1, timestep));
                    double vHat = vbAdam[j] / (1 - Math.pow(beta2, timestep));
                    
                    biases.get(layer)[j] -= lr * mHat / (Math.sqrt(vHat) + epsilon);
                }
                break;
                
            default: // SGD
                for (int i = 0; i < dw.length; i++) {
                    for (int j = 0; j < dw[0].length; j++) {
                        weights.get(layer)[i][j] -= lr * dw[i][j];
                    }
                }
                for (int j = 0; j < db.length; j++) {
                    biases.get(layer)[j] -= lr * db[j];
                }
        }
    }
    
    public void train(double[][] inputs, double[][] targets, int epochs, boolean verbose) {
        for (int epoch = 0; epoch < epochs; epoch++) {
            double totalLoss = 0;
            int correct = 0;
            
            // Shuffle data
            Integer[] indices = new Integer[inputs.length];
            for (int i = 0; i < indices.length; i++) indices[i] = i;
            Collections.shuffle(Arrays.asList(indices), random);
            
            for (int idx : indices) {
                double[] output = forward(inputs[idx]);
                backward(inputs[idx], targets[idx]);
                
                // Calculate loss
                double loss = 0;
                if (output.length == 1) {
                    double eps = 1e-7;
                    double pred = Math.max(eps, Math.min(1 - eps, output[0]));
                    loss = -targets[idx][0] * Math.log(pred) - (1 - targets[idx][0]) * Math.log(1 - pred);
                    if ((pred > 0.5 && targets[idx][0] == 1) || (pred <= 0.5 && targets[idx][0] == 0)) {
                        correct++;
                    }
                } else {
                    for (int i = 0; i < output.length; i++) {
                        if (targets[idx][i] > 0) {
                            loss -= Math.log(Math.max(output[i], 1e-7));
                        }
                    }
                    int predicted = argmax(output);
                    int actual = argmax(targets[idx]);
                    if (predicted == actual) correct++;
                }
                totalLoss += loss;
            }
            
            double avgLoss = totalLoss / inputs.length;
            double accuracy = (double) correct / inputs.length * 100;
            
            lossHistory.add(avgLoss);
            accuracyHistory.add(accuracy);
            
            if (verbose && (epoch % 100 == 0 || epoch == epochs - 1)) {
                System.out.printf("Epoch %d, Loss: %.6f, Accuracy: %.2f%%%n", epoch, avgLoss, accuracy);
            }
        }
    }
    
    private int argmax(double[] arr) {
        int maxIdx = 0;
        for (int i = 1; i < arr.length; i++) {
            if (arr[i] > arr[maxIdx]) maxIdx = i;
        }
        return maxIdx;
    }
    
    public int predict(double[] input) {
        double[] output = forward(input);
        if (output.length == 1) {
            return output[0] > 0.5 ? 1 : 0;
        }
        return argmax(output);
    }
    
    public double[] predictProbabilities(double[] input) {
        return forward(input);
    }
    
    // 1. SAVE MODEL
    public void saveModel(String filename) throws IOException {
        try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(filename))) {
            oos.writeObject(this);
            System.out.println("Model saved to " + filename);
        }
    }
    
    // 1. LOAD MODEL
    public static AdvancedNeuralNetwork loadModel(String filename) throws IOException, ClassNotFoundException {
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(filename))) {
            AdvancedNeuralNetwork nn = (AdvancedNeuralNetwork) ois.readObject();
            System.out.println("Model loaded from " + filename);
            return nn;
        }
    }
    
    // 4. VISUALIZATION
    public void plotLoss() {
        SwingUtilities.invokeLater(() -> {
            JFrame frame = new JFrame("Training Loss");
            frame.setDefaultCloseOperation(JFrame.DISPOSE_ON_CLOSE);
            frame.setSize(800, 600);
            
            JPanel panel = new JPanel() {
                @Override
                protected void paintComponent(Graphics g) {
                    super.paintComponent(g);
                    Graphics2D g2d = (Graphics2D) g;
                    g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                    
                    int width = getWidth();
                    int height = getHeight();
                    int padding = 50;
                    
                    g2d.setColor(Color.BLACK);
                    g2d.drawLine(padding, height - padding, width - padding, height - padding);
                    g2d.drawLine(padding, padding, padding, height - padding);
                    
                    g2d.drawString("Epoch", width / 2, height - 10);
                    g2d.drawString("Loss", 10, height / 2);
                    
                    if (lossHistory.isEmpty()) return;
                    
                    double maxLoss = lossHistory.stream().max(Double::compare).orElse(1.0);
                    double minLoss = lossHistory.stream().min(Double::compare).orElse(0.0);
                    if (maxLoss == minLoss) maxLoss = minLoss + 1;
                    
                    g2d.setColor(Color.BLUE);
                    int prevX = padding;
                    int prevY = height - padding - (int)((lossHistory.get(0) - minLoss) / (maxLoss - minLoss) * (height - 2 * padding));
                    
                    for (int i = 1; i < lossHistory.size(); i++) {
                        int x = padding + (int)((double)i / lossHistory.size() * (width - 2 * padding));
                        int y = height - padding - (int)((lossHistory.get(i) - minLoss) / (maxLoss - minLoss) * (height - 2 * padding));
                        g2d.drawLine(prevX, prevY, x, y);
                        prevX = x;
                        prevY = y;
                    }
                    
                    g2d.setColor(Color.RED);
                    g2d.drawString(String.format("Final Loss: %.6f", lossHistory.get(lossHistory.size() - 1)), 
                                   padding, padding + 20);
                }
            };
            
            frame.add(panel);
            frame.setVisible(true);
        });
    }
    
    public void printArchitecture() {
        System.out.println("\n=== Neural Network Architecture ===");
        System.out.print("Layer Sizes: ");
        for (int i = 0; i < layers.length; i++) {
            System.out.print(layers[i]);
            if (i < layers.length - 1) System.out.print(" → ");
        }
        System.out.println();
        System.out.println("Optimizer: " + optimizer);
        System.out.println("Learning Rate: " + learningRate);
        System.out.println("Total Parameters: " + getTotalParameters());
        System.out.println("=====================================\n");
    }
    
    private int getTotalParameters() {
        int total = 0;
        for (int i = 0; i < layers.length - 1; i++) {
            total += layers[i] * layers[i + 1];
            total += layers[i + 1];
        }
        return total;
    }
}