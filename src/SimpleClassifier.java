public class SimpleClassifier {
    public static void main(String[] args) {
        System.out.println("=== Simple Classification: AND Gate ===\n");
        
        // AND gate truth table
        double[][] inputs = {
            {0, 0},
            {0, 1},
            {1, 0},
            {1, 1}
        };
        
        double[][] targets = {
            {0},  // 0 AND 0 = 0
            {0},  // 0 AND 1 = 0
            {0},  // 1 AND 0 = 0
            {1}   // 1 AND 1 = 1
        };
        
        NeuralNetwork nn = new NeuralNetwork(2, 3, 1, 0.5);
        
        System.out.println("Training AND gate...");
        nn.train(inputs, targets, 5000, true);
        
        System.out.println("\n=== Testing AND Gate ===");
        for (int i = 0; i < inputs.length; i++) {
            double[] output = nn.predictProbabilities(inputs[i]);
            int predicted = nn.predict(inputs[i]);
            System.out.printf("%.0f AND %.0f = %.0f (predicted: %.4f, class: %d)%n", 
                inputs[i][0], inputs[i][1], targets[i][0], output[0], predicted);
        }
    }
}