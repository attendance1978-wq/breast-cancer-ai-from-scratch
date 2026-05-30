public class ORGate {
    public static void main(String[] args) {
        System.out.println("=== OR Gate (Easiest to learn) ===\n");
        
        double[][] inputs = {
            {0, 0},
            {0, 1},
            {1, 0},
            {1, 1}
        };
        
        double[][] targets = {
            {0},
            {1},
            {1},
            {1}
        };
        
        NeuralNetwork nn = new NeuralNetwork(2, 2, 1, 0.3);
        
        System.out.println("Training OR gate...");
        nn.train(inputs, targets, 2000, true);
        
        System.out.println("\n=== Results ===");
        for (int i = 0; i < inputs.length; i++) {
            double[] output = nn.predictProbabilities(inputs[i]);
            int predicted = nn.predict(inputs[i]);
            System.out.printf("%.0f OR %.0f = %.0f (predicted: %.4f, class: %d)%n", 
                inputs[i][0], inputs[i][1], targets[i][0], output[0], predicted);
        }
    }
}