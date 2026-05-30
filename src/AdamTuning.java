public class AdamTuning {
    public static void main(String[] args) throws Exception {
        System.out.println("=== Tuning Adam Optimizer for XOR ===\n");
        
        double[][] xorInputs = {{0,0}, {0,1}, {1,0}, {1,1}};
        double[][] xorTargets = {{0}, {1}, {1}, {0}};
        int[] layers = {2, 8, 1};
        
        double[] learningRates = {0.3, 0.1, 0.05, 0.01, 0.005};
        
        System.out.println("Learning Rate → Accuracy | Final Loss");
        System.out.println("-------------------------------------");
        
        for (double lr : learningRates) {
            AdvancedNeuralNetwork nn = new AdvancedNeuralNetwork(layers, lr, "adam", 0.9);
            nn.train(xorInputs, xorTargets, 2000, false);
            
            int correct = 0;
            for (int i = 0; i < xorInputs.length; i++) {
                if (nn.predict(xorInputs[i]) == xorTargets[i][0]) correct++;
            }
            
            double finalLoss = nn.lossHistory.get(nn.lossHistory.size() - 1);
            System.out.printf("    %.3f        →    %d/4 (%.0f%%)    |    %.6f%n", 
                lr, correct, (correct/4.0)*100, finalLoss);
        }
    }
}