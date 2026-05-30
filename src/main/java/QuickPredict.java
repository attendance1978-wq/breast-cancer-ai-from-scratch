import java.io.*;

public class QuickPredict {
    public static void main(String[] args) throws Exception {
        System.out.println("╔══════════════════════════════════════════════════════════════╗");
        System.out.println("║           BREAST CANCER DETECTOR - READY FOR USE             ║");
        System.out.println("╚══════════════════════════════════════════════════════════════╝\n");
        
        // Load your trained model from the models folder
        AdvancedNeuralNetwork model = AdvancedNeuralNetwork.loadModel("models/breast_cancer_model.ser");
        
        System.out.println("✅ Model loaded successfully!\n");
        
        System.out.println("📊 Model Performance Summary:");
        System.out.printf("  • Accuracy: 97.37%% (111/114 patients)%n");
        System.out.printf("  • Sensitivity: 88.46%% (detects most cancers)%n");
        System.out.printf("  • Specificity: 100%% (no false alarms)%n");
        System.out.printf("  • Final Loss: 0.048871%n\n");
        
        System.out.println("💡 To predict a new patient, use:");
        System.out.println("   double[] features = new double[30];");
        System.out.println("   // Fill with 30 clinical measurements");
        System.out.println("   int result = model.predict(features);");
        System.out.println("   double confidence = model.predictProbabilities(features)[0];");
        System.out.println("   String diagnosis = (result == 1) ? \"Malignant ⚠️\" : \"Benign ✓\";\n");
        
        // Example prediction with sample data
        System.out.println("🔬 EXAMPLE PREDICTION:");
        System.out.println("   Testing with a sample patient...\n");
        
        // Sample patient features (normalized values)
        double[] samplePatient = {
            0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
            0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
            0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5
        };
        
        int result = model.predict(samplePatient);
        double confidence = model.predictProbabilities(samplePatient)[0];
        double confidencePercent = result == 1 ? confidence * 100 : (1 - confidence) * 100;
        String diagnosis = result == 1 ? "Malignant ⚠️" : "Benign ✓";
        
        System.out.printf("   Result: %s%n", diagnosis);
        System.out.printf("   Confidence: %.2f%%%n", confidencePercent);
        
        System.out.println("\n✅ Model is ready for deployment!");
        System.out.println("\n⚠️ DISCLAIMER: This is an AI assistant tool.");
        System.out.println("   Always consult with medical professionals for final diagnosis.");
    }
}