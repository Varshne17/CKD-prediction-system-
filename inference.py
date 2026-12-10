import pickle
import numpy as np
import pandas as pd

MODEL_PATH = 'models/model.pkl'

class CKDPredictor:
    def __init__(self):
        self.model = None
        self.feature_names = None
        self.mappings = None
        self.load_model()

    def load_model(self):
        with open(MODEL_PATH, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.feature_names = data['feature_names']
            self.mappings = data['mappings']

    def predict(self, input_data):
        """
        input_data: dict containing feature values
        return: prediction (0 or 1), probability
        """
        # Create DataFrame from input features
        # We need to ensure all features are present and in the correct order
        
        # Prepare a dictionary with all features initialized to 0 or NaN
        # Ideally, input_data should contain all required fields. 
        # For missing fields, we can use 0 or mean (but we don't have mean saved, so 0 for now)
        
        processed_data = {}
        
        for feature in self.feature_names:
            value = input_data.get(feature)
            
            # Apply mapping if feature is categorical
            if feature in self.mappings:
                # Handle case where value might not be in mapping (e.g. valid string but not in map)
                # If value is string and in mapping, map it.
                if isinstance(value, str):
                    value = value.strip()
                
                mapped_val = self.mappings[feature].get(value, 0) # Default to 0 if not found
                processed_data[feature] = mapped_val
            else:
                # Numeric features
                try:
                    processed_data[feature] = float(value)
                except (ValueError, TypeError):
                    processed_data[feature] = 0.0 # Default to 0 if conversion fails

        # Create DataFrame single row
        df = pd.DataFrame([processed_data], columns=self.feature_names)
        
        # Predict
        prediction = self.model.predict(df)[0]
        probability = self.model.predict_proba(df)[0][1] # Probability of CKD
        
        return prediction, probability

    def generate_shap_plot(self, input_data):
        import shap
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg') # Use non-interactive backend
        import uuid
        import os

        # Process input data similar to predict method
        processed_data = {}
        for feature in self.feature_names:
            value = input_data.get(feature)
            if feature in self.mappings:
                if isinstance(value, str):
                    value = value.strip()
                mapped_val = self.mappings[feature].get(value, 0)
                processed_data[feature] = mapped_val
            else:
                try:
                    processed_data[feature] = float(value)
                except (ValueError, TypeError):
                    processed_data[feature] = 0.0

        df = pd.DataFrame([processed_data], columns=self.feature_names)
        
        # Calculate SHAP values
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer(df)
        
        # Create plot
        plt.figure()
        
        # Select the explanation for the first sample and the positive class (index 1)
        # The shape of shap_values[0] is (n_features, n_classes), we need (n_features,)
        shap_explanation = shap_values[0, :, 1]
        
        fig = plt.figure(figsize=(10, 6), tight_layout=True)
        shap.plots.waterfall(shap_explanation, show=False, max_display=10)
        
        # unique filename
        filename = f"shap_{uuid.uuid4()}.png"
        filepath = os.path.join('static', 'shap_plots', filename)
        
        plt.savefig(filepath, bbox_inches='tight', dpi=150)
        plt.close(fig)
        
        # Create explanation text
        # Get top 3 features
        feature_names = self.feature_names
        values = shap_explanation.values
        data = shap_explanation.data
        
        # Feature labels for better readability
        FEATURE_LABELS = {
            'age': 'Age', 'bp': 'Blood Pressure', 'sg': 'Specific Gravity', 'al': 'Albumin', 'su': 'Sugar',
            'rbc': 'Red Blood Cells', 'pc': 'Pus Cell', 'pcc': 'Pus Cell Clumps', 'ba': 'Bacteria',
            'bgr': 'Blood Glucose Random', 'bu': 'Blood Urea', 'sc': 'Serum Creatinine', 'sod': 'Sodium',
            'pot': 'Potassium', 'hemo': 'Hemoglobin', 'pcv': 'Packed Cell Volume', 'wc': 'White Blood Cell Count',
            'rc': 'Red Blood Cell Count', 'htn': 'Hypertension', 'dm': 'Diabetes Mellitus',
            'cad': 'Coronary Artery Disease', 'appet': 'Appetite', 'pe': 'Pedal Edema', 'ane': 'Anemia'
        }

        # Sort by absolute impact
        indices = np.argsort(np.abs(values))[::-1]
        top_indices = indices[:3]
        
        explanation_items = []
        
        # Calculate max impact for relative scaling of words
        max_impact = np.max(np.abs(values)) if len(values) > 0 else 1.0
        
        for i in top_indices:
            feat_code = feature_names[i]
            feat_name = FEATURE_LABELS.get(feat_code, feat_code)
            shap_val = values[i]
            feat_val = data[i]
            
            # Determine impact strength
            abs_shap = abs(shap_val)
            if abs_shap > 0.5 * max_impact:
                strength = "significantly"
            elif abs_shap > 0.2 * max_impact:
                strength = "moderately"
            else:
                strength = "slightly"
            
            impact_direction = "increased" if shap_val > 0 else "decreased"
            
            # Formatting the feature value nicely
            if isinstance(feat_val, float):
                val_str = f"{feat_val:.2f}"
            else:
                val_str = str(feat_val).title() # Capitalize strings like 'yes'/'no'
            
            # Construct a more natural sentence
            item_text = f"<b>{feat_name}</b> ({val_str}): This factor <b>{strength} {impact_direction}</b> the probability of Chronic Kidney Disease."
            explanation_items.append(item_text)

        explanation_text = "<p>Based on the analysis, the following factors had the most influence on the result:</p><ul>"
        for item in explanation_items:
            explanation_text += f"<li style='margin-bottom: 10px;'>{item}</li>"
        explanation_text += "</ul>"
        
        return filename, explanation_text

if __name__ == '__main__':
    # Test
    predictor = CKDPredictor()
    # Dummy data based on typical values
    sample_data = {
        'age': 48, 'bp': 80, 'sg': 1.020, 'al': 1, 'su': 0, 
        'rbc': 'normal', 'pc': 'normal', 'pcc': 'notpresent', 'ba': 'notpresent',
        'bgr': 121, 'bu': 36, 'sc': 1.2, 'sod': 137, 'pot': 4.3, 'hemo': 15.4,
        'pcv': 44, 'wc': 7800, 'rc': 5.2, 'htn': 'yes', 'dm': 'yes', 
        'cad': 'no', 'appet': 'good', 'pe': 'no', 'ane': 'no'
    }
    pred, prob = predictor.predict(sample_data)
    print(f"Prediction: {pred}, Probability: {prob}")
