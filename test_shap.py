import unittest
import os
import sys
from app import app
from inference import CKDPredictor

class TestSHAP(unittest.TestCase):
    def setUp(self):
        self.app = app.test_client()
        self.predictor = CKDPredictor()
        self.sample_data = {
            'age': 48, 'bp': 80, 'sg': 1.020, 'al': 1, 'su': 0, 
            'rbc': 'normal', 'pc': 'normal', 'pcc': 'notpresent', 'ba': 'notpresent',
            'bgr': 121, 'bu': 36, 'sc': 1.2, 'sod': 137, 'pot': 4.3, 'hemo': 15.4,
            'pcv': 44, 'wc': 7800, 'rc': 5.2, 'htn': 'yes', 'dm': 'yes', 
            'cad': 'no', 'appet': 'good', 'pe': 'no', 'ane': 'no'
        }

    def test_shap_generation(self):
        print("Testing SHAP generation...")
        filename = self.predictor.generate_shap_plot(self.sample_data)
        print(f"Generated SHAP plot: {filename}")
        
        filepath = os.path.join('static', 'shap_plots', filename)
        self.assertTrue(os.path.exists(filepath), "SHAP plot file was not created")
        
        # Clean up
        if os.path.exists(filepath):
            os.remove(filepath)
            print("Cleaned up SHAP plot file")

if __name__ == '__main__':
    unittest.main()
