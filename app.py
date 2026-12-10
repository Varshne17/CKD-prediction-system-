from flask import Flask, render_template, request
import numpy as np
from inference import CKDPredictor

app = Flask(__name__)
predictor = CKDPredictor()

# Define feature configuration for the form
# We can use this to generate the form dynamically or just for reference
FEATURES = [
    {'name': 'age', 'label': 'Age', 'type': 'number', 'step': '1'},
    {'name': 'bp', 'label': 'Blood Pressure', 'type': 'number', 'step': '1'},
    {'name': 'sg', 'label': 'Specific Gravity', 'type': 'number', 'step': '0.001'},
    {'name': 'al', 'label': 'Albumin', 'type': 'number', 'step': '1'},
    {'name': 'su', 'label': 'Sugar', 'type': 'number', 'step': '1'},
    {'name': 'rbc', 'label': 'Red Blood Cells', 'type': 'select', 'options': ['normal', 'abnormal']},
    {'name': 'pc', 'label': 'Pus Cell', 'type': 'select', 'options': ['normal', 'abnormal']},
    {'name': 'pcc', 'label': 'Pus Cell Clumps', 'type': 'select', 'options': ['present', 'notpresent']},
    {'name': 'ba', 'label': 'Bacteria', 'type': 'select', 'options': ['present', 'notpresent']},
    {'name': 'bgr', 'label': 'Blood Glucose Random', 'type': 'number', 'step': '1'},
    {'name': 'bu', 'label': 'Blood Urea', 'type': 'number', 'step': '1'},
    {'name': 'sc', 'label': 'Serum Creatinine', 'type': 'number', 'step': '0.1'},
    {'name': 'sod', 'label': 'Sodium', 'type': 'number', 'step': '0.1'},
    {'name': 'pot', 'label': 'Potassium', 'type': 'number', 'step': '0.1'},
    {'name': 'hemo', 'label': 'Hemoglobin', 'type': 'number', 'step': '0.1'},
    {'name': 'pcv', 'label': 'Packed Cell Volume', 'type': 'number', 'step': '1'},
    {'name': 'wc', 'label': 'White Blood Cell Count', 'type': 'number', 'step': '1'},
    {'name': 'rc', 'label': 'Red Blood Cell Count', 'type': 'number', 'step': '0.1'},
    {'name': 'htn', 'label': 'Hypertension', 'type': 'select', 'options': ['yes', 'no']},
    {'name': 'dm', 'label': 'Diabetes Mellitus', 'type': 'select', 'options': ['yes', 'no']},
    {'name': 'cad', 'label': 'Coronary Artery Disease', 'type': 'select', 'options': ['yes', 'no']},
    {'name': 'appet', 'label': 'Appetite', 'type': 'select', 'options': ['good', 'poor']},
    {'name': 'pe', 'label': 'Pedal Edema', 'type': 'select', 'options': ['yes', 'no']},
    {'name': 'ane', 'label': 'Anemia', 'type': 'select', 'options': ['yes', 'no']},
]

# Sample data for the buttons
SAMPLE_DATA_CKD = {
    'age': 48, 'bp': 80, 'sg': 1.020, 'al': 1, 'su': 0, 
    'rbc': 'normal', 'pc': 'normal', 'pcc': 'notpresent', 'ba': 'notpresent',
    'bgr': 121, 'bu': 36, 'sc': 1.2, 'sod': 137, 'pot': 4.3, 'hemo': 15.4,
    'pcv': 44, 'wc': 7800, 'rc': 5.2, 'htn': 'yes', 'dm': 'yes', 
    'cad': 'no', 'appet': 'good', 'pe': 'no', 'ane': 'no'
}

SAMPLE_DATA_NORMAL = {
    'age': 30, 'bp': 70, 'sg': 1.025, 'al': 0, 'su': 0, 
    'rbc': 'normal', 'pc': 'normal', 'pcc': 'notpresent', 'ba': 'notpresent',
    'bgr': 90, 'bu': 20, 'sc': 0.8, 'sod': 140, 'pot': 4.0, 'hemo': 15.0,
    'pcv': 45, 'wc': 8000, 'rc': 5.5, 'htn': 'no', 'dm': 'no', 
    'cad': 'no', 'appet': 'good', 'pe': 'no', 'ane': 'no'
}

@app.route('/')
def index():
    return render_template('index.html', features=FEATURES, sample_data_ckd=SAMPLE_DATA_CKD, sample_data_normal=SAMPLE_DATA_NORMAL)

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Extract data from form
        input_data = request.form.to_dict()
        
        try:
            prediction, probability = predictor.predict(input_data)
            
            result_text = "Chronic Kidney Disease Detected" if prediction == 1 else "No Chronic Kidney Disease Detected"
            result_prob = f"{probability*100:.2f}%" if prediction == 1 else f"{(1-probability)*100:.2f}%"
            
            result_color = "danger" if prediction == 1 else "success"
            
            shap_plot, shap_text = predictor.generate_shap_plot(input_data)
            
            return render_template('result.html', 
                                 prediction=result_text, 
                                 probability=result_prob,
                                 color=result_color,
                                 input_data=input_data,
                                 shap_plot=shap_plot,
                                 shap_text=shap_text)
        except Exception as e:
            return render_template('result.html', 
                                 prediction="Error", 
                                 probability=str(e),
                                 color="warning",
                                 input_data={})

if __name__ == '__main__':
    app.run(debug=True, port=5001)
