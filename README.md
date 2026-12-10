CKD Prediction System

A web app that predicts Chronic Kidney Disease (CKD) from 24 clinical parameters using a Random Forest model, and explains every prediction with SHAP so the user can see which factors pushed the result up or down.

Educational project. Not a medical device and not for clinical use.

Features

--> Form with 24 clinical inputs (blood pressure, serum creatinine, hemoglobin, albumin, etc.)

--> One-click sample data buttons (CKD sample and normal sample)

--> Prediction with probability

--> SHAP waterfall plot and a plain-English summary of the top 3 factors behind each result


Screenshots

<img width="1080" height="327" alt="Not ckd" src="https://github.com/user-attachments/assets/eb1b6640-f0a8-4231-ba66-16913fccc0e7" />
<img width="1254" height="1254" alt="shap" src="https://github.com/user-attachments/assets/2d2166d0-9012-4fc1-a94f-66456f3c5a5c" />
<img width="1244" height="1265" alt="shap ckd" src="https://github.com/user-attachments/assets/a7625201-4220-4dc1-a7e6-576b732ec0cc" />


Tech stack

Python, Flask, scikit-learn, pandas, NumPy, SHAP, Matplotlib, HTML/CSS

Model
Random Forest classifier (100 trees), 80/20 train/test split


Missing values filled with mean (numeric) or mode (categorical); yes/no and normal/abnormal values encoded as 0/1


Dataset: 400 patient records, 24 features, 250 CKD and 150 not-CKD


Results: 100% accuracy on the 80-row held-out test set; 99.0% (+/- 0.9%) accuracy with 5-fold cross-validation. The dataset is small and from a single source, so real-world performance is likely lower.


Project structure


├── app.py              # Flask app (routes, form fields, sample data)


├── inference.py        # loads the model, predicts, builds SHAP plot and explanation


├── train.py            # trains the model and saves models/model.pkl


├── ckd.csv             # dataset


├── models/model.pkl    # trained model


├── templates/          # index.html (form), result.html (prediction page)


├── static/shap_plots/  # SHAP images are saved here at run time


├── test_shap.py        # SHAP test


├── requirements.txt


└── run_app.bat         # one-click start on Windows


How to run (Windows)
Install Python 3.10 or newer.


Download or clone this repository and open the folder in Command Prompt.


Run:
pip install -r requirements.txt

python app.py

(or just double-click run_app.bat)

Open http://127.0.0.1:5001 in your browser.

To retrain the model: python train.py

Related

A separate risk review of this model (data quality, robustness, explainability, control gaps and a risk register): CKD Model Risk Review

Limitations
Small, single-source dataset; not validated on outside data
The app does not yet reject incomplete or out-of-range inputs (documented in the risk review)
For learning and demonstration only
