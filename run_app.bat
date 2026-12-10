@echo off
echo ==========================================
echo      Starting CKD Prediction App
echo ==========================================
echo.

echo Checking requirements...
pip install -r requirements.txt

echo.
echo Requirements installed. Starting the application...
echo.
echo Please open your browser to: http://127.0.0.1:5001
echo.

python app.py

pause
