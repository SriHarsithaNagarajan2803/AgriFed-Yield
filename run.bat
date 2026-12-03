@echo off
title AgriFed-Yield Dashboard
color 0A
cls
echo =========================================================================
echo    AGRIFED-YIELD: FULL-STACK FEDERATED CROP YIELD PLATFORM (SQLite)
echo =========================================================================
echo.
echo Select an option to run:
echo.
echo [1] Start Web Dashboard (Local + Same Wi-Fi Access)
echo [2] Start Web Dashboard + Live PUBLIC HTTPS Link (Share with Anyone)
echo [3] Train Federated Learning Pipeline (10 FL Rounds with Metrics)
echo [4] Run Interactive CLI Crop Yield Prediction Tool
echo [5] Exit
echo.
set /p opt="Enter choice [1, 2, 3, 4, or 5]: "

if "%opt%"=="1" (
    echo.
    echo [*] Starting Web Dashboard server...
    start "AgriFed Server" python app.py
    timeout /t 3 /nobreak >nul
    start http://127.0.0.1:5000
    echo [OK] Dashboard is running at http://127.0.0.1:5000
    echo Note: Local IP (e.g. 172.20.88.219:5000) ONLY works on the same Wi-Fi.
    pause
) else if "%opt%"=="2" (
    echo.
    echo [*] Starting Web Dashboard server + Public HTTPS Tunnel...
    start "AgriFed Server" python app.py
    timeout /t 3 /nobreak >nul
    start http://127.0.0.1:5000
    echo.
    echo =========================================================================
    echo  Wait for the "https://....lhr.life" link below and share THAT link!
    echo  Anyone anywhere on the internet can open it while this window stays open.
    echo =========================================================================
    echo.
    ssh -o StrictHostKeyChecking=no -R 80:localhost:5000 nokey@localhost.run
    pause
) else if "%opt%"=="3" (
    echo.
    echo [*] Running Federated Collaborative Training Pipeline...
    python train_federated.py
    pause
) else if "%opt%"=="4" (
    echo.
    echo [*] Launching Interactive CLI Prediction Engine...
    python predict.py
    pause
) else (
    echo Exiting...
)
