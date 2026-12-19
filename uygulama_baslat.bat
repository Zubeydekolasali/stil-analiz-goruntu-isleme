@echo off
chcp 65001 >nul
title Stil Analiz - Masaustu Uygulamasi
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" stilanaliz

REM Streamlit kurulu degilse bir kere kur
python -c "import streamlit" 2>nul || (
    echo Streamlit kuruluyor, bu sadece ilk seferde olur...
    pip install streamlit
)

REM Birkac saniye sonra tarayicida uygulamayi ac
start "" cmd /c "timeout /t 5 /nobreak >nul & start http://localhost:8501"

echo Stil Analiz uygulamasi baslatiliyor... Bu pencereyi KAPATMA.
streamlit run stil_analiz_app.py
pause
