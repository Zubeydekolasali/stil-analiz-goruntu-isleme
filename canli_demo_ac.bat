@echo off
title Stil Analiz - Canli Kamera
cd /d "%USERPROFILE%\stil-analiz-goruntu-isleme"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" stilanaliz
echo Kamera aciliyor... Tuslar: 1-6 mod, S kaydet, Q cikis
python canli_demo.py
pause
