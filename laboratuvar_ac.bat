@echo off
title Stil Analiz - Laboratuvar
cd /d "%USERPROFILE%\stil-analiz-goruntu-isleme"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" stilanaliz
echo Stil Analiz Laboratuvari aciliyor... Bu pencereyi kapatma.
python stil_laboratuvari.py
if errorlevel 1 pause
