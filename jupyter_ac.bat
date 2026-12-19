@echo off
title Stil Analiz - Jupyter Defteri
cd /d "%USERPROFILE%\stil-analiz-goruntu-isleme"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" stilanaliz
echo Jupyter aciliyor... Bu pencereyi KAPATMA. Bitince kapatabilirsin.
jupyter notebook goruntu_isleme_adimlari.ipynb
pause
