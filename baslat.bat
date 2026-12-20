@echo off
chcp 65001 >nul
title Stil Analiz Sunucusu
cd /d "%~dp0"

echo ============================================
echo    STIL ANALIZ - Goruntu isleme sunucusu
echo ============================================
echo.

REM 1) Yuz modeli yoksa indir
if not exist "models\face_landmarker.task" (
    echo [1/3] Yuz modeli indiriliyor...
    curl -L -o "models\face_landmarker.task" https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
) else (
    echo [1/3] Yuz modeli hazir.
)

REM 2) Emulator baglantisini arka planda surekli canli tut
echo [2/3] Emulator baglanti bekcisi baslatiliyor (emulatoru istedigin zaman acabilirsin)...
start "Stil Analiz - Emulator baglantisi" /min "%~dp0baglanti_izle.bat"

REM 3) Anaconda ortamini ac ve sunucuyu baslat
echo [3/3] Sunucu baslatiliyor...
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" stilanaliz
echo.
echo Sunucu calisirken bu pencereyi KAPATMA.
echo.
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
pause
