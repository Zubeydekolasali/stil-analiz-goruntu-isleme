@echo off
title Stil Analiz - Cihaz baglantisi
set ADB="%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe"
:dongu
for /f "skip=1 tokens=1,2" %%a in ('%ADB% devices') do (
    if "%%b"=="device" %ADB% -s %%a reverse tcp:8000 tcp:8000 >nul 2>&1
)
timeout /t 5 /nobreak >nul
goto dongu
