@echo off
title Stil Analiz - Emulator baglantisi
REM Her 5 saniyede bir emulatoru bilgisayardaki sunucuya baglar.
REM Emulator kapaliysa sessizce bekler, acildiginda baglanti kendiliginden kurulur.
:dongu
"%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe" reverse tcp:8000 tcp:8000 >nul 2>&1
timeout /t 5 /nobreak >nul
goto dongu
