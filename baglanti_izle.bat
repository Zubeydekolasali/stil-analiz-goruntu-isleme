@echo off
title Stil Analiz - Cihaz baglantisi
REM Her 5 saniyede bir bagli TUM cihazlari (emulator, tablet, telefon) bilgisayardaki sunucuya baglar.
REM Iki cihaz birden bagliyken "adb reverse" cihaz adi verilmeden calismaz; bu yuzden her cihaza -s ile ayri ayri uygulanir.
REM Cihaz yoksa sessizce bekler, takildiginda baglanti kendiliginden kurulur.
set ADB="%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe"
:dongu
for /f "skip=1 tokens=1,2" %%a in ('%ADB% devices') do (
    if "%%b"=="device" %ADB% -s %%a reverse tcp:8000 tcp:8000 >nul 2>&1
)
timeout /t 5 /nobreak >nul
goto dongu
