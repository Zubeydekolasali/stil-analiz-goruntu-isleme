@echo off
chcp 65001 >nul
title Stil Analiz - Kurulum
set "PROJE=%~dp0"
set "BASLANGIC=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"

copy /Y "%PROJE%otomatik_baslat.bat" "%BASLANGIC%\Stil Analiz Sunucusu.bat" >nul
copy /Y "%PROJE%otomatik_baslat.bat" "%USERPROFILE%\Desktop\Stil Analiz Sunucusu.bat" >nul

echo.
echo  Kurulum tamamlandi!
echo.
echo  - Bilgisayar her acildiginda sunucu kendiliginden baslayacak.
echo  - Masaustunde "Stil Analiz Sunucusu" kisayolu olusturuldu.
echo  - Emulatoru ne zaman acarsan ac, baglanti birkac saniyede kurulur.
echo.
echo  Otomatik baslatmayi kapatmak icin su klasordeki dosyayi sil:
echo  %BASLANGIC%
echo.
echo  Simdi sunucu da baslatiliyor...
call "%PROJE%otomatik_baslat.bat"
pause
