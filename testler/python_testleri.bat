@echo off
rem Goruntu isleme testlerinin hepsini calistirir. Sonuc: testler\son_test_sonucu.txt
rem Not: API testleri icin sunucu (baslat.bat) acik olmali.
cd /d "%~dp0.."
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" stilanaliz
set LOG=testler\son_test_sonucu.txt
echo ===== BIRIM ===== > %LOG%
python -X utf8 testler\test_birim.py >> %LOG% 2>nul
echo ===== API ===== >> %LOG%
python -X utf8 testler\api_testleri.py >> %LOG% 2>nul
echo ===== ESIK ===== >> %LOG%
python -X utf8 testler\esik_karsilastirma.py >> %LOG% 2>nul
echo ===== TEKRARLANABILIRLIK ===== >> %LOG%
python -X utf8 testler\tekrarlanabilirlik_testi.py >> %LOG% 2>nul
echo ===== BITTI ===== >> %LOG%
type %LOG%
