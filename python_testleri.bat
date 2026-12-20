@echo off
cd /d "%USERPROFILE%\stil-analiz-goruntu-isleme"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" stilanaliz
echo ===== BIRIM ===== > python_test_log.txt
python -X utf8 test_birim.py >> python_test_log.txt 2>nul
echo ===== API ===== >> python_test_log.txt
python -X utf8 api_testleri.py >> python_test_log.txt 2>nul
echo ===== ESIK ===== >> python_test_log.txt
python -X utf8 esik_karsilastirma.py >> python_test_log.txt 2>nul
echo ===== TEKRARLANABILIRLIK ===== >> python_test_log.txt
python -X utf8 tekrarlanabilirlik_testi.py >> python_test_log.txt 2>nul
echo ===== BITTI ===== >> python_test_log.txt
