@echo off
echo === Neural Compression Directory Compressor ===
set /p dir="Enter directory path to compress: "
echo Starting compression on %dir%...
C:\Python312\python.exe E:\middleout-lattice\scripts\compress_dir.py "%dir%" --model E:\middleout-lattice\ultra_model.pt
echo.
echo Process complete.
pause
