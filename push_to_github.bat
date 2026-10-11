@echo off
setlocal
echo ========================================================
echo   UPLOAD / PUSH REPOSITORI KE GITHUB - LAB BRAIL
echo ========================================================
echo.
set "GIT_EXE=C:\Users\LENOVO\AppData\Local\GitHubDesktop\app-3.5.8\resources\app\git\cmd\git.exe"

set /p REPO_URL="Masukkan URL Repository GitHub Anda (contoh: https://github.com/username/nama-repo.git): "

if "%REPO_URL%"=="" (
    echo [ERROR] URL tidak boleh kosong!
    pause
    exit /b 1
)

echo.
echo [1/3] Menyiapkan remote origin...
"%GIT_EXE%" remote remove origin 2>nul
"%GIT_EXE%" remote add origin %REPO_URL%

echo.
echo [2/3] Memastikan branch main...
"%GIT_EXE%" branch -M main

echo.
echo [3/3] Mengunggah (push) ke GitHub...
"%GIT_EXE%" push -u origin main

echo.
if %ERRORLEVEL% EQU 0 (
    echo ========================================================
    echo [BERHASIL] Seluruh berkas sukses di-push ke GitHub!
    echo Silakan salin link repository Anda dan kumpulkan ke LMS.
    echo ========================================================
) else (
    echo ========================================================
    echo [PERIKSA] Jika gagal karena autentikasi, pastikan Anda
    echo sudah login ke GitHub atau Personal Access Token (PAT) aktif.
    echo ========================================================
)

pause
