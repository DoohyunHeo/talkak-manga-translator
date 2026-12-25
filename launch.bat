@echo off
chcp 65001 >nul
title TALKAK
if not exist "%~dp0launch.ps1" goto unpack
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch.ps1"
if not "%errorlevel%"=="0" pause
exit /b

:unpack
echo.
echo 압축을 먼저 풀어 주세요. (Please extract the ZIP file first.)
echo ZIP 파일을 마우스 오른쪽 버튼으로 눌러 '압축 풀기'를 고른 뒤, 풀린 폴더의 launch.bat을 실행하세요.
echo.
pause
exit /b 1
