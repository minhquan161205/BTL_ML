@echo off
setlocal
where py >nul 2>nul
if errorlevel 1 goto use_python
py -3.14 -B -X utf8 "%~dp0scripts\setup_environments.py" %*
goto done
:use_python
python -B -X utf8 "%~dp0scripts\setup_environments.py" %*
:done
if errorlevel 1 (
    echo.
    echo Chua cai xong. Kiem tra Internet va Python 3.14.
    echo Python 3.13 chi can khi chon --profile linear cho checkpoint goc cu.
    pause
    exit /b 1
)
echo.
echo Da cai xong cac moi truong duoc chon. Co the mo web bang start.cmd.
pause
