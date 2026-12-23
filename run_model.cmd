@echo off
setlocal
py -3.14 -B -X utf8 "%~dp0scripts\run_model.py" %*
exit /b %ERRORLEVEL%
