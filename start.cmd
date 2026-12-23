@echo off
setlocal

if not exist "%~dp0web\server.py" (
    echo Khong tim thay web\server.py.
    echo Hay giu start.cmd trong thu muc goc cua project.
    pause
    exit /b 1
)

if not exist "%~dp0.venv-web\profile.json" goto missing_environment
set TAXI_PY="%~dp0.venv-web\Scripts\python.exe"
%TAXI_PY% -B -X utf8 -c "import sklearn; assert sklearn.__version__ == '1.8.0', 'Can scikit-learn 1.8.0 cho web/RF.'"
if errorlevel 1 goto missing_environment

:launch
echo Dang mo TaxiScope. Giu cua so nay trong luc xem web.
%TAXI_PY% -B -X utf8 -c "import os,runpy,socket,sys,threading,time,urllib.request,webbrowser; entry=sys.argv[1]; sys.path.insert(0,os.path.dirname(entry)); probe=socket.socket(); probe.bind(('127.0.0.1',0)); port=probe.getsockname()[1]; probe.close(); url='http://127.0.0.1:'+str(port)+'/'; exec('def open_page():\n for _ in range(200):\n  try:\n   response=urllib.request.urlopen(url,timeout=1); response.close(); webbrowser.open(url); return\n  except Exception: time.sleep(0.1)'); threading.Thread(target=open_page,daemon=True).start(); sys.argv=[entry,'--port',str(port)]; runpy.run_path(entry,run_name='__main__')" "%~dp0web\server.py"
goto done

:missing_environment
echo Moi truong web chua san sang. Hay chay setup.cmd truoc.
pause
exit /b 1

:done
if errorlevel 1 pause
endlocal
