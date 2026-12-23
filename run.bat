@echo off
cd /d "%~dp0"
if not exist venv5 python -m venv venv5
call venv5\Scripts\activate.bat

rem install packages only the first time
if not exist venv5\.packages_ready (
    echo installing packages, only this once...
    pip install -r requirements.txt || goto :fail
    rem chatterbox pins an older torch, so install it without its dependencies
    pip install --no-deps chatterbox-tts==0.1.7 || goto :fail
    echo ok> venv5\.packages_ready
)

rem download models only the first time
if not exist .models_ready (
    echo downloading models, only this once...
    python setup_once.py || goto :fail
)

python app.py
goto :eof

:fail
echo setup failed, see the error above. run run.bat again after fixing it.
pause
