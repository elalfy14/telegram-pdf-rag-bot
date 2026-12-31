@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv (
  echo بجهز البيئة لأول مرة...
  python -m venv .venv
  call .venv\Scripts\activate
  python -m pip install -r requirements.txt
) else (
  call .venv\Scripts\activate
)
:loop
echo [%date% %time%] البوت بيشتغل...
python bot.py
echo البوت وقف. هيشتغل تاني بعد 5 ثواني (اقفل النافذة عشان توقفه نهائيًا)...
timeout /t 5 >nul
goto loop
