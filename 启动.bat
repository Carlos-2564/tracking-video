@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

echo ============================================
echo   视线追踪视频分析工具
echo ============================================
echo.

set HTTP_PROXY=
set HTTPS_PROXY=
set ALL_PROXY=
set http_proxy=
set https_proxy=
set all_proxy=
set SOCKS_PROXY=
set socks_proxy=
set NO_PROXY=127.0.0.1,localhost,::1
set no_proxy=127.0.0.1,localhost,::1

set "PY="
if exist "D:\conda_envs\myEnvironment\python.exe" set "PY=D:\conda_envs\myEnvironment\python.exe"
if not defined PY if exist "%~dp0venv\Scripts\python.exe" set "PY=%~dp0venv\Scripts\python.exe"
if not defined PY (
  echo [错误] 需要 Python 3.10–3.12。推荐: D:\conda_envs\myEnvironment\python.exe
  pause
  exit /b 1
)

echo 使用 Python: %PY%
"%PY%" -c "import sys; print(sys.version)"
echo.

if not exist "venv\Scripts\python.exe" (
  echo [1/3] 创建虚拟环境...
  "%PY%" -m venv venv
  if errorlevel 1 (
    echo [错误] 创建 venv 失败。
    pause
    exit /b 1
  )
) else (
  echo [1/3] 虚拟环境已存在
)

call "venv\Scripts\activate.bat"
echo [2/3] 检查依赖...
python -c "import mediapipe, cv2" 2>nul
if errorlevel 1 (
  echo 安装依赖（首次较慢，需联网）...
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt --trusted-host pypi.org --trusted-host files.pythonhosted.org
  if errorlevel 1 (
    echo [错误] 依赖安装失败。
    pause
    exit /b 1
  )
) else (
  echo 核心依赖已就绪
)

if not exist "models\face_landmarker.task" (
  echo [额外] 下载 Face Landmarker 模型...
  if not exist models mkdir models
  powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task' -OutFile 'models\face_landmarker.task'"
)

echo.
echo 选择界面:
echo   1 = Gradio 网页界面 ^(默认，浏览器打开^)
echo   2 = Tkinter 桌面界面 ^(更稳定，不需要浏览器^)
echo.
set /p CHOICE=请输入 1 或 2后回车 [默认1]: 
if "%CHOICE%"=="" set CHOICE=1
if "%CHOICE%"=="2" goto tk
echo [3/3] 启动 Gradio http://127.0.0.1:7860
python app.py
if errorlevel 1 (
  echo Gradio 启动异常，自动改用 Tkinter 界面...
  python app_tk.py
)
goto end
:tk
echo [3/3] 启动 Tkinter 桌面界面
python app_tk.py
:end
echo.
pause
