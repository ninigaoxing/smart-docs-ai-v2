@echo off
rem 启动 Qdrant（Windows 原生包）。Windows 默认禁止运行未签名的 .ps1，
rem 所以这里用 .cmd 直接设置环境变量并运行 qdrant.exe。
rem 用法：在项目根目录双击或在终端执行  scripts\start_qdrant.cmd
setlocal
set "ROOT=%~dp0.."
set "QDRANT__STORAGE__STORAGE_PATH=%ROOT%\workspace_files\data\qdrant"
set "QDRANT__SERVICE__HTTP_PORT=6333"
set "QDRANT__SERVICE__GRPC_PORT=6334"

if not exist "%QDRANT__STORAGE__STORAGE_PATH%" mkdir "%QDRANT__STORAGE__STORAGE_PATH%"
if not exist "%ROOT%\workspace_files\tools\qdrant\qdrant.exe" (
  echo 未找到 Qdrant：%ROOT%\workspace_files\tools\qdrant\qdrant.exe
  echo 请先把 qdrant-x86_64-pc-windows-msvc.zip 解压到 workspace_files\tools\qdrant
  exit /b 1
)

echo 数据目录：%QDRANT__STORAGE__STORAGE_PATH%
echo HTTP：http://127.0.0.1:6333   控制台：http://127.0.0.1:6333/dashboard
rem 工作目录固定在数据目录，避免 .qdrant-initialized 等落在仓库根目录。
cd /d "%QDRANT__STORAGE__STORAGE_PATH%"
"%ROOT%\workspace_files\tools\qdrant\qdrant.exe"
