# 启动 Qdrant（Windows 原生包），数据目录放在 workspace_files/data/qdrant。
# 用法：在项目根目录执行  .\scripts\start_qdrant.ps1
# 关闭：在运行窗口按 Ctrl+C。

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root 'workspace_files\tools\qdrant\qdrant.exe'
$data = Join-Path $root 'workspace_files\data\qdrant'

if (-not (Test-Path $exe)) {
    throw "未找到 Qdrant：$exe。请先把 qdrant-x86_64-pc-windows-msvc.zip 解压到 workspace_files/tools/qdrant。"
}

New-Item -ItemType Directory -Force -Path $data | Out-Null

# Qdrant 用 QDRANT__ 前缀的环境变量覆盖配置（__ 表示层级）。
$env:QDRANT__STORAGE__STORAGE_PATH = $data
$env:QDRANT__SERVICE__HTTP_PORT = '6333'
$env:QDRANT__SERVICE__GRPC_PORT = '6334'

Write-Host "数据目录：$data"
Write-Host "HTTP：http://127.0.0.1:6333   控制台：http://127.0.0.1:6333/dashboard"
# 把工作目录固定在数据目录，避免 .qdrant-initialized、snapshots 等落在仓库根目录。
Set-Location $data
& $exe
