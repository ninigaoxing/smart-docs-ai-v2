# 从 DSH 凭据文件读取 DEEPSEEK_API_KEY 并导出到当前 PowerShell 会话。
#
# 用法（必须点源，变量才会保留在当前会话）：
#   Set-ExecutionPolicy -Scope Process Bypass
#   . .\scripts\run_dev.ps1
#
# 密钥只写进当前进程的环境变量，不落盘、不回显。

$ErrorActionPreference = 'Stop'
$cred = Join-Path $env:USERPROFILE '.dsh\.credentials.yaml'
if (-not (Test-Path $cred)) {
    throw "未找到凭据文件：$cred"
}
$match = Select-String -Path $cred -Pattern '^\s*DEEPSEEK_API_KEY\s*:\s*(.+)$' |
    Select-Object -First 1
if (-not $match) {
    throw "凭据文件里没有 DEEPSEEK_API_KEY"
}
$value = $match.Matches[0].Groups[1].Value.Trim().Trim('"').Trim("'")
if (-not $value) {
    throw "DEEPSEEK_API_KEY 为空"
}
$env:DEEPSEEK_API_KEY = $value
Write-Host "已导出 DEEPSEEK_API_KEY（长度 $($value.Length)）"
