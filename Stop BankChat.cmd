@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -Command "$server = Join-Path (Get-Location) '.bankchat\llama-server.exe'; Get-Process -Name llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $server } | Stop-Process"
