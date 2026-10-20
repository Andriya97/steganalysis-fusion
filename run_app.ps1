$ErrorActionPreference = 'Stop'

$projectRoot = $PSScriptRoot
Set-Location $projectRoot
$env:PYTHONPATH = "$(Join-Path $projectRoot 'src');$(Join-Path $projectRoot '.runtime')"

Write-Host 'Starting Steganalysis Fusion...'
Write-Host 'When Streamlit is ready, open the Local URL printed below.'
Write-Host 'Keep this PowerShell window open while using the app. Press Ctrl+C to stop it.'

python -m streamlit run (Join-Path $projectRoot 'app\streamlit_app.py')
