# One command for the whole release loop: train on Azure ML, gate, register, canary, promote.
#
#   .\infra\pipeline.ps1 -Version 4                      # retrain catboost_tuned, release as v4 (canary only)
#   .\infra\pipeline.ps1 -Version 4 -Promote             # ...and promote to 100% if the canary is healthy
#   .\infra\pipeline.ps1 -Version 4 -Model ridge         # a weaker model: the gate blocks it, nothing ships
#
# Control flow (each step runs only if the one before succeeded):
#   1. submit azureml/train-job.yml and wait      -> job Failed (gate exit 2 or error) = stop, champion stays
#   2. download the gated model into models/champion (previous champion kept in models/previous)
#   3. register it in the Azure ML model registry, tagged with the job and gate result
#   4. infra/deploy.ps1 -Stage canary             -> smoke test fails = stop, live traffic unchanged
#   5. infra/deploy.ps1 -Stage promote            (only with -Promote)
# Cost: about 5 minutes of cpu-cluster time (F4s_v2, scales back to 0) plus one ACR build.
param(
    [Parameter(Mandatory)][int]$Version,
    [string]$Model = "catboost_tuned",
    [switch]$Promote
)
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$REGISTERED = "incident-resolution-time"
$PY = if (Test-Path "$PSScriptRoot\..\.venv\Scripts\python.exe") { "$PSScriptRoot\..\.venv\Scripts\python.exe" } else { "python" }
function Step($n, $msg) { Write-Host "`n=== [$n] $msg ===" -ForegroundColor Cyan }

# ---- 1. train + gate on Azure ML -------------------------------------------------------
Step 1 "Submitting Azure ML training job (model=$Model)"
$job = az ml job create -f azureml/train-job.yml --set inputs.model=$Model display_name="pipeline-v$Version-$Model" --query name -o tsv
if ($LASTEXITCODE -ne 0 -or -not $job) { throw "Job submission failed." }
Write-Host "Job: $job   (watch it in Azure ML studio > Jobs)"
# Poll rather than `az ml job stream`, which can crash on log decoding before the job ends.
do {
    Start-Sleep -Seconds 30
    $status = az ml job show -n $job --query status -o tsv
    Write-Host "  $(Get-Date -Format HH:mm:ss)  $status"
} while ($status -notin @("Completed", "Failed", "Canceled", "NotResponding"))
if ($status -ne "Completed") {
    $logs = Join-Path $env:TEMP "pipeline-logs-$job"
    $ErrorActionPreference = "Continue"        # az writes progress to stderr; PowerShell 5.1 would treat it as fatal
    az ml job download -n $job --all --download-path $logs -o none 2>&1 | Out-Null
    $ErrorActionPreference = "Stop"
    $log = Get-ChildItem $logs -Recurse -Filter "std_log*.txt" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($log -and (Select-String -Path $log.FullName -Pattern "GATE FAILED" -Quiet)) {
        Write-Host "STOP: the quality gate blocked this model:" -ForegroundColor Red
        Select-String -Path $log.FullName -Pattern "GATE FAILED" -Context 0, 5 | ForEach-Object { $_.Line; $_.Context.PostContext }
    } else {
        Write-Host "STOP: the training job $status (not a gate decision). See the job in Azure ML studio." -ForegroundColor Red
    }
    Write-Host "Nothing was registered or deployed; the champion stays live."
    exit 2
}

# ---- 2. fetch the gated model -----------------------------------------------------------
Step 2 "Downloading the gated model"
$tmp = Join-Path $env:TEMP "pipeline-$job"
az ml job download -n $job --output-name model_dir --download-path $tmp -o none
if ($LASTEXITCODE -ne 0) { throw "Download failed." }
$joblib = Get-ChildItem $tmp -Recurse -Filter model.joblib | Select-Object -First 1
if (-not $joblib) { throw "Job completed but wrote no model.joblib; not deploying." }
if (Test-Path models/champion) {
    Remove-Item models/previous -Recurse -Force -ErrorAction SilentlyContinue
    Copy-Item models/champion models/previous -Recurse
}
New-Item -ItemType Directory -Force models/champion | Out-Null
Copy-Item (Join-Path $joblib.DirectoryName "model.joblib"), (Join-Path $joblib.DirectoryName "metrics.json") models/champion -Force
Write-Host "New champion metrics:"; Get-Content models/champion/metrics.json | Select-String '"(r2_log|recall_slow|f1_slow)"'

# ---- 3. register ------------------------------------------------------------------------
Step 3 "Registering in the Azure ML model registry"
$regVersion = az ml model create --name $REGISTERED --type mlflow_model `
    --path "azureml://jobs/$job/outputs/artifacts/paths/model/" `
    --tags gate=passed job=$job release="v$Version" --query version -o tsv
if ($LASTEXITCODE -ne 0) { throw "Registration failed." }
Write-Host "Registered $REGISTERED version $regVersion"
# Stamp the registry version into the model's metadata, so the API reports e.g. "catboost_tuned v2".
& $PY -c "import json,sys; p='models/champion/metrics.json'; m=json.load(open(p)); m['registered_version']=int(sys.argv[1]); json.dump(m, open(p,'w'), indent=2)" $regVersion

# ---- 4-5. canary, then promote ----------------------------------------------------------
Step 4 "Canary release v$Version (build image, 0% + smoke test, then 20%)"
& "$PSScriptRoot\deploy.ps1" -Version $Version -Stage canary
if ($Promote) {
    Step 5 "Promoting v$Version to 100%"
    & "$PSScriptRoot\deploy.ps1" -Version $Version -Stage promote
} else {
    Write-Host "`nCanary is live at 20%. Promote:  .\infra\deploy.ps1 -Version $Version -Stage promote"
    Write-Host "Roll back:        .\infra\deploy.ps1 -Version $($Version - 1) -Stage rollback"
}
