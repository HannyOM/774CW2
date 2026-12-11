# Release a model version to Azure Container Apps as a canary, then promote it.
#
#   .\infra\deploy.ps1 -Version 3 -Stage canary     # build image, deploy beside live, 20% traffic
#   .\infra\deploy.ps1 -Version 3 -Stage promote    # 100% to this version (previous kept at 0%)
#   .\infra\deploy.ps1 -Version 2 -Stage rollback   # 100% back to an older revision, in seconds
#
# The image is built from models/champion, written by src.train when a model passes the gate.
param(
    [Parameter(Mandatory)][int]$Version,
    [ValidateSet("canary", "promote", "rollback")][string]$Stage = "canary",
    [int]$CanaryPercent = 20
)
$ErrorActionPreference = "Stop"
$PY = if (Test-Path "$PSScriptRoot\..\.venv\Scripts\python.exe") { "$PSScriptRoot\..\.venv\Scripts\python.exe" } else { "python" }   # venv if present
$env:PYTHONIOENCODING = "utf-8"            # az prints build logs with characters Windows can't show
$RG = "rg-incident-mlops"; $APP = "ca-incident-api"; $ACR = "acrincidentmlops774x"
$REV = "$APP--v$Version"
$URL = "https://" + (az containerapp show -n $APP -g $RG --query properties.configuration.ingress.fqdn -o tsv)

function Get-LiveRevision {
    az containerapp ingress traffic show -n $APP -g $RG --query "max_by([?weight > ``0``], &weight).revisionName" -o tsv
}

if ($Stage -eq "canary") {
    $live = Get-LiveRevision
    # 1. Build the image in Azure (no local Docker needed). Tag = registry model version.
    az acr build -r $ACR -t "incident-api:v$Version" . --no-logs -o none
    # 2. Keep live traffic where it is, then add the new revision beside it with 0%.
    az containerapp ingress traffic set -n $APP -g $RG --revision-weight "$live=100" -o none
    az containerapp update -n $APP -g $RG --image "$ACR.azurecr.io/incident-api:v$Version" --revision-suffix "v$Version" -o none
    # 3. Test the new revision on its own URL before any user sees it.
    az containerapp revision label add -n $APP -g $RG --label canary --revision $REV --yes -o none
    $canaryUrl = $URL -replace "^https://$APP\.", "https://$APP---canary."
    & $PY -m src.smoke_test $canaryUrl
    if ($LASTEXITCODE -ne 0) {
        az containerapp revision deactivate -n $APP -g $RG --revision $REV -o none
        throw "Canary failed its smoke test and was deactivated; live traffic is unchanged on $live."
    }
    # 4. Send a small share of real traffic to it.
    az containerapp ingress traffic set -n $APP -g $RG --revision-weight "$live=$(100 - $CanaryPercent)" "$REV=$CanaryPercent" -o table
}
else {
    # promote or rollback: everything to this revision; other revisions stay active at 0%.
    $others = az containerapp ingress traffic show -n $APP -g $RG --query "[?revisionName != '$REV'].revisionName" -o tsv
    $weights = @("$REV=100") + ($others | ForEach-Object { "$_=0" })
    az containerapp ingress traffic set -n $APP -g $RG --revision-weight @weights -o table
    & $PY -m src.smoke_test $URL
}
