# Azure Machine Learning setup: workspace, versioned data, compute, environment.
# Run after setup_azure.ps1 (it reuses that storage account and container registry).
# Then train in the cloud:  az ml job create -f azureml/train-job.yml --stream

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$RG = "rg-incident-mlops"; $LOCATION = "swedencentral"; $WS = "mlw-incident-mlops"
$STORAGE = "stincidentmlops774x"; $ACR = "acrincidentmlops774x"

az extension add -n ml --upgrade -y --only-show-errors

# 1. Workspace, reusing the existing storage account and registry (no duplicates).
#    Azure adds a Key Vault, Application Insights and Log Analytics (near zero cost when idle).
$stId  = az storage account show -n $STORAGE -g $RG --query id -o tsv
$acrId = az acr show -n $ACR -g $RG --query id -o tsv
az ml workspace create -n $WS -g $RG -l $LOCATION --storage-account $stId --container-registry $acrId `
  --display-name "Incident resolution-time MLOps" -o none
az config set defaults.workspace=$WS --only-show-errors

# 2. Data versioning: Blob versioning keeps every overwritten copy of the file,
#    and the Azure ML data asset gives each dataset an explicit version number.
az storage account blob-service-properties update --account-name $STORAGE -g $RG --enable-versioning true -o none
$KEY = az storage account keys list -n $STORAGE -g $RG --query "[0].value" -o tsv
az ml datastore create -f azureml/datastore.yml --set credentials.account_key=$KEY -g $RG -w $WS -o none
az ml data create -f azureml/data.yml -g $RG -w $WS -o none

# 3. Compute that scales to zero, and the pinned training environment.
az ml compute create -f azureml/compute.yml -g $RG -w $WS -o none
az ml environment create -f azureml/environment.yml -g $RG -w $WS -o none

# 4. The cluster's managed identity may pull the training image from ACR (no admin password).
$clusterId = az ml compute show -n cpu-cluster -g $RG -w $WS --query identity.principal_id -o tsv
az role assignment create --assignee-object-id $clusterId --assignee-principal-type ServicePrincipal `
  --role AcrPull --scope $acrId -o none

Write-Host "Azure ML ready. Train with: az ml job create -f azureml/train-job.yml --stream"
