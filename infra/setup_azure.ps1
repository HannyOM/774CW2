# One-off Azure setup for the incident MLOps project (Step 0).
# Region: swedencentral (one of the five regions the Azure for Students policy allows).
# Safe to re-run: Azure "create" commands leave an existing resource as it is.
# Teardown at the end: az group delete -n rg-incident-mlops --yes --no-wait

$ErrorActionPreference = "Stop"
$RG       = "rg-incident-mlops"
$LOCATION = "swedencentral"
$SUFFIX   = "774x"                      # global names must be unique across Azure
$STORAGE  = "stincidentmlops$SUFFIX"    # 3-24 lowercase letters/digits
$ACR      = "acrincidentmlops$SUFFIX"
$ACA_ENV  = "cae-incident-api"

# 1. CLI defaults, so later commands don't need -g / -l
az config set defaults.group=$RG defaults.location=$LOCATION --only-show-errors
az extension add -n containerapp --upgrade -y --only-show-errors

# 2. Resource group: everything lives here, so teardown is one command
az group create -n $RG -l $LOCATION -o none

# 3. Blob Storage for the dataset (private, cheapest redundancy)
az storage account create -n $STORAGE -g $RG -l $LOCATION --sku Standard_LRS `
  --kind StorageV2 --min-tls-version TLS1_2 --allow-blob-public-access false -o none
$KEY = az storage account keys list -n $STORAGE -g $RG --query "[0].value" -o tsv
az storage container create -n data --account-name $STORAGE --account-key $KEY -o none
az storage blob upload --account-name $STORAGE --account-key $KEY -c data `
  -f data/raw/prepared_dataset.csv -n raw/prepared_dataset.csv --overwrite -o none

# 4. Container Registry, Basic tier (about $0.17/day). Images are built in the cloud with `az acr build`.
az acr create -n $ACR -g $RG -l $LOCATION --sku Basic -o none

# 5. Container Apps environment (Consumption profile: no charge while apps are scaled to zero).
#    WorkloadProfiles mode, not the newer "Express" default: Express allows only one active
#    revision, and we need two model versions side by side with a traffic split.
#    This also creates a Log Analytics workspace for logs.
az containerapp env create -n $ACA_ENV -g $RG -l $LOCATION --environment-mode WorkloadProfiles -o none

Write-Host "Done. Resources in ${RG}:"
az resource list -g $RG --query "[].{name:name, type:type}" -o table
