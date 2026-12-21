# Run with PowerShell 7. Defaults to a read-only plan. The separate cutover
# instructions cover sign-in, app identity and secret references.
[CmdletBinding(SupportsShouldProcess)]
param(
    [switch]$Provision,
    [string]$ResourceGroup = 'rg-dataanalyst-prod',
    [string]$AppName = 'data-analyst-agent',
    [string]$Registry = 'acrdataagent',
    [string]$VaultName
)
$ErrorActionPreference = 'Stop'
function Invoke-AzureJson {
    $output = & az @args --only-show-errors --output json
    if ($LASTEXITCODE -ne 0) { throw "Azure CLI failed during $($args[0]) $($args[1])" }
    if ($output) { ($output -join "`n") | ConvertFrom-Json }
}
$account = Invoke-AzureJson account show --query '{subscription:id,tenant:tenantId}'
$app = Invoke-AzureJson containerapp show -g $ResourceGroup -n $AppName --query '{id:id,location:location,host:properties.configuration.ingress.fqdn,containers:properties.template.containers[].name}'
$acr = Invoke-AzureJson acr show -g $ResourceGroup -n $Registry --query id
if (!$VaultName) { $VaultName = "kv-dataagent-$($account.subscription.Substring(0,8))" }
$subject = 'repo:Om-Suman/Data_Analyst_Agent:environment:production'
$callback = "https://$($app.host)/.auth/login/aad/callback"
$deployName = "$AppName-github"
$plan = [ordered]@{
    AZURE_SUBSCRIPTION_ID = $account.subscription
    AZURE_TENANT_ID = $account.tenant
    AZURE_APP_CONTAINER = @($app.containers | Where-Object { $_ -ne 'upload-scanner' })[0]
    GROQ_KEY_VAULT_SECRET_URI = "https://$VaultName.vault.azure.net/secrets/groq-key"
    LoginCallback = $callback
    FederationSubject = $subject
}
if (!$app.host -or !$plan.AZURE_APP_CONTAINER) { throw 'Check the app ingress and container names.' }
if (!$Provision -or !$PSCmdlet.ShouldProcess($app.id, 'Create dedicated vault and identities')) {
    return [pscustomobject]$plan
}
foreach ($provider in 'Microsoft.KeyVault','Microsoft.ManagedIdentity') {
    Invoke-AzureJson provider register --namespace $provider --wait | Out-Null
}
$free = Invoke-AzureJson keyvault check-name --name $VaultName --query nameAvailable
if (!$free) { throw 'Choose an unused vault name. Existing vaults are never overwritten.' }
$identity = Invoke-AzureJson identity create -g $ResourceGroup -n $deployName -l $app.location
$vault = Invoke-AzureJson keyvault create -g $ResourceGroup -n $VaultName -l $app.location --enable-rbac-authorization true --enable-purge-protection true
Invoke-AzureJson identity federated-credential create -g $ResourceGroup --identity-name $deployName --name github-production --issuer https://token.actions.githubusercontent.com --subject $subject --audiences api://AzureADTokenExchange | Out-Null
foreach ($grant in @(
    @{ role = 'AcrPush'; scope = $acr },
    @{ role = 'Container Apps Contributor'; scope = $app.id }
)) {
    Invoke-AzureJson role assignment create --assignee-object-id $identity.principalId --assignee-principal-type ServicePrincipal --role $grant.role --scope $grant.scope | Out-Null
}
$login = Invoke-AzureJson ad app create --display-name "$AppName-login" --sign-in-audience AzureADMyOrg --web-redirect-uris $callback
$enterprise = Invoke-AzureJson ad sp create --id $login.appId
Invoke-AzureJson ad sp update --id $enterprise.id --set appRoleAssignmentRequired=true | Out-Null
$plan['AZURE_CLIENT_ID'] = $identity.clientId
$plan['LoginClientId'] = $login.appId
$plan['VaultId'] = $vault.id
[pscustomobject]$plan
