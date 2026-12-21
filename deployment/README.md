# Azure security rollout

## Preview without changing access

From the repository root in PowerShell 7, sign in to the intended Azure subscription and run

```powershell
./deployment/Prepare-Azure.ps1 -WhatIf
```

This reads the existing Container App and registry. The plan uses a dedicated login application, a separate GitHub deployment identity and a dedicated vault. Keep the existing production revision and credentials available during staging.

## Provision only after approval

1. Protect the GitHub environment named `production`. Limit deployments to protected `main`, require independent review and prevent self-approval. Protect workflow changes and the Gitleaks exception file. The OIDC trust uses this environment's subject, so enforce the restriction before provisioning.
2. Review the resource names, subscription, role assignments and costs. Run `./deployment/Prepare-Azure.ps1 -Provision -Confirm` once. It registers the Key Vault and Managed Identity providers, creates an RBAC vault with purge protection, sets up federated GitHub access and registers single-tenant Entra sign-in with assignment required. It does not modify the running application. If a step fails, inspect partial resources before retrying.
3. Copy the five environment variables shown in the main README from the output to the protected GitHub environment. The deployment client ID is separate from the login client ID. Assign only approved users or groups to the login enterprise application. Confirm one administrator can sign in before enforcing it.
4. Use the Azure portal to store the current Groq credential as `groq-key` and a new Entra application secret as `entra-login` in the vault. Avoid putting values in shell arguments, source files or workflow output. Use versionless secret URIs. Give only designated secret operators write access.

## Stage and validate before cutover

Use an isolated staging app and registry tags from scanned builds. Add the staging callback to the login registration. The callback path is `/.auth/login/aad/callback`. For each app, enable its system-assigned identity, grant it `AcrPull` on the registry and `Key Vault Secrets User` on the two secret resources, and configure the registry connection to use that identity.

* Configure Container Apps secret references for both vault entries using the system identity. Reference `groq-key` through `GROQ_API_KEY`. Configure Microsoft authentication with the login client ID, the tenant issuer, the `entra-login` secret reference and the registered callback. Require HTTPS and authentication on all paths, redirect anonymous users to Microsoft, and set `REQUIRE_AZURE_AUTH=1`. The app trusts only the platform-injected principal header. Never expose a bypass port.
* The first revision needs a second container named `upload-scanner` built from `deployment/scanner`. Keep the main application container name unchanged. Budget 1 CPU and 2 GiB for the application plus 2 CPUs and 4 GiB for scanning, subject to environment limits and measured load. Leave port 3310 private. Allow signature updates and monitor freshness. Only CI disables updates. Refresh the pinned scanner base digest and rerun tests and scans routinely. Readiness should wait for clamd to respond to `clamdscan --ping=1`. The API rejects uploads during scanner outages.
* Verify anonymous access redirects, an unassigned account is denied, an assigned account can upload a CSV, a document and generate a chart, and session reset clears the user key. Test scanner unavailability in staging. Confirm Landlock and seccomp support on the actual host. Do not relax isolation on unsupported platforms.
* Record the last working revision, application settings and identity configuration. With approval, replicate the validated settings on the live app. The workflow updates existing containers only. Check the new revision before retiring old credentials. Roll back to the last verified revision on regression and review application-level authentication and vault settings separately, since revision rollback alone does not restore them.

## Scan policy

The two historical credential findings were confirmed revoked or rotated by the owner. The other two were test fixtures. Only those exact commit, file, line and rule fingerprints are excluded. History remains intact. A new occurrence will be scanned. Run both directory and history scans after a history rewrite and review any changed fingerprints individually.
