# Configure gateway authentication

Marie gateway startup requires at least one enabled API key. Missing keys, malformed keys and keys published in the API examples or older service profiles cause startup to fail with a redacted `auth_boot_*` error. Authentication is loaded before HTTP/gRPC listener setup.

The packaged gateway, extraction, G5, mock and legacy Flow profiles read two distinct credentials. Set `MARIE_GATEWAY_API_KEY` for the service identity and `MARIE_GATEWAY_USER_API_KEY` for the user or testing identity. The single-key `marie-dev-job.yml` profile uses only the user key. The Helm mock-sandbox executor uses only the service key. The standalone KB code service uses its existing `MARIE_API_KEY` variable. Custom profiles can continue to define their own named keys, scopes and allowed fabrics.

For a local launch, generate the keys once in the shell that launches the service and its clients:

```bash
export MARIE_GATEWAY_API_KEY="$(python -c "import secrets; print('mas_' + secrets.token_urlsafe(40))")"
export MARIE_GATEWAY_USER_API_KEY="$(python -c "import secrets; print('mau_' + secrets.token_urlsafe(40))")"
```

For a deployment, provision persistent values through your secret manager. The gateway, extraction and all-in-one Compose files pass both variables to their respective containers. When using a mounted copy of an older profile, replace its published key values with the corresponding environment references and retain its names and policies.

For Helm, provision a dedicated Secret in the release namespace with entries named `MARIE_GATEWAY_API_KEY` and `MARIE_GATEWAY_USER_API_KEY`. Set `global.gatewayAuth.existingSecret` to its name so the gateway and executor pods receive the values. Keep credential values out of Helm values and ConfigMaps.

Custom gateway files put `auth` under `with`. Flow files started with `marie server` put it at the top level. For example, a single-key gateway can use:

```yaml
with:
  auth:
    keys:
      - name: gateway
        api_key: ${{ ENV.MARIE_GATEWAY_API_KEY }}
        enabled: true
```

Restart the service after changing its configuration. Give each client the credential with its intended permissions.

Studio manages event subscriptions directly in PostgreSQL and needs no gateway scope for this page. Reserve `event-management` for trusted services that call the gateway management API on behalf of organization administrators. Such services forward the authenticated user's UUID in `X-Marie-Actor-ID` and the selected organization UUID in `X-Marie-Organization-ID`. The gateway checks active owner or administrator membership for each delegated request. [Event bus setup](event-bus.md#enable-the-shared-deployment)

For a regular job containing a scheduled HITL gate, configure the organization UUID in `organization_id` on its gateway API key. The gateway stamps the job with that scope at admission. Jobs admitted through a verified CloudEvents registration inherit its scope. [HITL deployment](docs/guides/hitl.md)

### Cancel an agent run from Studio

Give the Runtime Fabric service connection the `job:cancel` scope and use a server-to-server credential (`mas_`). Bind it to the organization that owns the jobs. A single-organization deployment can use its designated default organization. Studio checks the signed-in user's `job:cancel` permission and access to the run and runtime. It forwards the authenticated user ID and the entered reason to that runtime's gateway.

```yaml
- name: studio-agent-runs
  api_key: ${{ ENV.MARIE_GATEWAY_API_KEY }}
  organization_id: <organization UUID>
  scopes: [job:cancel]
```

Add the scope to the existing key entry if the connection also handles other commands. Studio sends `command=agent_run` and `action=cancel` to the invoke endpoint. The gateway validates the bearer credential and matches its bound organization against the request before addressing a single scheduler job. The gateway stores the requester and reason in `marie_runtime.agent_run_cancellation`. The usual job cancellation and workflow failure rules apply.
