# Configure gateway authentication

Marie gateway startup requires at least one enabled API key. Missing keys, malformed keys and the published example keys in `APIKeyManager` documentation cause startup to fail with a redacted `auth_boot_*` error. Authentication is loaded before HTTP/gRPC listener setup.

Provide the existing authentication block in your gateway configuration:

```yaml
auth:
  keys:
    - name: gateway
      api_key: ${{ ENV.MARIE_GATEWAY_API_KEY }}
      enabled: true
```

Generate a key once and provision it through your deployment's existing secret delivery:

```bash
python -c "import secrets; print('mas_' + secrets.token_urlsafe(40))"
```

Keep the generated value out of source control and logs. Use the same provisioned credential in authorized clients. Restart the gateway after correcting its configuration.

Local development also requires a generated key. This first step adds no authentication bypass, automatic key generation at startup or credential rotation. Existing scopes and fabric restrictions still apply; startup validation does not replace request authorization.

For event subscription management, assign the `event-management` scope to Studio's existing Runtime Fabric service connection. It lets the gateway accept the signed-in user's identity from that service. Organization owners and administrators enroll applications and register destinations for their tenants in Studio. [Event bus setup](event-bus.md#enable-the-shared-deployment)

For a regular job containing a scheduled HITL gate, configure `organization_id` and `tenant_id` on its gateway API key. Both are UUIDs. Add `workspace_id` for a workspace-scoped key. The gateway stamps the job with that scope at admission. Jobs admitted through a verified CloudEvents registration inherit its scope. [HITL deployment](docs/guides/hitl.md)
