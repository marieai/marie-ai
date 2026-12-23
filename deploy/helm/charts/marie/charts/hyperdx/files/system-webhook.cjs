// HyperDX 2.49.0 runs the alert worker in its own Node process. Extend its
// in-memory notification targets only. No rule edits or extra delivery client.
if (process.argv[2] === 'check-alerts') {
  const { createHmac } = require('node:crypto');
  const url = process.env.MARIE_ALERT_CALLBACK_URL;
  if (!url || !URL.canParse(url)) throw new Error('Missing M3 Forge system webhook URL');

  // Load the worker first to preserve the cycle between checkAlerts and template.
  require('/app/packages/api/build/tasks/checkAlerts/index.js');
  const template = require('/app/packages/api/build/tasks/checkAlerts/template.js');
  const { getAlertChannels } = require('/app/packages/api/build/models/alert.js');
  const render = template.renderAlertTemplate;
  if (typeof render !== 'function' || typeof getAlertChannels !== 'function') {
    throw new Error('Unsupported HyperDX notification API for M3 Forge');
  }

  // HyperDX shares the same team map across evaluations within one check cycle.
  const registrations = new WeakMap();
  function systemId(webhooks) {
    if (registrations.has(webhooks)) return registrations.get(webhooks);
    let selected;
    for (const [id, hook] of webhooks) {
      // The trusted URL comes from deployment configuration. A webhook name
      // alone must never enable forwarding all alerts to a user-selected URL.
      if (hook.service !== 'generic' || hook.url !== url || hook.queryParams?.size) continue;
      const token = hook.headers?.get('x-marie-alert-token');
      if (!token) continue;
      const fingerprint = createHmac('sha256', token).update(url).digest('hex').slice(0, 24);
      if (hook.name !== 'M3 Forge system ' + fingerprint) continue;
      if (!selected || hook.updatedAt > selected.updatedAt) selected = { id, updatedAt: hook.updatedAt };
    }
    registrations.set(webhooks, selected?.id);
    return selected?.id;
  }

  template.renderAlertTemplate = function renderWithSystemWebhook(args) {
    const id = systemId(args.teamWebhooksById);
    if (!id) return render(args);
    const { alert } = args.view;
    const token = args.teamWebhooksById.get(id).headers.get('x-marie-alert-token');
    // Prior Studio versions attached an organization webhook to the same endpoint.
    // Replace only that authenticated duplicate, without editing the stored rule.
    const original = getAlertChannels(alert);
    const channels = original.filter(channel => {
      if (channel.type !== 'webhook') return true;
      const hook = args.teamWebhooksById.get(channel.webhookId);
      return !(hook?.name === 'M3 Forge' && hook.service === 'generic' && hook.url === url &&
        hook.headers?.get('x-marie-alert-token') === token);
    });
    if (!channels.some(channel => channel.type === 'webhook' && channel.webhookId === id)) {
      channels.push({ type: 'webhook', webhookId: id });
    }
    return render({ ...args, view: { ...args.view, alert: { ...alert, channels } } });
  };
}
