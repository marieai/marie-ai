{{/* Hosted slots are provisioned once. A resume publishes active directly. */}}
{{- define "marie.provisionInfrastructure" -}}
{{- if .Values.global.hosted.enabled -}}
{{- eq .Values.global.lifecycle.phase "infrastructure" -}}
{{- else -}}
{{- eq (include "marie.lifecycleSuspended" .) "false" -}}
{{- end -}}
{{- end -}}

{{- define "marie.podSecurity" -}}
{{- if .Values.global.hosted.enabled -}}
{{- $uid := get (dict "clickhouse" 101 "rabbitmq" 999) .Chart.Name | default 1000 -}}
automountServiceAccountToken: false
securityContext:
  runAsNonRoot: true
  runAsUser: {{ $uid }}
  runAsGroup: {{ $uid }}
  fsGroup: {{ $uid }}
  fsGroupChangePolicy: OnRootMismatch
  seccompProfile:
    type: RuntimeDefault
{{- else }}
{{- with .Values.podSecurityContext }}
securityContext:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- end -}}
{{- end -}}

{{- define "marie.containerSecurity" -}}
{{- if .Values.global.hosted.enabled -}}
securityContext:
  allowPrivilegeEscalation: false
  capabilities:
    drop: ["ALL"]
{{- else }}
{{- with .Values.securityContext }}
securityContext:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- end -}}
{{- end -}}

{{/* Hook Pods need the same scheduling and registry settings as their servers. */}}
{{- define "marie.hostedJobPod" -}}
{{- if .Values.global.hosted.enabled }}
{{- include "marie.podSecurity" . }}
{{- with .Values.nodeSelector }}
nodeSelector:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- with .Values.tolerations }}
tolerations:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- with .Values.affinity }}
affinity:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- end }}
{{- end -}}

{{/* A resume brings the dependencies back in the same Helm upgrade. */}}
{{- define "marie.waitForPlatform" -}}
{{- if .root.Values.global.hosted.enabled }}
initContainers:
  - name: wait-for-platform
    image: {{ .image | quote }}
    imagePullPolicy: IfNotPresent
    {{- include "marie.containerSecurity" .root | nindent 4 }}
    command: ["python", "-c"]
    args:
      - |
        import socket, sys, time
        deadline = time.monotonic() + 180
        for service, port in [('postgresql', 5432), ('etcd', 2379), ('rabbitmq', 5672)]:
            while True:
                try:
                    with socket.create_connection((sys.argv[1] + '-' + service, port), timeout=2):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        sys.exit('Timed out waiting for ' + service)
                    time.sleep(2)
      - {{ .root.Release.Name | quote }}
{{- end -}}
{{- end -}}
