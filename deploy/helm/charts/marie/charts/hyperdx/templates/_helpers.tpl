{{- define "hyperdx.name" -}}
{{- default "hyperdx" .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "hyperdx.fullname" -}}
{{- $name := default "hyperdx" .Values.nameOverride }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "hyperdx.labels" -}}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{ include "hyperdx.selectorLabels" . }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
app.kubernetes.io/component: hyperdx
{{- end }}

{{- define "hyperdx.selectorLabels" -}}
app.kubernetes.io/name: {{ include "hyperdx.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{- define "hyperdx.image" -}}
{{- $registry := .Values.global.imageRegistry | default "" -}}
{{- $repository := .Values.image.repository | default "docker.hyperdx.io/hyperdx/hyperdx" -}}
{{- $tag := .Values.image.tag | default "latest" -}}
{{- if .Values.image.digest -}}
{{- if $registry -}}
{{- printf "%s/%s@%s" $registry $repository .Values.image.digest -}}
{{- else -}}
{{- printf "%s@%s" $repository .Values.image.digest -}}
{{- end -}}
{{- else -}}
{{- if $registry }}
{{- printf "%s/%s:%s" $registry $repository $tag -}}
{{- else }}
{{- printf "%s:%s" $repository $tag -}}
{{- end }}
{{- end }}
{{- end }}

{{/*
ClickHouse connection HyperDX creates for the first team (DEFAULT_CONNECTIONS).
*/}}
{{- define "hyperdx.defaultConnections" -}}
{{- $host := .Values.clickhouse.host | default (printf "%s-clickhouse" .Release.Name) -}}
{{- list (dict "name" "Default" "host" (printf "http://%s:%v" $host .Values.clickhouse.httpPort) "username" .Values.clickhouse.username "password" (ternary "$(CLICKHOUSE_PASSWORD)" .Values.clickhouse.password .Values.global.hosted.enabled)) | toJson -}}
{{- end }}

{{/*
Log, trace and metric sources over the "telemetry" tables (DEFAULT_SOURCES). Sources refer
to the connection and to each other by name; HyperDX resolves the names to ids.
*/}}
{{- define "hyperdx.defaultSources" -}}
{{- $sources := .Files.Get "files/default-sources.json" | mustFromJson -}}
{{- range $sources -}}
{{- $_ := set .from "databaseName" $.Values.clickhouse.database -}}
{{- end -}}
{{- $sources | toJson -}}
{{- end }}
