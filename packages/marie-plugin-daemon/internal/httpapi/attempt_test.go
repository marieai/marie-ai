package httpapi

import (
	"crypto/ed25519"
	"crypto/rand"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestSandboxOrganizationOnly(t *testing.T) {
	key, private, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	const org = "00000000-0000-0000-0000-000000000001"
	const attempt = "00000000-0000-0000-0000-000000000002"
	const id = "00000000-0000-0000-0000-000000000003"
	digest := strings.Repeat("a", 64)
	grant := map[string]any{"version": "plugin_request_v1", "organizationId": org, "attemptId": attempt, "requestId": id, "workerIncarnation": id,
		"bindingDigest": digest, "inputGeneration": digest, "inputDigest": digest, "claimDigest": digest, "audience": digest,
		"maxInputBytes": 100, "maxOutputBytes": 100, "expiresAt": time.Now().Add(time.Minute).UnixMilli(), "fileType": "md",
		"outputId": org + "/" + attempt + "/" + id, "action": "marie/document-extraction:extract",
		"packages": []any{map[string]any{"package": "marie/document-extraction", "digest": digest, "policy": "direct", "actions": []string{"capabilities", "extract"}}}}
	verify := func(owner string) error {
		body, err := json.Marshal(grant)
		if err != nil {
			t.Fatal(err)
		}
		_, err = verifyProgram(signedProgram{Body: body, Signature: ed25519.Sign(private, body)}, key, owner, attempt, digest)
		return err
	}
	if err := verify(org); err != nil {
		t.Fatal(err)
	}
	body, err := json.Marshal(grant)
	if err != nil {
		t.Fatal(err)
	}
	program := signedProgram{Body: body, Signature: ed25519.Sign(private, body)}
	otherKey, _, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := verifyProgram(program, otherKey, org, attempt, digest); err == nil {
		t.Fatal("accepted a grant signed by a different key")
	}
	// The JSON still decodes to the same valid grant. Only the signed bytes changed.
	program.Body = append(program.Body, ' ')
	if _, err := verifyProgram(program, key, org, attempt, digest); err == nil {
		t.Fatal("accepted a modified signed body")
	}
	if err := verify(id); err == nil {
		t.Fatal("cross-organization grant accepted")
	}
	for _, name := range []string{"tenantId", "workspaceId"} {
		grant[name] = id
		if err := verify(org); err == nil {
			t.Fatal("accepted " + name)
		}
		delete(grant, name)
	}
	legacy := newRuntimeServer(t)
	req := httptest.NewRequest(http.MethodGet, "/v1/plugins", nil)
	req.Header.Set("X-Marie-Envelope", envelopeHeader(t, runtimeEnvelope(t, map[string]any{"organizationId": org, "workspaceId": ""})))
	resp := httptest.NewRecorder()
	legacy.ServeHTTP(resp, req)
	if resp.Code != http.StatusForbidden {
		t.Fatalf("legacy workspace requirement: %d", resp.Code)
	}
	delete(grant, "organizationId")
	if err := verify(org); err == nil {
		t.Fatal("missing organization accepted")
	}
}
