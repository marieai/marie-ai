package io_tunnel

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"testing"
	"time"

	"github.com/marieai/marie-ai/packages/marie-plugin-daemon/internal/core/io_tunnel/backwards_invocation"
	"github.com/marieai/marie-ai/packages/marie-plugin-daemon/internal/core/plugin_manager"
)

// Exercise one daemon pool using two independent Python processes. The caller
// supplies the already-authorized namespace, as it does after HTTP verification.
func TestOnePoolServesMultiplePackages(t *testing.T) {
	requireUV(t)
	const org = "5f84aa14-9ba8-4863-a2d4-e6788f29c9e2"
	root := t.TempDir()
	pool := NewPool(plugin_manager.NewManager(root), backwards_invocation.NewStorage(root), io.Discard)
	t.Cleanup(pool.Shutdown)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	var installed []plugin_manager.Install
	for _, ref := range []string{"ext.test.extract", "ext.test.validate"} {
		script := fmt.Sprintf(`import json, sys
print(json.dumps({"session_id": "", "event": "heartbeat", "data": None}), flush=True)
for line in sys.stdin:
    sid = json.loads(line)["session_id"]
    for event, value in [("stream", {"package": %q}), ("end", {})]:
        print(json.dumps({"session_id": sid, "event": "session",
                          "data": {"type": event, "data": value}}), flush=True)
`, ref)
		pkg, err := pool.Install(ctx, org, scriptZip(t, ref, script))
		if err != nil {
			t.Fatal(err)
		}
		installed = append(installed, pkg)
	}
	if count := pool.ReadyCount(); count != 2 {
		t.Fatalf("expected two ready plugins, got %d", count)
	}
	for _, pkg := range []plugin_manager.Install{installed[0], installed[1], installed[0]} {
		frames, err := pool.Invoke(ctx, org, pkg.PackageRef, pkg.Digest, map[string]any{}, 5*time.Second)
		if err != nil {
			t.Fatal(err)
		}
		got := collectFrames(t, frames, 6*time.Second)
		if len(got) != 2 || got[0].Type != FrameStream || got[1].Type != FrameEnd {
			t.Fatalf("unexpected frames: %+v", got)
		}
		var result struct{ Package string }
		if err := json.Unmarshal(got[0].Data, &result); err != nil || result.Package != pkg.PackageRef {
			t.Fatalf("wanted %s, received %s", pkg.PackageRef, got[0].Data)
		}
	}
	if _, err := pool.Invoke(ctx, org, installed[0].PackageRef, installed[1].Digest, nil, time.Second); !errors.Is(err, ErrDigestMismatch) {
		t.Fatalf("wrong digest accepted or incorrect error: %v", err)
	}
	if _, err := pool.Invoke(ctx, "another-org", installed[0].PackageRef, installed[0].Digest, nil, time.Second); !errors.Is(err, ErrNotRunning) {
		t.Fatalf("wrong namespace accepted or incorrect error: %v", err)
	}
}
