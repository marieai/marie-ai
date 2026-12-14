package io_tunnel

import (
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/marieai/marie-ai/packages/marie-plugin-daemon/internal/core/plugin_manager"
)

func TestBoxDuplex(t *testing.T) {
	const org = "00000000-0000-0000-0000-000000000001"
	const ref = "ext.marie.test"
	root := t.TempDir()
	script := `import json,sys
print(json.dumps(dict(session_id="",event="heartbeat",data=None)),flush=True)
for line in sys.stdin:
    sid=json.loads(line)["session_id"]
    for event, data in [("stream", {"sid":sid}),("end",{})]:
        print(json.dumps(dict(session_id=sid,event="session",data=dict(type=event,data=data))),flush=True)
`
	archive := scriptZip(t, ref, script)
	_, digest, err := plugin_manager.Inspect(archive)
	if err != nil {
		t.Fatal(err)
	}
	// Test the actual duplex transports independently of Box kernel support.
	box := filepath.Join(root, "test-box")
	if err := os.WriteFile(box, []byte(`#!/usr/bin/python3
import os,sys,tomllib
assert sys.argv[1:3]==["run","--config"]
with open(sys.argv[3],"rb") as f: command=tomllib.load(f)["agent"]["command"]
with open("launches","a") as f: f.write("1")
os.execv(command[0], command)
`), 0700); err != nil {
		t.Fatal(err)
	}
	launch := AttemptLaunch{Actions: map[string]bool{"extract": true}, Package: "marie/test", Digest: digest, Policy: "box", Box: box, Python: "/usr/bin/python3", Root: root, Workspace: root, Template: "[agent]\ncommand = {{command}}\n"}
	pool := NewAttemptPool(plugin_manager.NewManager(root), org, map[string]AttemptLaunch{ref: launch}, io.Discard)
	defer pool.Shutdown()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if _, err := pool.Install(ctx, "foreign", archive); err == nil {
		t.Fatal("foreign install")
	}
	if _, err := pool.Install(ctx, org, archive); err != nil {
		t.Fatal(err)
	}
	if _, err := pool.Invoke(ctx, org, ref, digest, map[string]any{"action": "undeclared"}, time.Second); err == nil {
		t.Fatal("undeclared action")
	}
	if _, err := pool.Invoke(ctx, "foreign", ref, digest, map[string]any{"action": "extract"}, time.Second); err == nil {
		t.Fatal("foreign action")
	}
	sessions := map[string]bool{}
	for n := 0; n < 2; n++ {
		frames, err := pool.Invoke(ctx, org, ref, digest, map[string]any{"action": "extract"}, time.Second)
		if err != nil {
			t.Fatal(err)
		}
		got := collectFrames(t, frames, 2*time.Second)
		if len(got) != 2 || got[0].Type != FrameStream || got[1].Type != FrameEnd {
			t.Fatal(got)
		}
		var data struct{ Sid string }
		if err := json.Unmarshal(got[0].Data, &data); err != nil || data.Sid == "" {
			t.Fatal("missing session")
		}
		sessions[data.Sid] = true
	}
	count, err := os.ReadFile(filepath.Join(root, "launches"))
	if err != nil || string(count) != "1" || len(sessions) != 2 {
		t.Fatalf("launch count or sessions: %s %d", count, len(sessions))
	}
	if err := pool.Remove("foreign", ref); err == nil {
		t.Fatal("foreign removal")
	}
	if err := pool.Remove(org, ref); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(box, box+".absent"); err != nil {
		t.Fatal(err)
	}
	if _, err := pool.Install(ctx, org, archive); err == nil {
		t.Fatal("Box failure fell back to direct")
	}
}
