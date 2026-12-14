package io_tunnel

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	plugindaemon "github.com/marieai/marie-ai/packages/marie-plugin-daemon"
	"github.com/marieai/marie-ai/packages/marie-plugin-daemon/internal/core/local_runtime"
	"github.com/marieai/marie-ai/packages/marie-plugin-daemon/internal/core/plugin_manager"
)

// AttemptLaunch is resolved exclusively by the signed, guest-only controller.
type AttemptLaunch struct {
	Package, Digest, Policy                          string
	Actions                                          map[string]bool
	Box, Python, Root, Workspace, InputDir, Template string
}

func NewAttemptPool(manager *plugin_manager.Manager, organization string, launches map[string]AttemptLaunch, logs io.Writer) *Pool {
	pool := NewPool(manager, nil, logs)
	pool.organization = organization
	pool.launches = make(map[string]AttemptLaunch, len(launches))
	for ref, launch := range launches {
		launch.Actions = maps.Clone(launch.Actions)
		pool.launches[ref] = launch
	}
	return pool
}

func (p *Pool) permitted(organization, ref string) bool {
	if p.launches == nil {
		return true
	}
	_, ok := p.launches[ref]
	return ok && organization != "" && organization == p.organization
}

var moduleName = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$`)

// Never use EnsureEnvironment, uv, pip, or package build hooks on this path.
// The approved image provides the interpreter and its prebuilt dependencies.
func (l AttemptLaunch) start(ctx context.Context, dir string, manifest map[string]any, logs io.Writer) (*local_runtime.Instance, error) {
	runtime, _ := manifest["runtime"].(map[string]any)
	entry, _ := runtime["entrypoint"].(string)
	if runtime["type"] != "python_source" || runtime["language"] != "python" || !moduleName.MatchString(entry) || !filepath.IsAbs(l.Python) {
		return nil, errors.New("unsupported guest runtime")
	}
	for _, section := range []map[string]any{runtime, manifest} {
		for _, field := range []string{"hooks", "setup", "install", "build", "postinstall", "preinstall"} {
			if _, set := section[field]; set {
				return nil, errors.New("unapproved guest setup")
			}
		}
	}
	if l.Policy != "direct" && l.Policy != "box" {
		return nil, errors.New("unsupported launch policy")
	}
	support, err := plugindaemon.PreparePythonRuntime(dir)
	if err != nil {
		return nil, err
	}
	// Keep the exact same module entry point under both policies. -I ignores
	// ambient Python settings, so only image and installed package code loads.
	const bootstrap = `import os, runpy, sys
directory, support, module = sys.argv[1:]
os.chdir(directory)
sys.path[:0] = [directory, support]
sys.argv = [module]
runpy.run_module(module, run_name="__main__")`
	argv := []string{l.Python, "-IB", "-c", bootstrap, dir, support, entry}
	if l.Policy == "box" {
		if !filepath.IsAbs(l.Box) || strings.Count(l.Template, "{{command}}") != 1 {
			return nil, errors.New("invalid Box profile")
		}
		command, err := json.Marshal(argv)
		if err != nil {
			return nil, err
		}
		profile := strings.NewReplacer(
			"{{command}}", string(command),
			"{{package_dir}}", dir,
			"{{workspace}}", l.Workspace,
			"{{state}}", filepath.Join(l.Root, "state"),
			"{{input_dir}}", l.InputDir,
		).Replace(l.Template)
		if strings.Contains(profile, "{{") {
			return nil, errors.New("unresolved Box profile")
		}
		config := filepath.Join(l.Root, "box.toml")
		if err := os.WriteFile(config, []byte(profile), 0600); err != nil {
			return nil, err
		}
		argv = []string{l.Box, "run", "--config", config}
		dir = l.Workspace
	}
	return local_runtime.StartInstance(ctx, local_runtime.InstanceConfig{WorkingDir: dir, Command: argv, Logs: logs})
}
