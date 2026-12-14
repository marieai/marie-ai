package httpapi

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"time"

	"github.com/marieai/marie-ai/packages/marie-plugin-daemon/internal/core/io_tunnel"
	"github.com/marieai/marie-ai/packages/marie-plugin-daemon/internal/core/plugin_manager"
)

// The attempt controller has no listener or HTTP routes. A fresh process reads
// one signed program from guest init and owns all package instances until exit.
type guestProgram struct {
	Version, OrganizationId, AttemptId, RequestId, WorkerIncarnation   string
	BindingDigest, Audience, ClaimDigest, InputDigest, InputGeneration string
	OutputId, FileType, Action                                         string
	MaxInputBytes, MaxOutputBytes, ExpiresAt                           int64
	Packages                                                           []struct {
		Package, Digest, Policy string
		PolicyDigest            *string `json:"policy_digest"`
		Actions                 []string
	}
}

type signedProgram struct{ Body, Signature []byte }

var (
	canonicalUUID   = regexp.MustCompile(`^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$`)
	digestPattern   = regexp.MustCompile(`^[a-f0-9]{64}$`)
	fileTypePattern = regexp.MustCompile(`^[a-z0-9][a-z0-9_+-]{0,63}$`)
	errGrant        = errors.New("unapproved guest program")
)

func verifyProgram(request signedProgram, key ed25519.PublicKey, organization, attempt, binding string) (guestProgram, error) {
	var g guestProgram
	if len(key) != ed25519.PublicKeySize || !ed25519.Verify(key, request.Body, request.Signature) {
		return g, errGrant
	}
	decoder := json.NewDecoder(bytes.NewReader(request.Body))
	decoder.DisallowUnknownFields()
	if decoder.Decode(&g) != nil || decoder.Decode(&struct{}{}) != io.EOF || g.Version != "plugin_request_v1" ||
		g.OrganizationId != organization || g.AttemptId != attempt || g.BindingDigest != binding ||
		g.OutputId != organization+"/"+attempt+"/"+g.RequestId || g.InputDigest != g.InputGeneration ||
		g.MaxInputBytes <= 0 || g.MaxOutputBytes <= 0 || g.ExpiresAt <= time.Now().UnixMilli() ||
		g.ExpiresAt > time.Now().Add(300*time.Second).UnixMilli() || !fileTypePattern.MatchString(g.FileType) ||
		g.Action != "marie/document-extraction:extract" || len(g.Packages) == 0 {
		return g, errGrant
	}
	for _, id := range []string{organization, attempt, g.RequestId, g.WorkerIncarnation} {
		if !canonicalUUID.MatchString(id) || id == "00000000-0000-0000-0000-000000000000" {
			return g, errGrant
		}
	}
	for _, digest := range []string{binding, g.Audience, g.ClaimDigest, g.InputDigest} {
		if !digestPattern.MatchString(digest) {
			return g, errGrant
		}
	}
	return g, nil
}

type preparedProgram struct {
	archives   map[string][]byte
	launches   map[string]io_tunnel.AttemptLaunch
	primary    string
	validators []string
}

func prepare(g guestProgram, root, catalog, python, box string) (preparedProgram, error) {
	p := preparedProgram{archives: map[string][]byte{}, launches: map[string]io_tunnel.AttemptLaunch{}}
	for i, pkg := range g.Packages {
		if !digestPattern.MatchString(pkg.Digest) {
			return p, errGrant
		}
		path := filepath.Join(catalog, pkg.Digest+".zip")
		if stat, err := os.Lstat(path); err != nil || !stat.Mode().IsRegular() || stat.Size() > maxInstallArchiveBytes {
			return p, errGrant
		}
		archive, err := os.ReadFile(path)
		if err != nil {
			return p, err
		}
		ref, digest, err := plugin_manager.Inspect(archive)
		if err != nil || digest != "sha256:"+pkg.Digest || p.archives[ref] != nil {
			return p, errGrant
		}
		// Box places Unix sockets under this path, so avoid long names.
		launch := io_tunnel.AttemptLaunch{
			Package: pkg.Package, Digest: digest, Policy: pkg.Policy,
			Python: python, Box: box, Root: filepath.Join(root, "pkg"+strconv.Itoa(i)),
			Actions: map[string]bool{},
		}
		for _, action := range pkg.Actions {
			launch.Actions[action] = true
		}
		if err := os.Mkdir(launch.Root, 0700); err != nil {
			return p, err
		}
		if pkg.Package == "marie/document-extraction" {
			if p.primary != "" || !launch.Actions["capabilities"] || !launch.Actions["extract"] {
				return p, errGrant
			}
			p.primary = ref
			launch.Workspace = filepath.Join(root, "output")
			launch.InputDir = filepath.Join(root, "input")
		} else {
			if !launch.Actions["validate"] {
				return p, errGrant
			}
			p.validators = append(p.validators, ref)
			launch.Workspace = filepath.Join(launch.Root, "workspace")
			launch.InputDir = filepath.Join(launch.Root, "input")
			for _, dir := range []string{launch.Workspace, launch.InputDir} {
				if err := os.Mkdir(dir, 0700); err != nil {
					return p, err
				}
			}
		}
		switch pkg.Policy {
		case "box":
			if pkg.PolicyDigest == nil || !digestPattern.MatchString(*pkg.PolicyDigest) {
				return p, errGrant
			}
			policy, err := os.ReadFile(filepath.Join(catalog, *pkg.PolicyDigest+".toml"))
			sum := sha256.Sum256(policy)
			if err != nil || hex.EncodeToString(sum[:]) != *pkg.PolicyDigest {
				return p, errGrant
			}
			launch.Template = string(policy)
		case "direct":
			if pkg.PolicyDigest != nil {
				return p, errGrant
			}
		default:
			return p, errGrant
		}
		p.archives[ref] = archive
		p.launches[ref] = launch
	}
	if p.primary == "" {
		return p, errGrant
	}
	return p, nil
}

// RunAttempt is called only on the dedicated guest-init process path.
func RunAttempt(parent context.Context, args []string, input io.Reader, out io.Writer) error {
	if len(args) != 6 {
		return errGrant
	}
	organization, attempt, binding, catalog, python, box := args[0], args[1], args[2], args[3], args[4], args[5]
	key, err := base64.StdEncoding.DecodeString(os.Getenv("MARIE_SANDBOX_PLUGIN_VERIFY_KEY"))
	if err != nil {
		return errGrant
	}
	var request signedProgram
	if json.NewDecoder(io.LimitReader(input, 128<<10)).Decode(&request) != nil {
		return errGrant
	}
	g, err := verifyProgram(request, key, organization, attempt, binding)
	if err != nil {
		return err
	}
	ctx, cancel := context.WithDeadline(parent, time.UnixMilli(g.ExpiresAt))
	defer cancel()
	root, err := os.Getwd()
	if err != nil {
		return err
	}
	p, err := prepare(g, root, catalog, python, box)
	if err != nil {
		return err
	}
	pool := io_tunnel.NewAttemptPool(plugin_manager.NewManager(root), organization, p.launches, io.Discard)
	defer pool.Shutdown()
	for _, ref := range append([]string{p.primary}, p.validators...) {
		if _, err := pool.Install(ctx, organization, p.archives[ref]); err != nil {
			return err
		}
	}
	invoke := func(ref, action string, params map[string]any) (json.RawMessage, error) {
		params["action"] = action
		frames, err := pool.Invoke(ctx, organization, ref, p.launches[ref].Digest, params, time.Until(time.UnixMilli(g.ExpiresAt)))
		if err != nil {
			return nil, err
		}
		var result json.RawMessage
		ended := false
		for frame := range frames {
			if ended {
				return nil, errGrant
			}
			switch frame.Type {
			case io_tunnel.FrameStream:
				if result != nil || len(frame.Data) > 64<<10 {
					return nil, errGrant
				}
				result = frame.Data
			case io_tunnel.FrameEnd:
				ended = true
			default:
				return nil, errGrant
			}
		}
		if !ended || result == nil || ctx.Err() != nil {
			return nil, errGrant
		}
		return result, nil
	}
	capabilities, err := invoke(p.primary, "capabilities", map[string]any{})
	if err != nil {
		return err
	}
	var snapshot struct {
		Ready         bool
		SchemaVersion string `json:"schema_version"`
	}
	if json.Unmarshal(capabilities, &snapshot) != nil || !snapshot.Ready || snapshot.SchemaVersion != "1.0" {
		return errGrant
	}
	result, err := invoke(p.primary, "extract", map[string]any{
		"path":       filepath.Join(root, "input", "document."+g.FileType),
		"format":     g.FileType,
		"intent":     "semantic",
		"output_dir": filepath.Join(root, "output"),
	})
	if err != nil {
		return err
	}
	var disposition struct {
		Outcome  string
		Artifact struct{ SHA256 string }
	}
	if json.Unmarshal(result, &disposition) != nil || (disposition.Outcome != "success" && disposition.Outcome != "not_extractable") {
		return errGrant
	}
	if disposition.Outcome == "success" && !digestPattern.MatchString(disposition.Artifact.SHA256) {
		return errGrant
	}
	for _, ref := range p.validators {
		// A validator sees only a typed disposition and the output digest.
		item, err := json.Marshal(map[string]string{"outcome": disposition.Outcome, "sha256": disposition.Artifact.SHA256})
		if err != nil {
			return err
		}
		validation, err := invoke(ref, "validate", map[string]any{"input": []map[string]string{{"json": string(item)}}})
		if err != nil {
			return err
		}
		var reply struct {
			Valid bool
			JSON  string
		}
		if json.Unmarshal(validation, &reply) != nil {
			return errGrant
		}
		if reply.JSON != "" {
			var wasm struct{ Valid bool }
			if json.Unmarshal([]byte(reply.JSON), &wasm) != nil || !wasm.Valid {
				return errGrant
			}
		} else if !reply.Valid {
			return errGrant
		}
	}
	response, err := json.Marshal(map[string]json.RawMessage{"result": result, "capabilities": capabilities})
	if err != nil || len(response) > 64<<10 || ctx.Err() != nil {
		return errGrant
	}
	_, err = out.Write(response)
	return err
}
