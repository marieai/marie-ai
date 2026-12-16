// Package pluginpaths maps validated daemon tenant keys to persistent storage.
package pluginpaths

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

const NilUUID = "00000000-0000-0000-0000-000000000000"
const OrganizationSuffix = "__" + NilUUID

var uuid = regexp.MustCompile("^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$")

func IsOrganization(id string) bool {
	return id != NilUUID && uuid.MatchString(id)
}

// TenantDir keeps existing tenant directories in place. Their install records
// and virtual environments contain absolute paths.
func TenantDir(root, tenant, kind string) string {
	legacy := filepath.Join(root, kind, tenant)
	org, ok := strings.CutSuffix(tenant, OrganizationSuffix)
	if !ok || !IsOrganization(org) {
		return legacy
	}
	if _, err := os.Stat(legacy); !os.IsNotExist(err) {
		return legacy
	}
	if kind == "plugin-runtime" {
		kind = "runtime"
	}
	previous := filepath.Join(root, "organizations", org, "plugins", kind)
	if _, err := os.Stat(previous); !os.IsNotExist(err) {
		return previous
	}
	return filepath.Join(root, "organizations", org, NilUUID, "plugins", kind)
}
