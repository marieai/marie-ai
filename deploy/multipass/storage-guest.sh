#!/usr/bin/env bash
# Runs in the disposable guest. Only format a newly created regular file.
set -euo pipefail
umask 077
action=$1 owner=$2 cluster=$3 id=$4
[[ $id =~ ^probe-[a-f0-9]{12}$ && $owner == "$(< /etc/m3forge-pilot-id)" ]]
[[ $cluster == "$(k3s kubectl get namespace kube-system -o jsonpath='{.metadata.uid}')" ]]
base=/var/lib/rancher/m3-$id
disk=$base/volume.raw
root=$base/xfs
unit=$(systemd-escape --path --suffix=mount "$root")
system=/etc/systemd/system
dropins=$system/k3s.service.d
# Keep private originals so cleanup can refuse replacement files.
remove_boot_dependency() {
  [[ -f $base/mount-unit ]] || return 0
  for pair in "k3s-dropin:$dropins/$id.conf" "mount-unit:$system/$unit"; do
    dest=${pair#*:}
    if [[ -e $dest || -L $dest ]]; then
      [[ -f $dest && ! -L $dest ]]
      [[ "$base/${pair%%:*}" -ef $dest ]]
      rm -- "$dest"
    fi
  done
  systemctl daemon-reload
  [[ $(systemctl show k3s -p RequiresMountsFor --value) != *"$root"* ]]
  if [[ -f $base/made-dropins ]]; then
    rmdir --ignore-fail-on-non-empty "$dropins"
    rm -- "$base/made-dropins"
  fi
  rm -f -- "$base/k3s-dropin" "$base/mount-unit"
}
case $action in
  prepare)
    [[ $(df -B1 --output=avail /var/lib/rancher | tail -1) -gt 17179869184 ]]
    mkdir -m 0700 "$base"
    printf '%s\n' "$owner/$cluster/$id" > "$base/owner"
    mkdir "$root"
    fallocate -l 7GiB "$disk"
    [[ -f $disk && ! -L $disk ]]
    mkfs.xfs -K -q "$disk"
    mount -t xfs -o loop,prjquota,nodev,nosuid "$disk" "$root"
    findmnt -M "$root" -t xfs -O prjquota >/dev/null
    project=100
    while read -r name bytes; do
      [[ $name =~ ^[a-z0-9-]+$ && ( $bytes == 536870912 || $bytes == 1073741824 ) ]]
      path=$root/$name
      mkdir "$path"
      xfs_quota -x -c "project -s -p $path $project" "$root" >/dev/null
      xfs_quota -x -c "limit -p bhard=$((bytes / 1048576))m ihard=65536 $project" "$root"
      chown 1000:1000 "$path"
      project=$((project + 1))
    done
    [[ $project == 108 ]]
    xfs_quota -x -c 'report -p -n -h' "$root"
    ;;
  arm|verify|report)
    [[ -d $base && ! -L $base && $(<"$base/owner") == "$owner/$cluster/$id" ]]
    device=$(findmnt -n -o SOURCE -M "$root" -t xfs -O prjquota)
    [[ $(losetup -n -O BACK-FILE "$device") == "$disk" ]]
    if [[ $action == report ]]; then
      # Numeric project IDs follow the sorted claim list, starting at 100.
      xfs_quota -x -c 'report -p -n -b' -c 'report -p -n -i' "$root"
      exit 0
    fi
    if [[ $action == arm ]]; then
      [[ ! -e $system/$unit && ! -e $dropins/$id.conf ]]
      cat > "$base/mount-unit" <<EOF
[Mount]
What=$disk
Where=$root
Type=xfs
Options=loop,prjquota,nodev,nosuid
EOF
      cat > "$base/k3s-dropin" <<EOF
[Unit]
RequiresMountsFor=$root

[Service]
ExecStartPre=/usr/bin/findmnt -n -M $root -t xfs -O prjquota
EOF
      if [[ ! -d $dropins ]]; then
        mkdir -m 0755 "$dropins"
        touch "$base/made-dropins"
      fi
      chmod 0644 "$base/mount-unit" "$base/k3s-dropin"
      ln -T "$base/mount-unit" "$system/$unit"
      ln -T "$base/k3s-dropin" "$dropins/$id.conf"
      systemctl daemon-reload
    fi
    systemctl is-active --quiet "$unit"
    # systemctl quotes and double escapes paths in Requires/After. Check
    # the reverse dependencies by literal service name instead.
    [[ " $(systemctl show "$unit" -p RequiredBy --value) " == *" k3s.service "* ]]
    [[ " $(systemctl show "$unit" -p Before --value) " == *" k3s.service "* ]]
    [[ $(systemctl show k3s -p ExecStartPre --value) == *"findmnt -n -M $root -t xfs -O prjquota"* ]]
    if [[ $action == verify ]]; then
      mounted=$(systemctl show "$unit" -p ActiveEnterTimestampMonotonic --value)
      started=$(systemctl show k3s -p ExecMainStartTimestampMonotonic --value)
      (( mounted > 0 && mounted < started ))
      echo "XFS quotas ready at $mounted us before K3s at $started us since boot"
    fi
    ;;
  remount|remove)
    if [[ $action == remove && ! -e $base ]]; then exit 0; fi
    [[ -d $base && ! -L $base && -f $base/owner && $(<"$base/owner") == "$owner/$cluster/$id" ]]
    if [[ $action == remove ]]; then remove_boot_dependency; fi
    if mountpoint -q "$root"; then
      device=$(findmnt -n -o SOURCE -M "$root" -t xfs)
      [[ $(losetup -n -O BACK-FILE "$device") == "$disk" ]]
      umount "$root"
    fi
    if [[ -e $disk ]]; then
      for _ in {1..20}; do
        attached=$(losetup -j "$disk")
        [[ -z $attached ]] && break
        sleep 1
      done
      [[ -z $attached ]] || { echo "Still attached: $disk" >&2; exit 1; }
      if [[ $action == remount ]]; then
        mount -t xfs -o loop,prjquota,nodev,nosuid "$disk" "$root"
        findmnt -M "$root" -t xfs -O prjquota >/dev/null
        exit 0
      fi
      rm -- "$disk"
    fi
    [[ $action == remove ]]
    if [[ -d $root ]]; then rmdir "$root"; fi
    rm -- "$base/owner"
    rmdir "$base"
    ;;
  *) exit 2 ;;
esac
