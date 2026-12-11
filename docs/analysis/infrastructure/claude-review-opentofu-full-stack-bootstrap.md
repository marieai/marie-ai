# Claude review of the full-stack bootstrap proposal

## Review of the live Kubernetes pilot

Claude CLI (`claude-fable-5-2`) reviewed the sanitized Kubernetes field report and schema Job in print mode with tools disabled. It did not inspect the VM or the remaining patches. [Kubernetes evidence and configuration](fresh-vm-kubernetes-bootstrap.md)

| Finding | Disposition |
| --- | --- |
| Distinguish stock onboarding, recovered controller readiness, a mock worker, private images and release qualification. | Recorded the first-run seed failure, the authenticated retries and the active/ready result. Identified the exact executor class and assigned open release gates. |
| A partially committed schema load could pass the initial check. Kubernetes could reuse a completed Job. | Tightened the saved Job to require a clean application catalog, used `kubectl create`, and tested successful execution and populated-database refusal with independent Job names. Recovery uses a verified empty database. |
| Mutable SQL contents and the glob order needed evidence. | Added a manifest digest over the paths and bytes of all 133 SQL inputs, compared the live ConfigMap with the Marie chart, and linked Studio's canonical packaged-image SQL ordering. |
| A recovery on retained PVCs does not establish clean release reproducibility. | Documented the shared disk, trial sequence, input files, namespace, base and derived image digests, private registry and outstanding second cold install. |

## Review of the live Docker Compose pilot

Claude CLI reviewed the sanitized fresh-VM report in print mode with tools disabled. It returned successfully and reported model `claude-fable-5-2`. The review covered the reported evidence. The command that collected the live evidence ran separately. [Fresh VM results and replay inputs](fresh-vm-compose-bootstrap.md)

| Finding | Disposition |
| --- | --- |
| Filtered source made the Studio API build inconclusive and weakened the diagnosis of the frontend import failure. | Marked the source test incomplete and documented the Git archive exclusions. Reported the independent Vite error as an observation and the missing compile step as a candidate explanation. Browser login used the published Studio image. |
| Gateway HTTP readiness did not establish queued dispatch or document processing. | Limited the result to the exercised HTTP, browser and persistence checks. Named the disabled dispatch mode, absent GPU and outstanding fixture job. |
| Guest-only recovery inputs impeded reproduction, and later diagnostics could be mistaken for stock results. | Added commit and image identities, the source-relative guest patch, gateway Dockerfile, Studio Compose file, database creation and schema order. Recorded the sequence of attempts and the scope of the installer preflight. A second fresh run of a packaged fix remains open. |
| The reboot evidence covered specific retained state. | Listed the exact identity and Git inputs, post-reboot service states and the limits of the comparison. Added the post-reboot verifier result including its rejected image identity. |

## Review of the two install targets

After the user clarified the local developer workflow, Claude Code 2.1.341 reviewed the revised proposal and Compose render results. The CLI reported `claude-fable-5-2`, exited successfully and used no tools. The current recommendation makes Docker Compose the default for developers and retains Kubernetes as a first-class target.

| Review finding | Disposition |
| --- | --- |
| Bridge networking, host-mode workloads and browser routing have different reachability requirements. | Added checks from inside Studio for the Marie gateway and dependency DNS, from the host-mode Marie services for published dependency ports, and for effective port exposure. A host-gateway alias is a Linux candidate to qualify. |
| Hardware requirements and fresh-schema ownership affect the promise of a local install. | Moved the current Linux x86_64/NVIDIA extract requirement to the decision. The CPU profile is proposed. Require a shared-schema check against Compose's `psql` and evidence of the process that loaded the DDL. The review suggested `psql` as a possible producer. The service inventory establishes only that PostgreSQL is present. |
| Developers need discoverable local entry points and verified status for each product/target. | Added current Compose and local Kubernetes entry points, a verification matrix, and a coexistence qualification. Moved VM provisioning to the appendix. Live onboarding remains unverified. |

## Initial review of the Kubernetes-on-VM proposal

On 2026-12-10, Claude Code 2.1.341 reviewed the [OpenTofu proposal](opentofu-full-stack-bootstrap.md) using `claude --print`. The CLI reported model `claude-fable-5-2` and exited successfully. The input included the draft, the rendered Marie phase summary, the Studio prerequisite SQL and observations from the controller source. The reviewer had no tool access. This was an architecture review of that evidence.

**Verdict.** Claude supported the split between OpenTofu for the machine, Ansible for guest configuration and host-installed `m3ctl` for the platform. It recommended withholding rollout approval pending cold-install and recovery evidence.

| Review finding | Disposition |
| --- | --- |
| The rendered migration phase has no demonstrated producer for the shared schema before Studio checks it. | Made the cold shared-schema handoff a release blocker. The pilot must verify the ten shared tables and five enums and complete first login on an empty installation. The predicted failure is an inference from source and manifests. |
| Helm atomic failure, interruption and retry may affect PVCs, credentials and SQL receipts differently. | Added separate failure tests for the initial install and a subsequent migration hook. Each records surviving state and tests a retry against the original workspace identity. |
| The shared database and the legacy ownership transfer must be explicit. | Selected the current controller's exclusive `postgres` database for the pilot. Added an identity guard as implementation work and named the existing handoff and its refusal conditions for brownfield rehearsal. |
| Remote access depends on client hostname resolution and local-only login behavior. The state directory and login response contain credentials. | Specified both loopback hostnames for SSH access, an alternative for shared DNS/TLS, encrypted retained storage, private permissions and suppression of login tokens in logs. |
| A clean Tofu plan covers machine resources. Workload drift and VM replacement need independent evidence. | Added a stateless workload drift-and-reconcile test. Kept VM replacement, off-host restore, sizing, timeout and provider behavior as unverified pilot outcomes. |

The lifecycle and bootstrap render checks passed locally. The design remains a proposal until one clean VM can process a document from Studio through Marie AI and repeat that operation after a tested restore.
