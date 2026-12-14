"""Deployment validation for scheduled attempts. No provider I/O or worker startup."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal, Self, get_args
from uuid import UUID, uuid5

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    model_validator,
)

from deploy.marie_sandbox.protocol import (
    INVOICE_INPUT_BYTES,
    INVOICE_OUTPUT_BYTES,
    MAX_TEXT_BYTES,
    WORKLOAD_NAME,
)
from marie.executor.agent import AGENT_ENDPOINT as APPLICATION
from marie.executor.agent import ApplicationRoute
from marie.executor.agent.config import AgentCoreBox, SandboxAuthority

Digest = Annotated[str, Field(pattern=r'^[0-9a-f]{64}$')]
Name = Annotated[str, Field(pattern=r'^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$')]
ByteLimit = Annotated[int, Field(strict=True, gt=0, le=2**63 - 1)]
ExtractionRoute = Literal[
    'extract_t://document/extract', 'extract_executor://document/extract'
]
Route = ApplicationRoute | ExtractionRoute
ROUTES = frozenset((APPLICATION, *get_args(ExtractionRoute)))
EXTRACT = 'marie/document-extraction:extract'


def _nonzero(value: UUID) -> UUID:
    if not value.int:
        raise ValueError('Missing attempt identity')
    return value


Identity = Annotated[UUID, AfterValidator(_nonzero)]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)


class GuestProfile(_Frozen):
    provider: Literal['self_hosted']
    profile: Name
    profile_digest: Digest


class GCEProfile(_Frozen):
    provider: Literal['gce']
    profile: Name
    profile_digest: Digest


class AgentCoreProfile(AgentCoreBox, frozen=True):
    max_lifetime_seconds: int = Field(default=28800, strict=True, ge=60, le=28800)


Runtime = Annotated[
    GuestProfile | AgentCoreProfile | GCEProfile, Field(discriminator='provider')
]


class PackageGrant(_Frozen):
    """All allowed actions for one installed digest with one launch policy."""

    package: str = Field(pattern=r'^[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9_-]*$')
    digest: Digest
    actions: tuple[Name, ...] = Field(min_length=1)
    policy: Literal['direct', 'box']
    policy_digest: Digest | None = None

    @model_validator(mode='after')
    def validate_policy(self) -> Self:
        if len(set(self.actions)) != len(self.actions):
            raise ValueError('Duplicate package action')
        if (self.policy == 'box') != (self.policy_digest is not None):
            raise ValueError('Only Box packages require a policy digest')
        return self


class PluginProgram(_Frozen):
    contract: Literal['plugin']
    entry: str
    packages: tuple[PackageGrant, ...] = Field(min_length=1)

    @model_validator(mode='after')
    def validate_packages(self) -> Self:
        if len({p.package for p in self.packages}) != len(self.packages):
            raise ValueError('Declare each package once per attempt')
        if not any(
            self.entry == f'{p.package}:{action}'
            for p in self.packages
            for action in p.actions
        ):
            raise ValueError('Entry action is not authorized')
        return self

    @property
    def selector(self) -> str:
        return self.entry


class ApplicationProfile(_Frozen):
    contract: Literal['application']
    workload: str = Field(pattern='^' + WORKLOAD_NAME.pattern + '$')
    profile_digest: Digest
    policy: Literal['box']

    @property
    def selector(self) -> str:
        return self.workload


Target = Annotated[PluginProgram | ApplicationProfile, Field(discriminator='contract')]


RELEASE_DIR = Path('/etc/marie/sandbox/releases')


class Release(_Frozen):
    """Build output installed alongside the trusted deployment configuration."""

    runtime: Runtime
    image_digest: Digest
    workloads: dict[Name, Digest]
    packages: dict[str, Digest]
    box_policy: Digest | None = None


class AttemptDeployment(SandboxAuthority, frozen=True):
    """Offline uses.with.sandbox fragment. No socket or request-defined policy."""

    isolation: Literal['attempt_v1'] = 'attempt_v1'
    database_dsn_env: str | None = Field(
        default=None, pattern=r'^[A-Za-z_][A-Za-z0-9_]*$'
    )
    timeout_seconds: float = Field(default=60, strict=True, gt=0, le=300)
    runtime: Runtime
    image_digest: Digest
    invoice_input_root: Path | None = None
    max_input_bytes: ByteLimit
    max_output_bytes: ByteLimit
    bindings: tuple[Target, ...] = Field(min_length=1)

    @classmethod
    def from_config(
        cls, data: dict, plugins: list[dict] | None = None
    ) -> AttemptDeployment:
        """Resolve the installed release on the worker."""
        if not isinstance(data, dict):
            raise ValueError('Expected a sandbox configuration mapping')
        deployment = (
            cls._resolve(data, plugins)
            if 'release' in data
            else cls.model_validate(data)
        )
        if plugins is not None:
            from marie.plugins.sandbox_artifacts import check_plugin_metadata

            check_plugin_metadata(plugins, deployment)
        return deployment

    @classmethod
    def _resolve(cls, data: dict, plugins: list[dict] | None) -> AttemptDeployment:
        options = dict(data)
        name = TypeAdapter(Name).validate_python(options.pop('release'))
        path = RELEASE_DIR / f'{name}.json'
        release = Release.model_validate_json(path.read_bytes())
        if options.keys() & {'runtime', 'image_digest', 'bindings', 'isolation'}:
            raise ValueError('Sandbox release cannot be overridden')
        if plugins is None:
            workloads = options.pop('workloads', None)
            if not isinstance(workloads, list) or not workloads:
                raise ValueError('Select at least one sandbox workload')
            targets: list[Target] = []
            for workload in workloads:
                if not isinstance(workload, str) or workload not in release.workloads:
                    raise ValueError(f'Unknown workload in sandbox release {name}')
                targets.append(
                    ApplicationProfile(
                        contract='application',
                        workload=workload,
                        policy='box',
                        profile_digest=release.workloads[workload],
                    )
                )
            limits = (
                (INVOICE_INPUT_BYTES, INVOICE_OUTPUT_BYTES)
                if 'invoice' in workloads
                else (MAX_TEXT_BYTES, MAX_TEXT_BYTES)
            )
        else:
            if not isinstance(plugins, list) or not plugins or 'workloads' in options:
                raise ValueError('Select sandbox workloads or guest plugins')
            grants = []
            for plugin in plugins:
                if (
                    not isinstance(plugin, dict)
                    or plugin.get('package') not in release.packages
                ):
                    raise ValueError(f'Unknown plugin in sandbox release {name}')
                package = plugin['package']
                policy = plugin.get('policy', 'box')
                if policy == 'box' and release.box_policy is None:
                    raise ValueError(
                        f'Expected one installed plugin Box policy for {package}'
                    )
                grants.append(
                    PackageGrant(
                        package=package,
                        actions=plugin.get('actions'),
                        policy=policy,
                        digest=release.packages[package],
                        policy_digest=release.box_policy if policy == 'box' else None,
                    )
                )
            targets = [
                PluginProgram(contract='plugin', entry=EXTRACT, packages=tuple(grants))
            ]
            limits = 8 * 1024 * 1024, 1024 * 1024
        options.setdefault('max_input_bytes', limits[0])
        options.setdefault('max_output_bytes', limits[1])
        return cls(
            runtime=release.runtime,
            image_digest=release.image_digest,
            bindings=tuple(targets),
            **options,
        )

    @model_validator(mode='after')
    def validate_catalog(self) -> Self:
        if any(target.selector == 'invoice' for target in self.bindings):
            if (
                self.runtime.provider != 'self_hosted'
                or self.invoice_input_root is None
                or not self.invoice_input_root.is_absolute()
                or self.schema_name != 'marie_scheduler'
            ):
                raise ValueError(
                    'The invoice workload requires a self-hosted release, an absolute invoice_input_root and the scheduler database'
                )
        if len({target.selector for target in self.bindings}) != len(self.bindings):
            raise ValueError('Duplicate sandbox selector')
        return self


class _DeploymentLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError('Duplicate sandbox YAML key')
        return mapping


def load_deployment(source: str) -> AttemptDeployment:
    """Read a standalone sandbox fragment before YAML can overwrite duplicate keys."""
    doc = yaml.load(source, Loader=_DeploymentLoader)
    if (
        not isinstance(doc, dict)
        or 'sandbox' not in doc
        or doc.keys() - {'sandbox', 'plugins'}
    ):
        raise ValueError('Expected only sandbox, without firecracker or other settings')
    if 'plugins' in doc:
        if not doc['plugins'] or 'release' not in doc['sandbox']:
            raise ValueError('Expected a sandbox release with plugins')
        return AttemptDeployment.from_config(doc['sandbox'], doc['plugins'])
    return parse_deployment(doc['sandbox'])


def parse_deployment(data: dict) -> AttemptDeployment:
    """Validate a deployment fragment without enabling its execution route."""
    if not isinstance(data, dict):
        raise ValueError('Expected a sandbox configuration mapping')
    return AttemptDeployment.from_config(data)


class Binding(_Frozen):
    """The complete deployment decision for a single scheduled attempt."""

    organization_id: Identity
    route: Route
    runtime: Runtime
    image_digest: Digest
    timeout_seconds: float = Field(gt=0, le=300)
    max_input_bytes: ByteLimit
    max_output_bytes: ByteLimit
    target: Target

    @model_validator(mode='after')
    def validate_route(self) -> Self:
        if self.route == APPLICATION:
            if not isinstance(self.target, ApplicationProfile):
                raise ValueError('Expected a standalone application')
        elif not isinstance(self.target, PluginProgram) or self.target.entry != EXTRACT:
            raise ValueError('Expected a document extraction plugin')
        return self

    @property
    def digest(self) -> str:
        """Cover the full ordered grant list, including every secondary action."""
        body = json.dumps(
            self.model_dump(mode='json'), sort_keys=True, separators=(',', ':')
        )
        return hashlib.sha256(b'attempt_v1\0' + body.encode()).hexdigest()

    def verify_application(self, image_digest: str, profile_digest: str) -> None:
        """Match observed release identities before running a standalone workload."""
        if (
            not isinstance(self.target, ApplicationProfile)
            or self.image_digest != image_digest
            or self.target.profile_digest != profile_digest
        ):
            raise ValueError('Unapproved installed application')

    def authorize_plugin(
        self,
        package: str,
        action: str,
        installed_digest: str,
        policy_digest: str | None = None,
        *,
        image_digest: str,
    ) -> PackageGrant:
        """Return the approved launcher settings, never a caller-provided mode."""
        if self.image_digest == image_digest and isinstance(self.target, PluginProgram):
            for grant in self.target.packages:
                if (
                    package == grant.package
                    and action in grant.actions
                    and installed_digest == grant.digest
                    and policy_digest == grant.policy_digest
                ):
                    return grant
        raise ValueError('Unapproved image, plugin action, package digest or policy')


def resolve_binding(
    deployment: AttemptDeployment, route: str, selector: str, *, organization_id: UUID
) -> Binding:
    """Bind a trusted ingress organization to a deployment selector before allocation."""
    for target in deployment.bindings:
        if target.selector == selector:
            max_input, max_output = (
                deployment.max_input_bytes,
                deployment.max_output_bytes,
            )
            if isinstance(target, ApplicationProfile):
                max_input = min(
                    INVOICE_INPUT_BYTES if selector == 'invoice' else MAX_TEXT_BYTES,
                    max_input,
                )
                max_output = min(
                    INVOICE_OUTPUT_BYTES if selector == 'invoice' else MAX_TEXT_BYTES,
                    max_output,
                )
            return Binding(
                organization_id=organization_id,
                route=route,
                runtime=deployment.runtime,
                image_digest=deployment.image_digest,
                timeout_seconds=deployment.timeout_seconds,
                max_input_bytes=max_input,
                max_output_bytes=max_output,
                target=target,
            )
    raise ValueError('Unknown sandbox selector')


class ClaimInput(_Frozen):
    """Trusted scheduler and worker state, never populated from task fields."""

    job_id: Identity
    run_attempt_id: Identity
    run_owner: str = Field(pattern=r'^\S+$')
    organization_id: Identity
    route: Route
    dispatch_epoch: int = Field(strict=True, ge=0)
    worker_incarnation: Identity
    host_id: Name
    input_digest: Digest


class Handle(_Frozen):
    provider: Literal['self_hosted', 'agentcore', 'gce']
    attempt_id: Identity
    target: str
    qualifier: str | None = None


def derive_handle(claim_input: ClaimInput, binding: Binding) -> Handle:
    """Identify the host and attempt or the exact AgentCore session before I/O."""
    if claim_input.organization_id != binding.organization_id:
        raise ValueError('Claim organization differs from deployment binding')
    if claim_input.route != binding.route:
        raise ValueError('Claim route differs from deployment binding')
    runtime = binding.runtime
    if isinstance(runtime, AgentCoreProfile):
        return Handle(
            provider=runtime.provider,
            attempt_id=claim_input.run_attempt_id,
            target=runtime.runtime_arn,
            qualifier=runtime.qualifier,
        )
    return Handle(
        provider=runtime.provider,
        attempt_id=claim_input.run_attempt_id,
        target=runtime.profile
        if isinstance(runtime, GCEProfile)
        else claim_input.host_id,
    )


# Keep generation zero compatible with in-flight allocations.
GCE_DELETE_SUFFIXES = ('', '_1', '_2')


def gce_request_ids(attempt_id: UUID) -> tuple[UUID, UUID]:
    """Derive independent insert and delete request IDs for GCE."""
    return uuid5(attempt_id, 'insert'), uuid5(attempt_id, 'delete')


class Claim(_Frozen):
    """Proposed allocation identity. Only the scheduler can authorize a claim."""

    claim_input: ClaimInput
    binding_digest: Digest
    handle: Handle

    @classmethod
    def bind(cls, claim_input: ClaimInput, binding: Binding) -> Self:
        return cls(
            claim_input=claim_input,
            binding_digest=binding.digest,
            handle=derive_handle(claim_input, binding),
        )
