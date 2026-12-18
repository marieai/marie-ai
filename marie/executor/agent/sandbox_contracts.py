"""Deployment validation for scheduled attempts. No provider I/O or worker startup."""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Annotated, Literal, Self, get_args
from uuid import UUID, uuid5

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    model_serializer,
    model_validator,
)

from deploy.marie_sandbox import plugin_handler
from deploy.marie_sandbox.protocol import (
    MAX_JSON_BYTES,
    MAX_TEXT_BYTES,
    WORKLOAD_NAME,
    OutputFormat,
    binding_digest,
    output_format,
)
from deploy.marie_sandbox.workload_contract import contract_for, installed_contracts
from marie.executor.agent import AGENT_ENDPOINT as APPLICATION
from marie.executor.agent import ApplicationRoute
from marie.executor.agent.config import AgentCoreBox, SandboxAuthority

Digest = Annotated[str, Field(pattern=r'^[0-9a-f]{64}$')]
Name = Annotated[str, Field(pattern=r'^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$')]
ByteLimit = Annotated[int, Field(strict=True, gt=0, le=2**63 - 1)]
Route = ApplicationRoute | plugin_handler.Route
ROUTES = frozenset((APPLICATION, *get_args(plugin_handler.Route)))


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


class WorkloadSelection(_Frozen):
    workload: str = Field(pattern='^' + WORKLOAD_NAME.pattern + '$')
    output_format: OutputFormat | None = None

    @property
    def result_format(self) -> OutputFormat:
        return output_format(self.workload, self.output_format)


class ApplicationProfile(WorkloadSelection):
    contract: Literal['application']
    profile_digest: Digest
    policy: Literal['box']

    @model_validator(mode='after')
    def validate_kind(self) -> Self:
        if self.contract != contract_for(self.workload).binding_kind:
            raise ValueError(
                'Binding kind does not match the installed workload contract'
            )
        return self

    @model_serializer(mode='wrap')
    def serialize_profile(self, handler: SerializerFunctionWrapHandler) -> dict:
        data = handler(self)
        # Existing claims include the serialized profile in their binding digest.
        if self.output_format is None:
            data.pop('output_format', None)
        return data

    @property
    def selector(self) -> str:
        return self.workload


class RepositoryLauncher(ApplicationProfile):
    contract: Literal['repository_agent']
    workload: Literal['repository-agent']


class RepositoryPackage(RepositoryLauncher):
    agent_id: Identity
    manifest_digest: Digest


Target = Annotated[
    PluginProgram | ApplicationProfile | RepositoryPackage,
    Field(discriminator='contract'),
]


DeploymentTarget = Annotated[
    PluginProgram | ApplicationProfile | RepositoryLauncher,
    Field(discriminator='contract'),
]


RELEASE_DIR = Path(
    os.environ.get('MARIE_SANDBOX_RELEASE_DIR', '/etc/marie/sandbox/releases')
)


class Release(_Frozen):
    """Build output installed alongside the trusted deployment configuration."""

    runtime: Runtime
    image_digest: Digest
    workloads: dict[Name, Digest]
    packages: dict[str, Digest]
    box_policy: Digest | None = None


class AttemptDeployment(SandboxAuthority, frozen=True):
    """Offline uses.with.sandbox fragment. No socket or request-defined policy."""

    database_dsn_env: str | None = Field(
        default=None, pattern=r'^[A-Za-z_][A-Za-z0-9_]*$'
    )
    timeout_seconds: float = Field(default=60, strict=True, gt=0, le=300)
    runtime: Runtime
    image_digest: Digest
    input_roots: dict[Name, Path] = Field(default_factory=dict)
    max_input_bytes: ByteLimit
    max_output_bytes: ByteLimit
    bindings: tuple[DeploymentTarget, ...] = Field(min_length=1)

    @model_validator(mode='before')
    @classmethod
    def normalize_input_roots(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        options = dict(data)
        for name, contract in installed_contracts().items():
            alias = contract.input_root_setting
            if alias and alias in options:
                roots = dict(options.get('input_roots', {}))
                if name in roots:
                    raise ValueError(f'Duplicate workload input root: {name}')
                value = options.pop(alias)
                if value is not None:
                    roots[name] = value
                options['input_roots'] = roots
        return options

    @classmethod
    def for_saved_agents(cls, *, timeout_seconds: float | None = None) -> Self:
        """Use only the repository launcher from the host's installed release."""
        from deploy.firecracker.profile import APPLICATION_PROFILE, LOCAL_PROFILE

        local = os.environ.get('MARIE_LOCAL_FIRECRACKER_DIR')
        override = 'MARIE_SANDBOX_RELEASE_DIR' in os.environ
        setup = (
            'Set MARIE_LOCAL_FIRECRACKER_DIR to the absolute path of the private '
            'directory containing assets/. See deploy/firecracker/README.md '
            'under "Troubleshoot a missing local release".'
        )
        if local is not None and not Path(local).is_absolute():
            raise ValueError(setup)
        name = LOCAL_PROFILE if local else APPLICATION_PROFILE
        directory = RELEASE_DIR
        if local and not override:
            directory = Path(local) / 'assets' / 'releases'
        release_path = directory / f'{name}.json'
        if not release_path.is_file():
            if not local:
                raise RuntimeError(f'No production release at {release_path}. {setup}')
            hint = (
                'Unset MARIE_SANDBOX_RELEASE_DIR to use the local assets/releases/ directory.'
                if override
                else 'Run from the Marie-AI checkout as the worker user:\n'
                f'.venv/bin/python -m deploy.firecracker.install_local {shlex.quote(local)}\n'
            )
            raise FileNotFoundError(
                f'Missing local Firecracker release at {release_path}. {hint} '
                'Restart AgentExecutor. See deploy/firecracker/README.md '
                'under "Troubleshoot a missing local release".'
            )
        options = {'release': name, 'workloads': ['repository-agent']}
        if timeout_seconds is not None:
            options['timeout_seconds'] = timeout_seconds
        return cls._resolve(options, None, directory)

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
    def _resolve(
        cls, data: dict, plugins: list[dict] | None, directory: Path | None = None
    ) -> AttemptDeployment:
        options = dict(data)
        name = TypeAdapter(Name).validate_python(options.pop('release'))
        path = (directory or RELEASE_DIR) / f'{name}.json'
        release = Release.model_validate_json(path.read_bytes())
        if options.keys() & {'runtime', 'image_digest', 'bindings'}:
            raise ValueError('Sandbox release cannot be overridden')
        if plugins is None:
            workloads = options.pop('workloads', None)
            if not isinstance(workloads, list) or not workloads:
                raise ValueError('Select at least one sandbox workload')
            targets: list[DeploymentTarget] = []
            for entry in workloads:
                options_for_target = (
                    {'workload': entry} if isinstance(entry, str) else dict(entry)
                )
                declared = options_for_target.pop('contract', None)
                selection = WorkloadSelection.model_validate(options_for_target)
                workload = selection.workload
                if workload not in release.workloads:
                    raise ValueError(f'Unknown workload in sandbox release {name}')
                contract = contract_for(workload).binding_kind
                if (
                    isinstance(entry, dict)
                    and 'contract' in entry
                    and declared != contract
                ):
                    raise ValueError(
                        'Binding kind does not match the installed workload contract'
                    )
                targets.append(
                    (
                        RepositoryLauncher
                        if contract == 'repository_agent'
                        else ApplicationProfile
                    )(
                        contract=contract,
                        **selection.model_dump(),
                        policy='box',
                        profile_digest=release.workloads[workload],
                    )
                )
            limits = (
                max(contract_for(t.workload).max_input_bytes for t in targets),
                MAX_JSON_BYTES
                if any(t.result_format == 'json' for t in targets)
                else MAX_TEXT_BYTES,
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
                PluginProgram(
                    contract='plugin',
                    entry=plugin_handler.ENTRY,
                    packages=tuple(grants),
                )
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
        for target in self.bindings:
            if isinstance(target, ApplicationProfile):
                if isinstance(target, RepositoryLauncher) and (
                    self.runtime.provider != 'self_hosted'
                    or target.result_format != 'text'
                ):
                    raise ValueError(
                        'Repository agents require a self-hosted text launcher'
                    )
                contract = contract_for(target.workload)
                if (
                    contract.required_output
                    and target.result_format != contract.required_output
                ):
                    raise ValueError(
                        f'Workload {target.workload} requires {contract.required_output.upper()} output'
                    )
                if contract.validate_deployment:
                    contract.validate_deployment(
                        self.runtime.provider,
                        self.schema_name,
                        self.input_roots.get(target.workload),
                    )
                if (
                    target.result_format == 'json'
                    and self.runtime.provider == 'agentcore'
                ):
                    raise ValueError(
                        'The AgentCore HTTP application protocol requires text output'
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
        if isinstance(self.target, RepositoryPackage) and (
            self.runtime.provider != 'self_hosted'
            or self.target.result_format != 'text'
        ):
            raise ValueError('Repository agents require a self-hosted text launcher')
        if self.route == APPLICATION:
            if not isinstance(self.target, ApplicationProfile):
                raise ValueError('Expected a standalone application')
        elif (
            not isinstance(self.target, PluginProgram)
            or self.target.entry != plugin_handler.ENTRY
        ):
            raise ValueError('Plugin entry does not match the registered route')
        return self

    @property
    def digest(self) -> str:
        """Cover the full ordered grant list, including every secondary action."""
        return binding_digest(self.model_dump(mode='json'))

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
    deployment: AttemptDeployment,
    route: str,
    selector: str,
    *,
    organization_id: UUID,
    repository: tuple[UUID, str] | None = None,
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
                    contract_for(selector).max_input_bytes,
                    max_input,
                )
                max_output = min(
                    MAX_JSON_BYTES
                    if target.result_format == 'json'
                    else MAX_TEXT_BYTES,
                    max_output,
                )
            if isinstance(target, RepositoryLauncher):
                if repository is None:
                    raise ValueError(
                        'Repository agent binding requires an admitted package'
                    )
                target = RepositoryPackage(
                    **{**target.model_dump(), 'contract': 'repository_agent'},
                    agent_id=repository[0],
                    manifest_digest=repository[1],
                )
            elif repository is not None:
                raise ValueError('Unexpected package selection')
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
