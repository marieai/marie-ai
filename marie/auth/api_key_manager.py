from __future__ import annotations

import re
import secrets
from typing import TYPE_CHECKING, Any, Dict, Optional

from marie.logging_core.predefined import default_logger as logger

if TYPE_CHECKING:
    from marie.messaging.publisher import JobEventScope


EVENT_MANAGEMENT_SCOPE = 'event-management'
JOB_CANCEL_SCOPE = 'job:cancel'


def str2bool(v):
    if isinstance(v, bool):
        return v
    return v.lower() in ("yes", "y", "true", "t", "1")


class KeyGenerator:
    """
    Generates keys
    """

    @classmethod
    def generate_key(cls, prefix: str, length: Optional[int] = 54) -> str:
        """
        Generate a key
        :param prefix: the prefix to use for the key. This is useful for generating keys for different purposes.
        Two keys with the same prefix will not be the same.

        ref : https://stackoverflow.com/questions/13378815/base64-length-calculation
        :param length: the length of the key to generate
        :return: the generated key
        """

        nbytes = int((length * 3) / 4)
        generated_key = secrets.token_urlsafe(nbytes)
        return prefix + generated_key

    @classmethod
    def validate_key(cls, key: str) -> bool:
        """
        Check if a key is valid (i.e. has the correct length and prefix)
        :param key: the key to check
        :return: True if the key is valid, False otherwise
        """

        if len(key) != 58:
            return False

        if key[:4] not in ["mas_", "mau_"]:
            return False

        return True


class APIKeyManager:
    """
    Manages API keys for the server.
    """

    _keys = dict()

    @classmethod
    def add_key(cls, key_conf: dict[str, Any]) -> None:
        """
        Add a key to the manager
        :param key_conf: the key configuration to add
        """
        if "name" not in key_conf:
            raise ValueError("Key must have a 'name' property")

        if "api_key" not in key_conf:
            raise ValueError("Key must have a 'api_key' property")

        name = key_conf["name"]
        logger.info(f"Adding API key : {name}")

        enabled = True
        if "enabled" in key_conf:
            enabled = str2bool(key_conf["enabled"])

        if name in cls._keys:
            raise ValueError(f"Key with name '{name}' already exists")

        # validate that there are no duplicated keys
        for key in cls._keys:
            if cls._keys[key]["api_key"] == key_conf["api_key"]:
                raise ValueError("Duplicate API credential")

        # validate that the key is valid
        if not KeyGenerator.validate_key(key_conf["api_key"]):
            raise ValueError(
                f"Key with name '{name}' is not valid"
                f" (must be 58 characters long and start with 'mas_' or 'mau_')"
            )

        scopes = key_conf.get('scopes', [])
        fabrics = key_conf.get('allowed_fabrics', [])
        if (
            not isinstance(scopes, list)
            or not all(isinstance(v, str) for v in scopes)
            or not isinstance(fabrics, list)
            or not all(
                isinstance(v, str) and re.fullmatch(r'[a-z0-9_-]{1,128}', v)
                for v in fabrics
            )
        ):
            raise ValueError('Invalid API key observability policy')
        if any(
            key_conf.get(k) for k in ('organization_id', 'tenant_id', 'workspace_id')
        ) and {
            'runtime-observability',
            'runtime-routing-admin',
        }.intersection(scopes):
            raise ValueError('Delegated runtime operator access is unsupported')
        if any(scope.startswith('events:') for scope in scopes):
            raise ValueError(
                'Event scopes must be provisioned in the shared event access registry'
            )
        if EVENT_MANAGEMENT_SCOPE in scopes and (
            not key_conf['api_key'].startswith('mas_')
            or any(
                key_conf.get(field)
                for field in ('organization_id', 'tenant_id', 'workspace_id')
            )
        ):
            raise ValueError('Event management requires a deployment service key')
        if JOB_CANCEL_SCOPE in scopes and (
            not key_conf['api_key'].startswith('mas_')
            or any(
                key_conf.get(field) is not None
                for field in ('tenant_id', 'workspace_id')
            )
        ):
            raise ValueError(
                'Job cancellation requires an organization-wide service key'
            )
        from marie.messaging.publisher import JobEventScope

        job_scope = None
        if key_conf.get('organization_id'):
            job_scope = JobEventScope.from_binding(key_conf)
        cls._keys[key_conf["api_key"]] = {
            "job_event_scope": job_scope,
            "use_default_job_organization": job_scope is None
            and all(
                key_conf.get(field) is None for field in ('tenant_id', 'workspace_id')
            ),
            "name": key_conf["name"],
            "api_key": key_conf["api_key"],
            "enabled": enabled,
            "scopes": tuple(scopes),
            "allowed_fabrics": tuple(fabrics),
        }

    @classmethod
    def can_delegate_event_management(cls, key: str) -> bool:
        policy = cls._keys.get(key, {})
        return cls.is_valid(key) and EVENT_MANAGEMENT_SCOPE in policy.get('scopes', ())

    @classmethod
    def can_delegate_job_cancellation(cls, key: str | None) -> bool:
        policy = cls._keys.get(key, {})
        return bool(
            key and cls.is_valid(key) and JOB_CANCEL_SCOPE in policy.get('scopes', ())
        )

    @classmethod
    def can_observe_runtime(
        cls, key: str, fabric_id: str, tenant_id: str | None = None
    ) -> bool:
        policy = cls._keys.get(key, {})
        return bool(
            not tenant_id
            and cls.is_valid(key)
            and 'runtime-observability' in policy.get('scopes', ())
            and fabric_id in policy.get('allowed_fabrics', ())
        )

    @classmethod
    def can_admin_runtime_routing(
        cls, key: str, fabric_id: str, tenant_id: str | None = None
    ) -> bool:
        policy = cls._keys.get(key, {})
        return bool(
            not tenant_id
            and cls.is_valid(key)
            and 'runtime-routing-admin' in policy.get('scopes', ())
            and fabric_id in policy.get('allowed_fabrics', ())
        )

    @classmethod
    def job_event_scope(cls, key: str | None) -> JobEventScope | None:
        """Return lifecycle ownership from the deployment's active key binding."""
        if key and cls.is_valid(key):
            return cls._keys.get(key, {}).get('job_event_scope')
        return None

    @classmethod
    def uses_default_job_organization(cls, key: str | None) -> bool:
        """Only an enabled, unrestricted key may submit to the deployment default."""
        return bool(
            key and cls.is_valid(key) and cls._keys[key]['use_default_job_organization']
        )

    @classmethod
    def hitl_scope(cls, key: str) -> dict[str, str] | None:
        scope = cls.job_event_scope(key)
        if scope is None:
            return None
        return {'organization_id': str(scope.organization_id)}

    @classmethod
    def key_name(cls, key: str) -> str | None:
        policy = cls._keys.get(key)
        return str(policy['name']) if policy and cls.is_valid(key) else None

    @classmethod
    def get_keys(cls) -> dict[str, Any]:
        """
        Get the keys
        """
        return cls._keys

    @classmethod
    def is_valid(cls, key: str) -> bool:
        """
        Check if a key is valid
        :param key: the key to check
        :return: True if the key is valid and enabled, False otherwise
        """

        if key in cls._keys:
            if cls._keys[key]["enabled"]:
                return True
        return False

    @classmethod
    def from_config(cls, auth_config: Dict[str, Any]) -> None:
        """
        Create an APIKeyManager from a config
        Keys are in the format

        mau_ for Marie-AI App user-to-server tokens
        mas_ for Marie-AI App server-to-server tokens
        keys are of length 54 + 4(prefix) = 58, with a prefix of either mau_ or mas_
        ^mau_[a-zA-Z0-9]{54}$  or ^mas_[a-zA-Z0-9]{54}$

        Sample keys :
          mas_0aPJ9Q9nUO1Ac1vJTfffXEXs9FyGLf9BzfYgZ_RaHm707wmbfHJNPQ
          mas_xw_rZMMvT3snDw7IUQAe6FB3iChESG8Nn8Ek6riarHYRPl85BlW4vA
          mau_0aPJ9Q9nUO1Ac1vJTfffXEXs9FyGLf9BzfYgZ_RaHm707wmbfHJNPQ
          mau_Gcp_GvCMrVVgp-BwGKLyELE3BaKtpmCrlwdIB-VWWWXwpm3k1CwVIg
          mas_XeuXeznfHd_n0qRqavWSu9EVD0OrcwnJwvl_NOz0ucBG5R3creEWmw

        :param auth_config:
        :return:
        """
        logger.info(f"Setting up API keys from config")
        if "keys" in auth_config:
            for key in auth_config["keys"]:
                cls.add_key(key)
        else:
            logger.warning(f"No API keys found in config")

        logger.info(f"API keys setup : {len(cls.get_keys())}")
