import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Optional, Union

import torch
from docarray import DocList
from marie.api.docs import AssetKeyDoc
from marie.assets import AssetTracker
from marie.excepts import BatchExecutionError, RuntimeTerminated
from marie.executor.marie_executor import MarieExecutor
from marie.executor.mixin import StorageMixin
from marie.executor.request_util import get_payload_features
from marie.extract.annotators.types import AnnotatorClassType
from marie.extract.readers.meta_reader.meta_reader import MetaReader
from marie.extract.structures import UnstructuredDocument
from marie.logging_core.logger import MarieLogger
from marie.logging_core.mdc import MDC
from marie.models.utils import torch_gc
from marie.utils.asset_util import prepare_asset_directory, s3_asset_path, store_assets
from marie.utils.docs import docs_from_asset, frames_from_docs
from marie.utils.error import serialize_error
from marie.utils.json import load_json_file
from marie.utils.network import get_ip_address
from omegaconf import OmegaConf

from marie.constants import __config_dir__
from marie.executor.extract.util import layout_config
from marie.organization_paths import extract_root

# Import marie-kernel for execution context support
try:
    from marie.kernel import RunContext
    from marie.kernel.backends import FileSystemStateBackend
    from marie.kernel.ref import TaskInstanceRef

    MARIE_KERNEL_AVAILABLE = True
except ImportError:
    MARIE_KERNEL_AVAILABLE = False
    RunContext = None
    FileSystemStateBackend = None
    TaskInstanceRef = None


class DocumentAnnotatorExecutor(MarieExecutor, StorageMixin):
    """Executor for document annotation"""

    def __init__(
        self,
        name: str = "",
        device: Optional[str] = None,
        num_worker_preprocess: int = 4,
        storage: dict[str, Any] = None,
        llm_tracking: dict[str, Any] = None,
        dtype: Optional[Union[str, torch.dtype]] = None,
        **kwargs,
    ):
        kwargs["storage"] = storage
        kwargs["llm_tracking"] = llm_tracking
        super().__init__(**kwargs)
        self.logger = MarieLogger(
            getattr(self.metas, "name", self.__class__.__name__)
        ).logger

        self.logger.info(f"Starting executor : {self.__class__.__name__}")
        self.logger.info(f"Runtime args : {kwargs.get('runtime_args')}")
        self.logger.info(f"Storage config: {storage}")
        self.logger.info(f"Device : {device}")
        self.logger.info(f"Num worker preprocess : {num_worker_preprocess}")
        self.logger.info(f"Kwargs : {kwargs}")
        self.show_error = True  # show prediction errors
        # sometimes we have CUDA/GPU support but want to only use CPU
        instance_name = "not_defined"
        if kwargs is not None:
            if "runtime_args" in kwargs:
                instance_name = kwargs.get("runtime_args").get("name", "not_defined")

        self.runtime_info = {
            "name": self.__class__.__name__,
            "instance_name": instance_name,
            "model": "",
            "host": get_ip_address(),
            "workspace": self.workspace,
        }

        self.storage_enabled = False
        self.asset_tracking_enabled = False
        if storage is not None and "psql" in storage:
            sconf = storage["psql"]
            # Check if asset tracking is enabled in config
            asset_tracking = sconf.get("asset_tracking_enabled", False)
            self.setup_storage(
                storage_enabled=sconf.get("enabled", False),
                storage_conf=sconf,
                asset_tracking_enabled=asset_tracking,
            )

        self.root_config_dir = os.path.join(__config_dir__, "extract")
        self.logger.info(f"root_config_dir: {self.root_config_dir}")

    # @requests(on="/default")
    # def default(self,
    #         docs: DocList[AssetKeyDoc],
    #         parameters: dict, **kwargs):
    #     print('===================== DEFAULT =====================')
    #     self.logger.warning(f"Default endpoint called")
    #     print(docs)
    #     print(parameters)
    #     print(kwargs)
    #     raise NotImplementedError(
    #         'Invalid(/default) endpoint have been called, ensure your config are correct'
    #     )

    def _setup_request(
        self, docs: DocList[AssetKeyDoc], parameters: dict, *args, **kwargs
    ):
        if len(docs) == 0:
            return {"status": "error", "error": "empty payload"}
        if len(docs) > 1:
            return {"status": "error", "error": "expected single document"}

        if parameters is None or "job_id" not in parameters:
            self.logger.warning(f"Job ID is not present in parameters")
            raise ValueError("Job ID is not present in parameters")

        job_id = parameters.get("job_id")
        MDC.put("request_id", job_id)

        self.logger.info("processing request parameters")
        for key, value in parameters.items():
            self.logger.info("The value of {} is {}".format(key, value))

        return None

    async def _process_annotation_request(
        self,
        docs: DocList[AssetKeyDoc],
        parameters: dict,
        annotator_class: AnnotatorClassType,
        *args,
        **kwargs,
    ):
        """
        Common processing method for document annotation requests

        :param docs: Documents to process
        :param parameters: Request parameters
        :param annotator_class: The annotator class to use (LLMAnnotator or LLMTableAnnotator)
        :param args: Additional arguments
        :param kwargs: Additional keyword arguments
        :return: Response dictionary
        """

        if False:
            # Simulate a long-running process with a random chance of cancellation
            self.logger.info(
                "Simulating long-running process with a random chance of cancellation"
            )
            self.logger.info(
                "========================= SLEEPING ========================="
            )
            # if random.random() < 0.2:  # 20% chance to simulate async cancellation
            #     raise asyncio.CancelledError("Simulated async task cancellation")

            sec = random.randint(1, 2)
            # sec = 0
            # time.sleep(sec)  # this will trigger
            for i in range(sec):
                # await asyncio.sleep(1)
                time.sleep(1)
                self.logger.info(f"Sleeping... {i + 1}/{sec} seconds elapsed")

            return {"status": "success", "message": "Documents annotated successfully"}
        ret_val = self._setup_request(docs, parameters)
        if ret_val is not None:
            return ret_val

        # load documents from specified document asset key
        doc: AssetKeyDoc = docs[0]
        self.logger.info(f"doc.asset_key = {doc.asset_key}")
        requested_pages = doc.pages
        docs, local_downloaded_s3_path = docs_from_asset(
            doc.asset_key, doc.pages, return_file_path=True
        )
        frames = frames_from_docs(docs)

        # --- Setup / init: let config and construction errors propagate ---
        job_id = parameters.get("job_id")
        ref_id = parameters.get("ref_id")
        ref_type = parameters.get("ref_type")
        payload = parameters.get("payload")
        op_params = payload.get(
            "op_params"
        )  # These are operator parameters (Layout, Config Key, etc.)

        op_key = op_params.get("key")
        op_layout = op_params.get("layout")

        # Extract purge_annotators from features (follows TextExtractionExecutor pattern)
        pipeline_features = get_payload_features(payload, f_type="pipeline")
        purge_annotators = []
        for feat in pipeline_features:
            if "purge_annotators" in feat:
                purge_annotators = feat["purge_annotators"]
                break

        self.logger.info(f"Executing operation with params : {op_params}")
        self.logger.info(f"Extracted op_key: {op_key}")
        self.logger.info(f"Extracted op_layout: {op_layout}")

        root = extract_root(parameters, self.root_config_dir)
        cfg = layout_config(root, op_layout)

        annotator_conf = None
        for annotator in cfg.annotators:
            if annotator == op_key:
                annotator_conf = cfg.annotators[annotator]
                # we need to set the name of the annotator as they are keys in conf
                annotator_conf["name"] = annotator
                break

        if annotator_conf is None:
            raise ValueError(f"Invalid annotator key: {op_key}")

        # Skip disabled annotators - enabled defaults to True if not set
        if not annotator_conf.get("enabled", True):
            self.logger.info(f"Annotator '{op_key}' is disabled in config, skipping.")
            return {
                "status": "success",
                "runtime_info": self.runtime_info,
                "error": None,
            }

        annotator_conf = OmegaConf.to_container(annotator_conf, resolve=True)
        root_asset_dir, frames_dir, metadata_file = prepare_asset_directory(
            frames=frames,
            local_path=local_downloaded_s3_path,
            ref_id=ref_id,
            ref_type=ref_type,
            logger=self.logger,
            restore_dirs=["agent-output"],
        )
        self.logger.info(f"root_asset_dir = {root_asset_dir}")

        metadata = load_json_file(metadata_file)
        unstructured_meta = {
            "ref_id": ref_id,
            "ref_type": ref_type,
            "job_id": job_id,
            "requested_pages": requested_pages,
            "source_metadata": metadata,
        }

        doc: UnstructuredDocument = MetaReader.from_data(
            frames=frames,
            ocr_meta=metadata["ocr"],
            unstructured_meta=unstructured_meta,
        )
        self.logger.info(f"Doc : {doc}")
        self.logger.info(f"Doc page_count: {doc.page_count}")

        run_context = None
        if MARIE_KERNEL_AVAILABLE:
            backend = FileSystemStateBackend(base_path=root_asset_dir)
            ti = TaskInstanceRef(
                tenant_id="default",
                dag_name="annotation",
                dag_id=job_id,
                task_id=op_key,
                try_number=1,
            )
            run_context = RunContext(ti, backend, parameters=op_params)
            self.logger.info(
                f"Created RunContext for task '{op_key}' with FileSystemStateBackend"
            )

        annotator = annotator_class(
            working_dir=root_asset_dir,
            prompt_dir=os.path.join(root, f'TID-{op_layout}', 'annotator'),
            annotator_conf=annotator_conf,
            layout_conf={
                "layout_id": op_layout,
            },
            run_context=run_context,
            job_id=job_id,
            dag_id=parameters.get("dag_id"),
            node_task_id=parameters.get("node_task_id"),
            ref_id=ref_id,
            ref_type=ref_type,
            requested_pages=requested_pages,
            purge_annotators=purge_annotators,
        )

        if not getattr(annotator, "requires_frames", True):
            del docs
            frames = []

        try:
            await annotator.aannotate(doc, frames)
            del annotator

            dag_id = parameters.get("dag_id")
            node_task_id = parameters.get("node_task_id")
            partition_key = parameters.get("partition_key")

            # Push only agent-output results to S3 for downstream nodes.
            stored_uris = store_assets(
                ref_id, ref_type, root_asset_dir, match_wildcard="agent-output/**/*"
            )

            self._record_annotation_assets(
                job_id=job_id,
                ref_id=ref_id,
                ref_type=ref_type,
                op_key=op_key,
                op_layout=op_layout,
                page_count=doc.page_count,
                root_asset_dir=root_asset_dir,
                stored_uris=stored_uris,
                dag_id=dag_id,
                node_task_id=node_task_id,
                partition_key=partition_key,
            )

            response = {
                "status": "success",
                "runtime_info": self.runtime_info,
                "error": None,
            }
            return response
        except Exception as error:
            # If GPU failure is detected, escalate to RuntimeTerminated so the worker can restart
            try:
                if hasattr(self, "_is_gpu_failure") and self._is_gpu_failure(error):
                    self._raise_runtime_terminated(
                        "GPU failure during annotation", error
                    )
            except RuntimeTerminated:
                # Re-raise to let the Runtime handle termination
                raise
            except Exception:
                pass

            self.logger.error(f"Extract error : {error}", exc_info=True)
            error_type = type(
                error.primary_error
                if isinstance(error, BatchExecutionError)
                and error.primary_error is not None
                else error
            ).__name__
            msg = "inference exception"
            if self.show_error:
                msg = (str(error),)
            error_details = serialize_error(
                error,
                default_message="inference exception",
                silence_exceptions=not self.show_error,
            )
            error_details["type"] = error_type
            error_details["message"] = str(error) if self.show_error else msg
            return {
                "status": "error",
                "runtime_info": self.runtime_info,
                "error": msg,
                "error_details": error_details,
            }
        finally:
            torch_gc()
            MDC.remove("request_id")

    def _record_annotation_assets(
        self,
        job_id: str,
        ref_id: str,
        ref_type: str,
        op_key: str,
        op_layout: str,
        page_count: int,
        root_asset_dir: str,
        stored_uris: list[str] | None,
        dag_id: Optional[str] = None,
        node_task_id: Optional[str] = None,
        partition_key: Optional[str] = None,
    ) -> None:
        """Record the location and content of uploaded annotation results."""

        if not self.asset_tracking_enabled or not job_id or not stored_uris:
            return

        try:
            root = Path(root_asset_dir)
            output_dir = root / "agent-output" / op_key
            files = sorted(
                path
                for path in output_dir.rglob("*")
                if path.is_file() and path.name != "_SUCCESS.yaml"
            )
            if not files:
                return

            s3_root = s3_asset_path(ref_id, ref_type)
            confirmed_uris = set(stored_uris)
            file_uris = []
            manifest = []
            for path in files:
                uri = f"{s3_root}/{path.relative_to(root).as_posix()}"
                if uri not in confirmed_uris:
                    self.logger.warning(
                        f"Skipping annotation asset {op_key}: output upload is incomplete"
                    )
                    return
                with path.open("rb") as stream:
                    checksum = hashlib.file_digest(stream, "sha256").hexdigest()
                manifest.append(
                    {
                        "path": path.relative_to(output_dir).as_posix(),
                        "size_bytes": path.stat().st_size,
                        "checksum": checksum,
                    }
                )
                file_uris.append(uri)

            manifest_bytes = json.dumps(
                manifest, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            single_file = len(files) == 1
            uri = (
                file_uris[0]
                if single_file
                else f"{s3_root}/{output_dir.relative_to(root).as_posix()}/"
            )

            upstream_versions = self._get_upstream_versions(dag_id, node_task_id)
            version = AssetTracker.compute_asset_version(
                payload_bytes=manifest_bytes,
                code_fingerprint=getattr(self, "code_version", "unknown"),
                prompt_fingerprint=f"{op_key}:{op_layout}",
                upstream_versions=upstream_versions,
            )

            assets = [
                {
                    "asset_key": f"annotation/{op_key}",
                    "version": version,
                    "kind": "annotation",
                    "size_bytes": sum(entry["size_bytes"] for entry in manifest),
                    "checksum": (
                        manifest[0]["checksum"]
                        if single_file
                        else hashlib.sha256(manifest_bytes).hexdigest()
                    ),
                    "uri": uri,
                    "metadata": {
                        "op_key": op_key,
                        "op_layout": op_layout,
                        "ref_id": ref_id,
                        "ref_type": ref_type,
                        "page_count": page_count,
                        "file_count": len(files),
                        "checksum_scope": "file" if single_file else "manifest",
                        "files": manifest,
                    },
                }
            ]

            upstream = self._get_upstream_asset_tuples(dag_id, node_task_id)
            self.asset_tracker.record_materializations(
                storage_event_id=None,
                assets=assets,
                job_id=job_id,
                dag_id=dag_id,
                node_task_id=node_task_id,
                partition_key=partition_key,
                upstream_assets=upstream,
            )
            self.logger.debug(
                f"Recorded annotation asset materialization for job {job_id}"
            )
        except Exception as e:
            self.logger.error(
                f"Failed to record asset materializations: {e}", exc_info=True
            )
