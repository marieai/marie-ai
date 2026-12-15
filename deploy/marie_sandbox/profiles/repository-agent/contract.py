from ...workload_contract import WorkloadContract

CONTRACT = WorkloadContract(
    binding_kind='repository_agent', session=True, task_fields=frozenset({'agent_id'})
)
