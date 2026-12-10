from tests.integration.scheduler._queue_consumer_harness import owned_database, seed_dag


async def test_renewal_pages_visit_each_owned_attempt_once() -> None:
    async with owned_database() as (repo, conn, _):
        _, jobs = await seed_dag(repo, conn, "extract", children=7)
        mine, foreign = jobs[:-1], jobs[-1:]
        for owner, subset in (("mine", mine), ("other", foreign)):
            await repo.lease_jobs(subset, owner, 60, "extract")
            await repo.activate_from_lease(subset, owner, 30, owner)
        await conn.execute(
            "UPDATE marie_scheduler.job SET run_lease_expires_at=now()+interval '2 seconds'"
        )
        visited = []
        async for page in repo.run_lease_renewal_pages("mine", 30, page_size=2):
            assert len(page) <= 2
            for row in page:
                assert row.entrypoint == "extract://default"
                visited.append(row.id)
                if row.id != min(mine):
                    assert await repo.extend_run_lease(
                        [row.id], "mine", row.run_attempt_id, 30
                    )
        assert visited == sorted(mine)
