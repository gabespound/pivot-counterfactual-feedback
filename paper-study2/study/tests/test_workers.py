"""Exercise the policy scheduler without loading a model."""
import threading
import unittest
from unittest.mock import Mock

from pivot import tasks, workflow


class WorkDistribution(unittest.TestCase):
    def test_single_and_multiple_workers(self):
        jobs = list(workflow.schedule(tasks.config()))
        for n in (1, 2, 5, 12, 90):
            queues = workflow.assignments(jobs, n)
            self.assertEqual(len(queues), n)
            self.assertEqual(sorted(x for queue in queues for x in queue), list(enumerate(jobs, 1)))
            for queue in queues:
                for _, (size, arm, seed) in queue:
                    if arm.endswith("terminal"):
                        twin = (size, arm.replace("terminal","counterfactual"), seed)
                        self.assertIn(twin, [j for _, j in queue])
        with self.assertRaises(ValueError):
            workflow.assignments(jobs, 0)

    def test_parallel_fits_have_unique_owners(self):
        work = workflow.Work.__new__(workflow.Work)
        work.sim = False
        work.jobs = list(workflow.schedule(tasks.config(True)))
        seen, idle = {}, threading.Barrier(2, timeout=10)
        workers = [dict(id="first"), dict(id="second")]
        def score(job, *, live, gpu):
            if gpu["id"] not in seen:
                seen[gpu["id"]] = []
                idle.wait()
            self.assertTrue(live)
            seen[gpu["id"]].append(job)
        work.score = score
        from unittest.mock import patch
        with patch.object(workflow, "log"):
            work.train(workers)
            self.assertEqual(sorted(seen["first"] + seen["second"]), sorted(work.jobs))
            work.score = Mock(side_effect=RuntimeError("worker failed"))
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                work.train(workers)
