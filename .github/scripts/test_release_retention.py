import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import release_retention as retention


def release(tag, id, *, draft=False, prerelease=False):
    return {
        "tag_name": tag,
        "id": id,
        "draft": draft,
        "prerelease": prerelease,
        "published_at": None if draft else "2026-12-04T00:00:00Z",
    }


class ReleaseRetentionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dist = Path(tmp.name)
        for name in retention.ARCHIVES:
            (self.dist / name).write_bytes(b"abc")
        self.current = release("v0.10.0", 10)
        self.current["assets"] = [
            {"name": name, "size": 3, "state": "uploaded"} for name in retention.ARCHIVES
        ]
        self.old = release("v0.9.1", 9)

    def run_phase(self, phase="prune"):
        retention.run(phase, "owner/project", self.current["tag_name"], self.dist, 10)

    @patch.object(retention.subprocess, "run")
    @patch.object(retention, "api")
    @patch.object(retention, "list_releases")
    def test_prunes_only_old_versioned_stable_releases(self, releases, api, delete):
        releases.return_value = [
            self.current, self.old, release("v0.9.0", 8, draft=True),
            release("v0.8.0", 7, prerelease=True), release("snapshot", 6),
        ]
        api.return_value = self.current
        self.run_phase()
        delete.assert_called_once_with(
            ["gh", "api", "--method", "DELETE", "--silent", "repos/owner/project/releases/9"],
            check=True,
        )

    @patch.object(retention.subprocess, "run")
    @patch.object(retention, "api")
    @patch.object(retention, "list_releases")
    def test_rejects_stale_runs_and_incomplete_publish(self, releases, api, delete):
        releases.return_value = [release("v0.10.1", 11)]
        with self.assertRaisesRegex(ValueError, "newer stable release"):
            self.run_phase("preflight")
        self.current["assets"].pop()
        releases.return_value = [self.current, self.old]
        api.return_value = self.current
        with self.assertRaisesRegex(ValueError, "published assets"):
            self.run_phase()
        delete.assert_not_called()

    @patch.object(retention.subprocess, "run")
    @patch.object(retention, "api")
    @patch.object(retention, "list_releases")
    def test_stops_if_latest_changes_before_delete(self, releases, api, delete):
        releases.return_value = [self.current, self.old]
        api.side_effect = [self.current, release("v0.10.1", 11)]
        with self.assertRaisesRegex(ValueError, "not GitHub's latest"):
            self.run_phase()
        delete.assert_not_called()

    @patch.object(retention, "list_releases")
    def test_preflight_requires_all_archives(self, releases):
        next(iter(self.dist.iterdir())).unlink()
        with self.assertRaisesRegex(ValueError, "unexpected release archive set"):
            self.run_phase("preflight")
        releases.assert_not_called()


if __name__ == "__main__":
    unittest.main()
