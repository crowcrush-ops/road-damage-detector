import unittest
from unittest.mock import Mock

from services.supabase_store import SupabaseStore


class SupabaseStoreTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.query = Mock()
        self.client.table.return_value = self.query
        self.storage_bucket = Mock()
        self.client.storage.from_.return_value = self.storage_bucket
        self.store = SupabaseStore(self.client, "roadguard-images")

    def test_get_analysis_returns_matching_row(self):
        row = {"id": "analysis-1"}
        self.query.select.return_value = self.query
        self.query.eq.return_value = self.query
        self.query.limit.return_value = self.query
        self.query.execute.return_value.data = [row]

        self.assertEqual(self.store.get_analysis("analysis-1"), row)

    def test_get_analysis_returns_none_when_missing(self):
        self.query.select.return_value = self.query
        self.query.eq.return_value = self.query
        self.query.limit.return_value = self.query
        self.query.execute.return_value.data = []

        self.assertIsNone(self.store.get_analysis("missing"))

    def test_upload_file_uses_private_bucket_and_content_type(self):
        content = b"image bytes"

        self.store.upload_file("originals/image.jpg", content, "image/jpeg")

        self.client.storage.from_.assert_called_once_with("roadguard-images")
        self.storage_bucket.upload.assert_called_once_with(
            "originals/image.jpg",
            content,
            file_options={"content-type": "image/jpeg", "upsert": "false"},
        )

    def test_upload_file_can_replace_existing_objects(self):
        content = b"updated image bytes"

        self.store.upload_file(
            "annotated/analysis-1.jpg",
            content,
            "image/jpeg",
            upsert=True,
        )

        self.storage_bucket.upload.assert_called_once_with(
            "annotated/analysis-1.jpg",
            content,
            file_options={"content-type": "image/jpeg", "upsert": "true"},
        )

    def test_remove_files_skips_empty_list(self):
        self.store.remove_files([])

        self.client.storage.from_.assert_not_called()


if __name__ == "__main__":
    unittest.main()
