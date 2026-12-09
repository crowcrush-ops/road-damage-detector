class SupabaseStore:
    def __init__(self, client, bucket):
        self.client = client
        self.bucket = bucket

    def insert_analysis(self, analysis):
        self.client.table("analyses").insert(analysis).execute()

    def get_analysis(self, analysis_id):
        rows = (
            self.client.table("analyses")
            .select("*")
            .eq("id", analysis_id)
            .limit(1)
            .execute()
            .data
        )
        return rows[0] if rows else None

    def list_analyses(self):
        return (
            self.client.table("analyses")
            .select("*")
            .order("created_at", desc=True)
            .execute()
            .data
        )

    def update_analysis(self, analysis_id, updates):
        self.client.table("analyses").update(updates).eq("id", analysis_id).execute()

    def delete_analysis(self, analysis_id):
        self.client.table("analyses").delete().eq("id", analysis_id).execute()

    def upload_file(self, path, content, content_type, upsert=False):
        self.client.storage.from_(self.bucket).upload(
            path,
            content,
            file_options={
                "content-type": content_type,
                "upsert": "true" if upsert else "false",
            },
        )

    def download_file(self, path):
        return self.client.storage.from_(self.bucket).download(path)

    def remove_files(self, paths):
        if paths:
            self.client.storage.from_(self.bucket).remove(paths)
