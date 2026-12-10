class DuplicateDetector:

    def __init__(self):
        self.processed_hashes = set()

    def is_duplicate(self, file_hash):
        return file_hash in self.processed_hashes

    def add_hash(self, file_hash):
        self.processed_hashes.add(file_hash)

    def reset(self):
        self.processed_hashes.clear()