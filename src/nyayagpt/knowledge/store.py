
import json
from pathlib import Path

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class KnowledgeStore:

    def __init__(
        self,
        knowledge_dir="knowledge_base",
        taxonomy_path="taxonomy/taxonomy.json",
    ):

        self.root = Path(knowledge_dir)

        self.raw_dir = self.root / "raw_documents"

        self.processed_dir = self.root / "processed_documents"

        self.taxonomy_path = Path(taxonomy_path)

        self.cache_path = self.processed_dir / "chunks.jsonl"

        self.raw_dir.mkdir(parents=True, exist_ok=True)

        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.records = []

    @staticmethod
    def framework_from_path(path):

        value = str(path).lower()

        if "aristotle" in value:
            return "aristotelian_logic"

        if "nyaya" in value:
            return "nyaya"

        if "buddhist" in value:
            return "buddhist_logic"

        if "modern" in value:
            return "modern_informal_logic"

        return "general"

    @staticmethod
    def chunk_text(text, chunk_size=1000, overlap=150):

        text = text.strip()

        chunks = []

        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            if end < len(text):

                boundary = text.rfind(" ", start, end)

                if boundary > start + chunk_size // 2:
                    end = boundary

            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            if end >= len(text):
                break

            start = max(start + 1, end - overlap)

        return chunks

    @staticmethod
    def read_document(path):

        suffix = path.suffix.lower()

        if suffix in {".md", ".txt"}:

            return path.read_text(
                encoding="utf-8",
                errors="replace",
            )

        if suffix == ".pdf":

            reader = PdfReader(str(path))

            pages = []

            for number, page in enumerate(reader.pages, start=1):

                content = page.extract_text() or ""

                pages.append(
                    f"[PDF page {number}]\n{content}"
                )

            return "\n\n".join(pages)

        return ""

    def ingest(self):

        records = []

        # 1. Index structured taxonomy records.
        if self.taxonomy_path.exists():

            taxonomy = json.loads(
                self.taxonomy_path.read_text(encoding="utf-8-sig")
            )

            for concept in taxonomy.get("concepts", []):

                records.append(
                    {
                        "source_id": concept["id"],
                        "source_path": str(self.taxonomy_path),
                        "framework": concept["framework"],
                        "locator": concept.get(
                            "source_anchor",
                            "taxonomy record",
                        ),
                        "record_type": "taxonomy",
                        "text": json.dumps(
                            concept,
                            ensure_ascii=False,
                            indent=2,
                        ),
                    }
                )

        # 2. Find research documents and uploaded sources.
        source_files = []

        for folder in [Path("research"), self.raw_dir]:

            if folder.exists():

                source_files.extend(
                    path
                    for path in folder.rglob("*")
                    if path.is_file()
                    and path.suffix.lower() in {
                        ".md",
                        ".txt",
                        ".pdf",
                    }
                )

        # 3. Split documents into overlapping chunks.
        for path in sorted(set(source_files)):

            content = self.read_document(path)

            chunks = self.chunk_text(content)

            framework = self.framework_from_path(path)

            for number, chunk in enumerate(chunks, start=1):

                records.append(
                    {
                        "source_id": f"{path.stem}-{number}",
                        "source_path": str(path),
                        "framework": framework,
                        "locator": f"chunk {number}",
                        "record_type": "document",
                        "text": chunk,
                    }
                )

        self.records = records

        with self.cache_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            for record in records:

                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        return {
            "records_indexed": len(records),
            "cache_file": str(self.cache_path),
        }

    def load(self):

        if self.records:
            return

        if self.cache_path.exists():

            lines = self.cache_path.read_text(
                encoding="utf-8"
            ).splitlines()

            self.records = [
                json.loads(line)
                for line in lines
                if line.strip()
            ]

        else:

            self.ingest()

    def search(
        self,
        query,
        framework=None,
        top_k=5,
    ):

        self.load()

        candidates = [
            record
            for record in self.records
            if framework is None
            or record["framework"] in {
                framework,
                "general",
            }
        ]

        if not candidates or not query.strip():
            return []

        texts = [
            record["text"]
            for record in candidates
        ]

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
        )

        try:

            matrix = vectorizer.fit_transform(
                texts + [query]
            )

        except ValueError:
            return []

        scores = cosine_similarity(
            matrix[-1],
            matrix[:-1],
        ).ravel()

        indexes = scores.argsort()[::-1]

        results = []

        for index in indexes:

            if scores[index] <= 0:
                continue

            results.append(
                {
                    **candidates[index],
                    "score": round(
                        float(scores[index]),
                        4,
                    ),
                }
            )

            if len(results) >= top_k:
                break

        return results
