import os
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import uuid4

import numpy as np

from temporal_ann.app.data import Dataset, Ids, Query, Vector
from temporal_ann.app.local import GraphSettings


def required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"Set {name} to use this backend.")
    return value


def vector_literal(vector: Vector) -> str:
    return "[" + ",".join(map(str, vector.tolist())) + "]"


PG_SEARCH = """
    SELECT id FROM pg_temp.temporal_ann_vectors
    WHERE ts >= %s AND ts < %s
    ORDER BY embedding <-> %s::vector
    LIMIT %s
"""


class Pgvector:
    def __init__(self, connection, extension_version: str, iterative: str):
        self.connection = connection
        self.details = {"extension_version": extension_version, "iterative_scan": iterative}

    def search(self, query: Query, k: int) -> Ids:
        rows = self.connection.execute(
            PG_SEARCH, (query.start, query.end, vector_literal(query.vector), k),
        ).fetchall()
        return np.array([row[0] for row in rows], dtype=np.int64)


@contextmanager
def open_pgvector(dataset: Dataset, graph: GraphSettings, k: int, iterative: str):
    dsn = required_env("PGVECTOR_DSN")
    if dataset.vectors.shape[1] > 2000:
        raise ValueError("pgvector's HNSW vector index supports at most 2,000 dimensions.")
    if max(k, graph.ef_search) > 1000:
        raise ValueError("pgvector requires both k and ef-search to be at most 1,000.")

    import psycopg
    from psycopg import sql

    with psycopg.connect(dsn, autocommit=True, connect_timeout=10) as connection:
        row = connection.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
        if row is None or tuple(map(int, row[0].split(".")[:2])) < (0, 8):
            raise ValueError("Install the vector extension (pgvector 0.8 or later) in the target database.")
        connection.execute(sql.SQL("""
            CREATE TEMP TABLE temporal_ann_vectors
                (id bigint, ts bigint, embedding vector({dimensions}))
        """).format(dimensions=dataset.vectors.shape[1]))
        with connection.cursor().copy("COPY pg_temp.temporal_ann_vectors FROM STDIN") as copy:
            for label, (ts, vector) in enumerate(zip(dataset.timestamps, dataset.vectors, strict=True)):
                copy.write_row((label, int(ts), vector_literal(vector)))
        connection.execute(sql.SQL("""
            CREATE INDEX temporal_ann_hnsw ON pg_temp.temporal_ann_vectors
            USING hnsw (embedding vector_l2_ops)
            WITH (m = {m}, ef_construction = {ef})
        """).format(m=graph.m, ef=graph.ef_construction))
        connection.execute("ANALYZE pg_temp.temporal_ann_vectors")
        connection.execute("SET enable_seqscan = off")
        connection.execute("SELECT set_config('hnsw.ef_search', %s, false)", (str(max(k, graph.ef_search)),))
        connection.execute("SELECT set_config('hnsw.iterative_scan', %s, false)", (iterative,))
        args = (int(dataset.timestamps[0]), int(dataset.timestamps[-1]) + 1, vector_literal(dataset.vectors[0]), k)
        plan = connection.execute("EXPLAIN (FORMAT JSON) " + PG_SEARCH, args).fetchone()[0][0]["Plan"]
        if not any(node.get("Index Name") == "temporal_ann_hnsw" for node in plan.get("Plans", [])):
            raise RuntimeError("PostgreSQL did not choose the HNSW index for the benchmark.")
        yield Pgvector(connection, row[0], iterative)


class Milvus:
    def __init__(self, client, name: str, graph: GraphSettings):
        self.client = client
        self.name = name
        self.graph = graph

    def search(self, query: Query, k: int) -> Ids:
        results = self.client.search(
            collection_name=self.name,
            data=[query.vector.tolist()],
            anns_field="embedding",
            filter=f"ts >= {query.start} and ts < {query.end}",
            limit=k,
            search_params={"metric_type": "L2", "params": {"ef": max(k, self.graph.ef_search)}},
            timeout=30,
        )
        return np.array([hit["id"] for hit in results[0]], dtype=np.int64)


@contextmanager
def open_milvus(dataset: Dataset, graph: GraphSettings):
    from pymilvus import DataType, MilvusClient

    with TemporaryDirectory(prefix="temporal-ann-milvus-") as directory, ExitStack() as stack:
        client = MilvusClient(str(Path(directory) / "benchmark.db"))
        stack.callback(client.close)
        name = "temporal_ann"
        schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("ts", DataType.INT64)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=dataset.vectors.shape[1])
        client.create_collection(name, schema=schema)
        for start in range(0, len(dataset.vectors), 1_000):
            stop = min(start + 1_000, len(dataset.vectors))
            client.insert(name, [
                {"id": label, "ts": int(dataset.timestamps[label]), "embedding": dataset.vectors[label].tolist()}
                for label in range(start, stop)
            ])
        client.flush(name)
        params = client.prepare_index_params()
        params.add_index(
            field_name="embedding", index_type="HNSW", metric_type="L2",
            params={"M": graph.m, "efConstruction": graph.ef_construction},
        )
        client.create_index(name, params)
        client.load_collection(name)
        yield Milvus(client, name, graph)


class PineconeSearch:
    def __init__(self, index, namespace: str, dense_query):
        self.index = index
        self.namespace = namespace
        self.dense_query = dense_query

    def response(self, query: Query, k: int, timeout: float = 30):
        return self.index.documents.search(
            namespace=self.namespace,
            top_k=k,
            score_by=[self.dense_query(field="embedding", values=query.vector.tolist())],
            filter={"$and": [{"ts": {"$gte": query.start}}, {"ts": {"$lt": query.end}}]},
            timeout=timeout,
        )

    def search(self, query: Query, k: int) -> Ids:
        return np.array([int(hit.id) for hit in self.response(query, k).matches], dtype=np.int64)


@contextmanager
def open_pinecone(dataset: Dataset, k: int):
    key = required_env("PINECONE_API_KEY")
    name = required_env("PINECONE_INDEX")
    if k > 1000:
        raise ValueError("The Pinecone document benchmark requires k at most 1,000.")

    from pinecone import DenseVectorQuery, NotFoundError, Pinecone

    with ExitStack() as stack:
        pc = Pinecone(api_key=key, timeout=30)
        stack.callback(pc.close)
        description = pc.indexes.describe(name)
        embedding = description.schema.fields.get("embedding") if description.schema else None
        dimensions = dataset.vectors.shape[1]
        if getattr(embedding, "dimension", None) != dimensions or getattr(embedding, "metric", None) != "euclidean":
            raise ValueError(
                f"PINECONE_INDEX must have a dense 'embedding' field with dimension {dimensions} and metric euclidean."
            )
        index = pc.index(name=name, host=description.host or "")
        stack.callback(index.close)
        namespace = f"temporal-ann-{uuid4().hex}"

        def delete_namespace() -> None:
            with suppress(NotFoundError):
                index.delete_namespace(name=namespace, timeout=30)

        stack.callback(delete_namespace)
        batch = min(1_000, 1_000_000 // (dimensions * 25 + 100))
        last_lsn = 0
        for start in range(0, len(dataset.vectors), batch):
            stop = min(start + batch, len(dataset.vectors))
            result = index.documents.upsert(namespace=namespace, documents=[
                {"_id": str(label), "ts": int(dataset.timestamps[label]), "embedding": dataset.vectors[label].tolist()}
                for label in range(start, stop)
            ])
            if result.upserted_count != stop - start:
                raise RuntimeError("Pinecone reported an incomplete benchmark upsert.")
            lsn = result.response_info.lsn_committed
            if lsn is None:
                raise RuntimeError("Pinecone returned no write LSN. Index readiness cannot be verified.")
            last_lsn = max(last_lsn, lsn)

        backend = PineconeSearch(index, namespace, DenseVectorQuery)
        probe = Query(dataset.vectors[0], int(dataset.timestamps[0]), int(dataset.timestamps[-1]) + 1)
        deadline = monotonic() + 120
        while (remaining := deadline - monotonic()) > 0:
            response = backend.response(probe, 1, timeout=min(15, remaining))
            if response.response_info.is_reconciled(last_lsn):
                break
            sleep(min(1, remaining))
        else:
            raise TimeoutError("Pinecone did not make the benchmark vectors searchable within 120 seconds.")
        yield backend
