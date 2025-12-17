import os
from enum import StrEnum

import psycopg2
from psycopg2.extras import RealDictCursor

from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.utils.text import chunk_text


class SearchMode(StrEnum):
    EUCLIDIAN_DISTANCE = "euclidean"  # Euclidean distance (<->)
    COSINE_DISTANCE = "cosine"  # Cosine distance (<=>)


class TextProcessor:
    """Processor for text documents that handles chunking, embedding, storing, and retrieval"""

    def __init__(self, embeddings_client: DialEmbeddingsClient, db_config: dict):
        self.embeddings_client = embeddings_client
        self.db_config = db_config

    def _get_connection(self):
        """Get database connection"""
        return psycopg2.connect(
            host=self.db_config['host'],
            port=self.db_config['port'],
            database=self.db_config['database'],
            user=self.db_config['user'],
            password=self.db_config['password']
        )

    def process_text_file(
            self,
            file_name: str,
            chunk_size: int,
            overlap: int,
            dimensions: int,
            truncate_table: bool = True,
    ):
        """
        Load content from file, chunk it, generate embeddings, and save to DB
        Args:
            file_name: path to file
            chunk_size: chunk size (min 10 chars)
            overlap: overlap chars between chunks
            dimensions: number of dimensions to store
            truncate_table: truncate table if true
        """

        if chunk_size < 10:
            raise ValueError("chunk_size must be at least 10")
        if overlap < 0:
            raise ValueError("overlap must be at least 0")
        if overlap >= chunk_size:
            raise ValueError("overlap should be lower than chunkSize")

        # Truncate table if truncate_table == True
        if truncate_table:
            self._truncate_table()
        
        # Open file and get content
        with open(file_name, 'r', encoding='utf-8') as file:
            content = file.read()
        
        # Generate text chunks from content
        chunks = chunk_text(content, chunk_size, overlap)
        
        # Generate dict with indexed embeddings for generated chunks
        embeddings = self.embeddings_client.get_embeddings(chunks, dimensions)

        print(f"Processing document: {file_name}")
        print(f"Total chunks: {len(chunks)}")
        print(f"Total embeddings: {len(embeddings)}")

        # Extract document name from file path
        document_name = os.path.basename(file_name)
        if len(document_name) > 64:
            document_name = document_name[:64]
        
        # Iterate through chunks and save them with corresponding embeddings to DB
        for i in range(len(chunks)):
            chunk = chunks[i]
            embedding = embeddings.get(i)
            if embedding is not None:
                self._save_chunk(embedding, chunk, document_name)


    def _truncate_table(self):
        """Truncate the vectors table"""
        with self._get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute("TRUNCATE TABLE vectors")
                conn.commit()

    def _save_chunk(self, embedding: list[float], chunk: str, document_name: str):
        """Save chunk with embedding to database"""
        # Convert embeddings list[float] to string and wrap embeddings into []
        vector_string = f"[{','.join(map(str, embedding))}]"
        
        # Open connection to DB and get cursor
        with self._get_connection() as conn:
            with conn.cursor() as cursor:
                # Execute query
                cursor.execute(
                    "INSERT INTO vectors (document_name, text, embedding) VALUES (%s, %s, %s::vector)",
                    (document_name, chunk, vector_string)
                )
                # Make connection commit
                conn.commit()



    def search(
            self,
            search_mode: SearchMode,
            user_request: str,
            top_k: int,
            score_threshold: float,
            dimensions: int
    ) -> list[str]:
        """
        Performs similarity search
        Args:
            search_mode: Search mode (Cosine or Euclidian distance)
            user_request: User request
            top_k: Number of results to return
            score_threshold: Minimum score to return (range 0.0 -> 1.0)
            dimensions: Number of dimensions to return (has to be the same as data persisted in VectorDB)
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if score_threshold < 0 or score_threshold > 1:
            raise ValueError("score_threshold must be in [0.0..., 0.99...] range")

        # Generate dict with indexed embeddings for user request via embeddings_client.get_embeddings()
        # With this request we convert original user request into embedding for further vector search in DB
        embeddings_dict = self.embeddings_client.get_embeddings([user_request], dimensions)
        
        # Get the embedding at index 0 (since we only passed one user_request)
        embedding = embeddings_dict[0]
        
        # Convert embeddings list[float] to string and wrap embeddings into []
        vector_string = f"[{','.join(map(str, embedding))}]"

        if search_mode == SearchMode.COSINE_DISTANCE:
            max_distance = 1.0 - score_threshold
        else:
            max_distance = float('inf') if score_threshold == 0 else (1.0 / score_threshold) - 1.0

        retrieved_chunks = []
        with self._get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                # Execute query using _get_search_query method
                query = self._get_search_query(search_mode)
                cursor.execute(query, (vector_string, vector_string, max_distance, top_k))
                
                # Fetch all results with cursor
                results = cursor.fetchall()

                for row in results:
                    if search_mode == SearchMode.COSINE_DISTANCE:
                        similarity = 1.0 - row['distance']
                    else:
                        similarity = 1.0 / (1.0 + row['distance'])

                    print(f"---Similarity score: {similarity:.2f}---")
                    print(f"Data: {row['text']}\n")
                    retrieved_chunks.append(row['text'])

        return retrieved_chunks

    def _get_search_query(self, search_mode: SearchMode) -> str:
        return """SELECT text, embedding {mode} %s::vector AS distance
                  FROM vectors
                  WHERE embedding {mode} %s::vector <= %s
                  ORDER BY distance
                  LIMIT %s""".format(mode='<->' if search_mode == SearchMode.EUCLIDIAN_DISTANCE else '<=>')
