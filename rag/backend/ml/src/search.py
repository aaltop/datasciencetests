from pathlib import Path
import abc
from typing import Literal

import polars as pl
import torch

import src.env
from src.filesystem import fs, get_nesting
from src.models import sentence_transformer, cross_encoder
from src.processing import TextLocation

import src.grpc.search as grpc_search

class AbstractSearch:

    @abc.abstractmethod
    def submit_search(self, query: str, included_files: list[int]) -> list[TextLocation]:
        """
        Query a set of files for certain content. The set of files
        to query are dependent on `included_files`, which should contain
        the IDs of files to include in the querying. IDs should be
        those returned by `get_query_files()`.
        """

    @abc.abstractmethod
    def get_file(self, file_id: int) -> str:
        """
        Get the file contents of the passed file name.
        """

    @abc.abstractmethod
    def get_query_files(self) -> list[tuple[int, int, str, str]]:
        '''
        Get a list of tuples, each containing the following in order:
        id: int
            The id of a particular file.
        parent_id: int
            The id of the parent directory of the file.
        path: str
            The name of the file.
        type: str
            One of "file", "directory".
        '''

class Search(AbstractSearch):

    def __init__(self):

        self.sentence_transformer = sentence_transformer()
        self.cross_encoder = cross_encoder()
        # TODO: Move ID and embedding to separate table, keep only that actively
        # loaded, while looking up the IDs from another table for actual content? 
        self.files_df = pl.read_parquet(fs.encodings_output / "python_docs_text_hierarchy.parquet")
        self.files_nesting_df = get_nesting(self.files_df)

        self.__included_files = self.files_df.select(
            ["id", "parent_id", "path", "type"]
        ).with_columns(
            pl.col("path").map_elements(
                lambda x: str(self._relative_to_base(Path(x))),
                return_dtype=str
            ),
        )
        '''
        id: int
        parent_id: int
        path: str
        type: str
        '''
        # read in encoding table and join the file names from the id table
        self.df = (
            pl.read_parquet(fs.encodings_output / "python_docs_text.parquet")
            .join(self.files_df.select(["id", pl.col("path").alias("file")]), on="id")
        )
        self.encodings = self.df[:, "encoding"].to_torch()

    def _relative_to_base(self, path: Path):
        return path.relative_to(fs.text_data.absolute())

    def get_query_files(self) -> list[tuple[int, int, str, Literal["directory", "file"]]]:
        return list(self.__included_files.iter_rows())

    def _get_id_rows(self, ids: list[int]):
        return self.df["id"].is_in(ids).arg_true()

    def submit_search(self, query: str, included_files: list[int]) -> list[TextLocation]:

        query_embed = torch.tensor(self.sentence_transformer.encode_query(query), dtype=torch.float64)

        included_rows = self._get_id_rows(included_files)
        sim = self.sentence_transformer.similarity(query_embed, self.encodings[included_rows])[0]
        top = torch.topk(sim, k=min(len(sim), 100)).indices
        top_df = self.df[included_rows, :][list(top.tolist()), :]

        cross_encodings = self.cross_encoder.predict([(query, passage) for passage in top_df["text"]])

        # TODO: precalculate
        top_df = top_df[cross_encodings.argsort(descending=True)[:20], :].with_columns(
            pl.col("id"),
            # add one to row, as tkinter Text does it like that (in the df,
            # they're zero-indexed)
            pl.col("start_row"),
            pl.col("end_row")
        )
        return list(map(TextLocation, top_df.to_dicts()))

    def _get_path_for_id(self, file_id: int):
        return Path(self.files_df.filter(pl.col("id") == file_id)["path"][0])

    def get_file(self, file_id: int) -> str:
        absolute_path = self._get_path_for_id(file_id)
        return absolute_path.read_text()


class GRPCSearch(grpc_search.SearchServiceServicer):

    def __init__(self):

        super().__init__()
        self.search = Search()

    def GetFile(self, request, context):
        return grpc_search.FileContent(content=self.search.get_file(request.id))

    def GetQueryFiles(self, request, context):
        for file in self.search.get_query_files():
            _id, parent_id, path, _type = file
            _type = grpc_search.FileType.FileType_DIRECTORY if _type == "directory" else grpc_search.FileType.FileType_FILE
            yield grpc_search.FSObject(id=_id, parent_id=parent_id, path=path, type=_type)

    def Search(self, request, context):
        for text in self.search.submit_search(request.query, request.ids):
            yield grpc_search.TextLocation(id=text["id"], start_row=text["start_row"], end_row=text["end_row"])