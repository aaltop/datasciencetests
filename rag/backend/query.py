from pathlib import Path

import polars as pl
import torch

import src.env

from src.models import cross_encoder, sentence_transformer
from src.filesystem import fs, get_nesting
from src.gui import Search, TextLocation

class SemanticSearch(Search):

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

        super().__init__()
    
    def _relative_to_base(self, path: Path):
        return path.relative_to(fs.text_data.absolute()) 

    def get_query_files(self) -> list[tuple[int, int, str, str]]:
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
            # make filenames relative to the docs directory so they're not so
            # long
            pl.col("file").map_elements(lambda x: str(self._relative_to_base(Path(x))), return_dtype=str),
            # add one to row, as tkinter Text does it like that (in the df,
            # they're zero-indexed)
            pl.col("start_row").add(1),
            pl.col("end_row").add(1)
        )
        return list(map(TextLocation, top_df.to_dicts()))

    def get_file(self, file_name: str) -> str:
        absolute_path = fs.text_data / file_name
        return absolute_path.read_text()

def main():

    SemanticSearch().run()


if __name__ == "__main__":

    main()