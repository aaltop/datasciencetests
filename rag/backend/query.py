from src.search import Search
from src.gui import Search as SearchGUI

class SemanticSearch(SearchGUI):

    def __init__(self):

        self.search_api = Search()

        super().__init__()

    def get_query_files(self):
        return self.search_api.get_query_files()

    def submit_search(self, query: str, included_files: list[int]):
        return self.search_api.submit_search(query, included_files)

    def get_file(self, file_name: str):
        return self.search_api.get_file(file_name)

def main():

    SemanticSearch().run()


if __name__ == "__main__":

    main()