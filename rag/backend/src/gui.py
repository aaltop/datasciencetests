import tkinter as tk
import tkinter.ttk as ttk
from tkinter.scrolledtext import ScrolledText
import abc
from typing import Literal

import polars as pl

from src.processing import TextLocation
from src.interval import groupby_union, ScoredGroupInterval
from src.filesystem import get_nesting

class Search(abc.ABC):

    def __init__(self):

        self._text_locations: list[TextLocation] = []
        self._included_files = pl.DataFrame(
            self.get_query_files(),
            schema=dict(id=pl.UInt32, parent_id=pl.UInt32, path=pl.String, type=pl.Enum(["file", "directory"])),
            orient="row"
        ).with_columns(included=pl.lit(True))
        '''
        id: int
        parent_id: int
        path: str
        type: "file" | "directory"
        included: bool
        '''
        self._files_nesting = get_nesting(self._included_files)
        self._directory_ids: set[int] = set(self._files_nesting["directory_id"])

    @abc.abstractmethod
    def submit_search(self, query: str, included_files: list[int]) -> list[TextLocation]:
        """
        Query a set of files for certain content. The set of files
        to query are dependent on `included_files`, which should contain
        the IDs of files to include in the querying. IDs should be
        those returned by `get_query_files()`.
        """

    @abc.abstractmethod
    def get_file(self, file_name: str) -> str:
        """
        Get the file contents of the passed file name.
        """

    def _is_valid_id(self, id: int):
        return id in self._included_files["id"]

    def _get_child_ids(self, id: int):

        ids = set([id])
        if id in self._directory_ids:
            ids |= set(self._files_nesting.filter(pl.col("directory_id") == id)["id"])

        return ids

    def _id_rows(self, id: int):
        '''
        Get series indicating the rows in `self._included_files` that match `id` and its
        children.
        '''
        return self._included_files["id"].is_in(self._get_child_ids(id))

    def _change_query_state(self, id: int, *, how: Literal["remove", "add"]):
        '''
        Change the query state (inclusion in querying) of `id` and its
        children.
        '''
        if not self._is_valid_id(id):
            return

        id_rows = self._id_rows(id)
        included = self._included_files["included"]
        match how:
            case "remove": included = included & id_rows.not_()
            case "add": included = included | id_rows
            case _: return  # pyright: ignore[reportUnreachable]

        self._included_files = self._included_files.with_columns(included=included)


    def remove_from_queries(self, id: int):
        self._change_query_state(id, how="remove")

    def add_to_queries(self, id: int):
        self._change_query_state(id, how="add")

    def toggle_from_queries(self, id: int):
        '''
        Toggle the inclusion of an item in queries.
        '''
        if self._included_files.join(pl.DataFrame(dict(id=id)), on = "id")["included"][0]:
            self.remove_from_queries(id)
        else:
            self.add_to_queries(id)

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

    def run(self):
        root = tk.Tk()
        root.title("Python Docs")
        root.geometry("640x480")
        root.minsize(640, 480)
        root.grid_columnconfigure([0,2], weight=1, minsize=64)
        root.grid_columnconfigure(1, weight=2)
        root.grid_rowconfigure(0, weight=1)

        left_frm = ttk.Frame(root)
        left_frm.grid(column=0, row=0, sticky="news")
        left_frm.grid_rowconfigure(0, weight=1)
        left_frm.grid_columnconfigure(0, weight=1)
        files_list = tk.Listbox(left_frm, selectmode="single")
        files_list.grid(column=0, row=0, sticky="news", padx=10, pady=10)

        frm = ttk.Frame(root)
        frm.grid(column=1, row=0, sticky="news")
        frm.grid_rowconfigure(0, weight=0)
        frm.grid_rowconfigure(1, weight=1)
        frm.grid_columnconfigure(0, weight=1)

        right_frm = ttk.Frame(root)
        right_frm.grid(column=2, row=0, sticky="news")
        right_frm.grid_rowconfigure(0, weight=1)
        right_frm.grid_columnconfigure(0, weight=1)

        # Create search bar
        # -------------------------------------------
        
        search = ttk.Frame(frm)
        search.grid(column=0, row=0, sticky="we", padx=15, pady=10)
        search.grid_columnconfigure(1, weight=1)

        ttk.Label(search, text="Query:").grid(column=0, row=0)
        search_content = tk.StringVar()
        _search_bar = ttk.Entry(search, textvariable=search_content)
        _search_bar.grid(column=1, row=0, sticky="we")
        _button = ttk.Button(search, text="Search")
        _button.grid(column=2, row=0)

        
        # Create search bar
        # ===========================================

        # Create text block
        # -------------------------------------------
        
        output = ttk.Frame(frm)
        output.grid(column=0, row=1, sticky="news")
        output.grid_columnconfigure(0, weight=1)
        output.grid_rowconfigure(0, weight=1)
        _text = ScrolledText(output)
        _text.grid(row=0, column=0, sticky="ns", padx=15, pady=15)
        _text.insert("end", chars="stuff")
        _text.configure(state="disabled", font=("Helvetica", 12, "normal"))

        # Create text block
        # ===========================================

        # Create file selection
        # -------------------------------------------
        
        directory_tree = tk.Listbox(right_frm, selectmode="single")
        directory_tree.grid(column=0, row=0, sticky="news", padx=(10, 0), pady=10)
        tree_to_query_id = {tree_id: query_id for tree_id, query_id in enumerate(self._included_files["id"])}
        directory_tree_scroll = ttk.Scrollbar(right_frm, command=directory_tree.yview)
        directory_tree_scroll.grid(column=1, row=0, sticky="ns", padx=(0, 10), pady=10)
        directory_tree.configure(yscrollcommand=directory_tree_scroll.set)

        def update_directory_tree():
            scroll_value = directory_tree.yview()
            # set values again, scrolling back to previous position (assuming
            # that the number of values is still the same)
            directory_tree.delete("0", last="end")
            directory_tree.insert("end", *self._included_files["path"])
            directory_tree.yview_moveto(scroll_value[0])
            directory_tree_scroll.set(scroll_value[0], scroll_value[1])

            # change the lightness of text to indicate inclusion/exclusion
            for i, included in enumerate(self._included_files["included"]):
                foreground_color = "#000"
                if not included:
                    foreground_color = "#999"
                directory_tree.itemconfigure(i, dict(foreground=foreground_color))

        update_directory_tree()
        def toggle_file(*args):

            idx = directory_tree.curselection()
            if len(idx) != 1:
                return
            self.toggle_from_queries(tree_to_query_id[idx[0]])
            update_directory_tree()
            directory_tree.selection_clear(0, last="end")
            
            

        directory_tree.bind("<<ListboxSelect>>", toggle_file)

        
        # Create file selection
        # ===========================================

        def insert_text(text: str):

            _text.configure(state="normal")
            _text.replace("0.1", "end", text)
            _text.configure(state="disabled")


        def insert_file(filename: str):
            insert_text(self.get_file(filename))

        def insert_highlight_text(info: TextLocation):
            insert_file(info["file"])
            tagname = "highlight"
            _text.tag_delete(tagname)
            start_index = f"{info['start_row']}.0"
            _text.tag_add(tagname, start_index, f"{info["end_row"]}.end")
            _text.tag_configure(tagname, background="yellow")
            _text.see(start_index)

        def submit_search(*args):
            search_query = search_content.get()
            response = self.submit_search(search_query, self._included_files.filter(pl.col("included"))["id"].to_list())
            groups = groupby_union(
                [
                    ScoredGroupInterval[int, str](score=-i, group=x["file"], interval=(x["start_row"], x["end_row"]))
                    for i,x in enumerate(response)
                ]
            )
            groups.sort(key = lambda x: x.score, reverse=True)
            text_locations = [TextLocation(file=x.group, start_row=x.interval[0], end_row=x.interval[1]) for x in groups]
            files_list.delete(0, "end")
            self._text_locations = text_locations
            files_list.insert("end", *(content["file"] for content in text_locations))
            if len(text_locations) > 0:
                insert_highlight_text(text_locations[0])
                files_list.activate(0)

        _button.bind("<Return>", submit_search)
        _button.configure(command=submit_search)
        _search_bar.bind("<Return>", submit_search)

        def select_file(*args):
            selections = files_list.curselection()
            if len(selections) < 1:
                return
            selected_idx: int = selections[0]
            if selected_idx < len(self._text_locations):
                insert_highlight_text(self._text_locations[selected_idx])

        files_list.bind("<<ListboxSelect>>", select_file)

        root.mainloop()