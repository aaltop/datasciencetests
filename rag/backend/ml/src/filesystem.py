import polars as pl

from pathlib import Path
from collections.abc import Iterable
from itertools import zip_longest
from typing import Self, Literal, TypedDict, Callable

class FileSystem:

    root = Path()
    data = root / "data"
    text_data = data / "python-3.15-docs-text"
    output = root / "output"
    encodings_output = output / "encodings"

fs = FileSystem()

def dir_and_file(file_names: Iterable[Path]) -> tuple[list[Path], list[Path]]:

    dirs, files = [], []
    for file in file_names:
        if file.is_file():
            files.append(file)
        else:
            # bit of an assumption
            dirs.append(file)

    return (dirs, files)

def child_depth(child: Path, parent: Path):
    '''
    Positive values indicate depth of `child` relative to `parent`,
    with 0 indicating the two are the same, and -1 indicating no
    child-parent dependence.
    '''


    child_parts = child.parts
    parent_parts = parent.parts
    if len(child_parts) < len(parent_parts):
        return -1

    sames = [c == p for c, p in zip_longest(child.parts, parent.parts, fillvalue="")]
    sames_count = sum(sames)

    return max(-1, len(child_parts) - sames_count)
    

class Directory:


    def __init__(self, path: Path):

        self.path = path
        self._dirs: dict[Path, Self] = dict()
        self._files: set[Path] = set()

    def __contains__(self, path: Path):
        return self.contains_dir_path(path) or self.contains_file(path)

    def contains_dir_path(self, path: Path):
        return path in self._dirs
    
    def contains_dir(self, _dir: Directory):
        return self.contains_dir_path(_dir.path)

    
    def contains_file(self, path: Path):
        return path in self._files

    def add_dirs(self, *dirs: Directory):
        self._dirs.update((d.path, d) for d in filter(lambda x: not self.contains_dir(x), dirs))
        return self

    def add_dir_paths(self, *dirs: Path):
        self.add_dirs(*(Directory(d) for d in dirs))

    def add_files(self, *paths: Path):
        self._files.update(paths)
        return self

    def add_paths(self, *paths: Path):
        for path in paths:
            if path.is_dir():
                self.add_dir_paths(path)
            else:
                self.add_files(path)
        return self

    @property
    def dirs(self):
        return list(self._dirs.values())

    @property
    def files(self):
        return list(self._files)

    def __eq__(self, other: Self):
        return self.path == other.path

    def __hash__(self):
        return self.path

    def get_dir(self, path: Path):
        return self._dirs.get(path)

    def show(self):
        buf = f"{str(self.path)}\n"
        paths = ["|—"+str(d.path)+"/" for d in self.dirs] + ["|—"+str(f) for f in self.files]
        return buf+"\n".join(sorted(paths))
    
    def __str__(self):
        return self.show()

    def __repr__(self):
        return f"Directory({str(self.path)})"


def flat_to_nested(file_name_parts: list[Iterable[str]]):


    root_dirs: dict[Path, Directory] = dict()
    for parts in file_name_parts:
        curr_path, *rest = parts
        curr_path = Path(curr_path)
        if curr_path not in root_dirs:
            root_dirs[curr_path] = Directory(curr_path)
        curr_dir = root_dirs[curr_path]
        while True:
            if len(rest) == 0:
                break
            first, *rest = rest
            curr_path = curr_path / first
            curr_dir.add_paths(curr_path)
            new_curr = curr_dir.get_dir(curr_path)
            curr_dir = new_curr if new_curr is not None else curr_dir

    return root_dirs

class _FileInfo(TypedDict):
    id: int
    parent_id: int
    type: Literal["file", "directory"]
    path: str

_file_type = pl.Enum(["file", "directory"])
_file_info_schema = dict(id=pl.UInt32, parent_id=pl.UInt32, type=_file_type, path=pl.String)

def _get_hierarchy(root: Path, get_id: Callable[[], int], parent_id=None):

    hierarchy: list[_FileInfo] = []
    curr_id = get_id()
    hierarchy.append(_FileInfo(id=curr_id, parent_id=parent_id, type="directory", path=str(root.absolute())))
    dirs, files = dir_and_file(root.iterdir())
    for file in files:
        hierarchy.append(_FileInfo(id=get_id(), parent_id=curr_id, type="file", path=str(file.absolute())))

    for direc in dirs:
        hierarchy.extend(_get_hierarchy(direc, get_id, curr_id))

    return hierarchy

def get_hierarchy(root: Path):
    '''
    Create flat hierarchy of directory contents.

    Returns:
        A Dataframe with columns
        * id: int
        * parent_id: int
        * type: "file" | "directory"
        * path: str
    '''

    def id_creator():
        i = -1
        def get_id():
            nonlocal i
            i += 1
            return i
        return get_id

    hierarchy = _get_hierarchy(root, id_creator())
    return pl.DataFrame(hierarchy, schema=_file_info_schema)



def _get_nested_hierarchy(df: pl.DataFrame, directory_id: int):

    hierarchy = dict(directories=[], files=[])
    current_depth_files = df.filter(pl.col("parent_id") == directory_id)
    for file in current_depth_files.filter(pl.col("type") == "file").iter_rows(named=True):
        hierarchy["files"].append((file["id"], file["path"]))

    for direc in current_depth_files.filter(pl.col("type") == "directory").iter_rows(named=True):
        hierarchy["directories"].append(_get_nested_hierarchy(df, direc["id"]))

    root = df.filter(pl.col("id") == directory_id).row(0, named=True)
    return ((root["id"], root["path"], hierarchy))

def get_nested_hierarchy(df: pl.DataFrame):
    '''
    From a dataframe returned by `get_hierarchy()`, create a nested
    hierarchy of files and directories.
    '''
    return _get_nested_hierarchy(df, directory_id=0)


def _get_nesting(df: pl.DataFrame, id: int) -> pl.DataFrame:
    
    root_id = df.filter(pl.col("id") == id)["id"][0]
    children = df.filter(pl.col("parent_id") == root_id)

    schema = dict(directory_id=pl.UInt32, id=pl.UInt32, type=_file_type)
    nesting_df = pl.DataFrame(
        dict(directory_id=root_id, id=children["id"], type=children["type"]),
        schema=schema
    )
    nestings = [_get_nesting(df, i) for i in children.filter(pl.col("type") == "directory")["id"]]
    if len(nestings) > 0:
        nestings = pl.concat(nestings)
        nesting_df = pl.concat(
            [
                nesting_df,
                # concatenate also under the current parent id
                pl.DataFrame(dict(directory_id=root_id, id=nestings["id"], type=nestings["type"]), schema=schema),
                # do this here so all root_id are in order (as they're
                # all added above)
                nestings,
            ]
        )
    return nesting_df



def get_nesting(df: pl.DataFrame):
    '''
    For a dataframe as returned by `get_hierarchy()`, returns a dataframe
    of IDs with each parent ID (`directory_id`) matched with all of its (nested) child IDs (`id`)
    and types (`type`).
    '''

    root_id = df.filter(pl.col("parent_id").is_null())["id"][0]
    return _get_nesting(df, root_id)

