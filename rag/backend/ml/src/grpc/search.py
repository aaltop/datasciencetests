"""
Re-imports relevant content from generated gRPC and protobuf files.
"""

import sys
from pathlib import Path

# needed in order to have the imports work in the generated files
sys.path.insert(0, str(Path(__file__).absolute().parent / "generated"))

from src.grpc.generated.file_type_pb2 import FileType

from src.grpc.generated.semantic_search_pb2 import (
    FileContent,
    FSObject,
    GetQueryFilesRequest,
    ID,
    SearchRequest,
    TextLocation
)
from src.grpc.generated.semantic_search_pb2_grpc import (
    add_SearchServiceServicer_to_server,
    SearchServiceServicer,
    SearchServiceStub
)