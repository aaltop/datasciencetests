"""
Create gRPC and protobuf code. 
"""
# https://grpc.io/docs/languages/python/basics/

from pathlib import Path
import subprocess

output_dir = Path("src/grpc/generated")
output_dir.mkdir(exist_ok=True)
proto_path = Path("../proto")
input_files = " ".join(map(str, proto_path.rglob("*.proto")))
command = ("uv run -m grpc_tools.protoc --proto_path=../proto"
    + f" --python_out={output_dir} --pyi_out={output_dir}"
    + f" --grpc_python_out={output_dir} {input_files}"
)
command = command.split()
print(f"Running command:\n\t{command}")
subprocess.run(command)