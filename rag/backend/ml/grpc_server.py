from concurrent.futures import ThreadPoolExecutor
import logging

import grpc

import src.grpc.search as grpc_search
from src.search import GRPCSearch

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def serve():


    logger.info("Starting gRPC server")
    server = grpc.server(ThreadPoolExecutor(max_workers=4))
    grpc_search.add_SearchServiceServicer_to_server(GRPCSearch(), server)
    address = "[::]:5200"
    server.add_insecure_port(address)
    server.start()
    logger.info("Started server at %s", address)
    server.wait_for_termination()


if __name__ == "__main__":
    serve()